# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv

from mmdet3d.apis import inference_multi_modality_detector, init_model
from mmdet3d.registry import VISUALIZERS
from torch import nn
from torch.nn import functional as F
import torch
import onnx
from onnxsim import simplify
from pathlib import Path
import numpy as np
        
def parse_args():
    parser = ArgumentParser()
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
    parser.add_argument('save_root', help='Checkpoint file')
    parser.add_argument(  
        '--device', default='cuda:0', help='Device used for inference')  #cuda:0
    parser.add_argument(
        '--cam-type',
        type=str,
        default='CAM_FRONT',
        help='choose camera type to inference')
    parser.add_argument('--roadside',
                        type=bool,
                        default=False,
                        help='choose if contain roadside')
    args = parser.parse_args()
    return args

class SubclassOccModule(nn.Module):
    def __init__(self, model, use_roadside=False):
        super(SubclassOccModule, self).__init__()
        self.model = model
        self.occ_head = self.model.seg_head
        self.use_roadside = use_roadside
        
    def forward(self, feats):
        x = self.occ_head.deblocks[0](feats)
        x_fine = self.occ_head.upsamples[0](x)
        fine_occ = self.occ_head.classifiers_fine[0](x_fine)
        fine_height = self.occ_head.height_fine[0](x_fine)
        
        fine_occ = fine_occ.permute(0, 2, 3, 1).softmax(dim=-1)
        fine_height = fine_height.sigmoid()
        
        if self.use_roadside:
            fine_roadside = self.occ_head.fine_classifier_roadside[0](x_fine)
            fine_roadside = fine_roadside.permute(0, 2, 3, 1).softmax(dim=-1)
            return fine_occ, fine_height, fine_roadside
        else:
            return fine_occ, fine_height
    
    
class SubclassCameraModule(nn.Module):
    def __init__(self, model):
        super(SubclassCameraModule, self).__init__()
        self.model = model

    def forward(self, img):
        B, N, C, H, W = img.size()
        img = img.view(B * N, C, H, W).contiguous()
        x = self.model.img_backbone(img)
        x = self.model.img_neck(x)

        if not isinstance(x, torch.Tensor):
            x = x[0]
        
        BN, C, H, W = x.size()
        x = x.view(B, int(BN / B), C, H, W)

        def get_cam_feats(self, x):
            B, N, C, fH, fW = x.shape

            x = x.view(B * N, C, fH, fW)

            x = self.depthnet(x)
            depth = x[:, :self.D].softmax(dim=1)
            # x = depth.unsqueeze(1) * x[:, self.D:(self.D + self.C)].unsqueeze(2)
            feat  = x[:, self.D : (self.D + self.C)].permute(0, 2, 3, 1)

            # x = x.view(B, N, self.C, self.D, fH, fW)
            # x = x.permute(0, 1, 3, 4, 5, 2)
            return feat,depth
        return get_cam_feats(self.model.view_transform, x)

class SubclassLidarModule(torch.nn.Module):
    def __init__(self, pp_model, num_voxel_per_pillar, num_features, traget_out_x):
        super(SubclassLidarModule, self, ).__init__()
        self.model = pp_model
        self.output_shape = pp_model.cfg.model.pts_middle_encoder.output_shape
        self.in_channels = pp_model.cfg.model.pts_middle_encoder.in_channels
        self.ny = self.output_shape[0]
        self.nx = self.output_shape[1]
        self.traget_out_x = traget_out_x
        
        # pfe convert
        conv = nn.Conv2d(num_features+6, 64, 1, 1, 0, bias=False)
        bn = nn.BatchNorm2d(64, eps=1e-3, momentum=0.01)
        linear = self.model.pts_voxel_encoder.pfn_layers[0].linear
        norm = self.model.pts_voxel_encoder.pfn_layers[0].norm
        
        conv.weight=nn.Parameter(linear.weight.unsqueeze(dim=-1).unsqueeze(dim=-1))
        bn.weight = norm.weight
        bn.bias = norm.bias
        bn.running_mean = norm.running_mean
        bn.running_var = norm.running_var
        
        self.PointNet = nn.Sequential(
            conv, 
            bn,
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, num_voxel_per_pillar), stride=1, padding=0)
        )

    def forward(self, gather_features, coors_rpv):
        # PointNet
        voxel_features_new = self.PointNet(gather_features)
        voxel_features_new = voxel_features_new.squeeze()
        voxels2 = voxel_features_new
        # PillarScatter
        canvas = torch.zeros(
            self.in_channels,
            self.nx * self.ny,
            dtype=gather_features.dtype,
            device=gather_features.device)
        
        indices = coors_rpv.to(torch.long)

        canvas[:, indices] = voxels2#.t()
        input_bev_feats = canvas.view(1, self.in_channels, self.ny, self.nx)
        
        x = self.model.pts_backbone(input_bev_feats)
        x = x[2]
        if self.model.lidar_padding_size > 0:
            x = F.pad(x, (self.model.lidar_padding_size, 0, 0, 0), 'constant', 0.0)
        return x

class SubclassFusionBackboneModule(nn.Module):
    def __init__(self, model):
        super(SubclassFusionBackboneModule, self).__init__()
        self.model = model
    
    def forward(self, img_feat, lidar_feat):
        img_feat, lidar_feat
        features = []
        features.append(img_feat)
        features.append(lidar_feat)
        x = self.model.fusion_layer(features)
        x = self.model.fusion_backbone(x)
        x = self.model.pts_neck(x)
        return x

class SubclassObjHeadModuleRot(nn.Module):
    def __init__(self, model):
        super(SubclassObjHeadModuleRot, self).__init__()
        self.model = model

    def forward(self, bev_feat):
        preds_dict = self.model.pts_bbox_head([bev_feat])
        return self.get_boxes(preds_dict)

    def get_boxes(self, preds_dicts):
        reg = []
        height = []
        dim = []
        rot_cls = []
        rot_off = []
        vel = []
        heatmap = []
        for task_id, preds_dict in enumerate(preds_dicts):
            heatmap.append(preds_dict[0]['heatmap'])
            reg.append(preds_dict[0]['reg'])
            height.append(preds_dict[0]['height'])
            dim.append(preds_dict[0]['dim'])
            rot_cls.append(preds_dict[0]['rot_lb'])
            rot_off.append(preds_dict[0]['rot_off'])

            # if 'vel' in preds_dict[0]:
            #     vel.append(preds_dict[0]['vel'])

        heatmap = torch.cat(heatmap, dim=1).sigmoid()
        reg = torch.cat(reg, dim=1)
        height = torch.cat(height, dim=1)
        dim = torch.exp(torch.cat(dim, dim=1))
        rot_cls = torch.cat(rot_cls, dim=1)
        rot_off = torch.cat(rot_off, dim=1)
        # vel = torch.cat(vel, dim=1)

        return heatmap, reg, height, dim, rot_cls, rot_off

class SubclassLaneHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassLaneHeadModule, self).__init__()
        self.model = model
    
    def forward(self, inputs):
        out = self.model.lane_head.export_onnx(inputs)
        lane_type_scores = out['lane_cls_scores'].sigmoid()
        lane_attr_scores = out['lane_attr_scores']
        lane_shape_scores = lane_attr_scores[0].sigmoid()
        lane_color_scores = lane_attr_scores[1].sigmoid()
        lane_split_scores = lane_attr_scores[2].sigmoid()
        lane_pts = out['lane_pts_preds']

        polygon_cls_scores = out['polygon_cls_scores'].sigmoid()
        polygon_attr_scores = out['polygon_attr_scores'][0].sigmoid()
        polygon_pts = out['polygon_pts_preds']

        splitpoint_cls_scores = out['splitpoint_cls_scores'].sigmoid()
        splitpoint_pts = out['splitpoint_pts_preds']

        roadedge_cls_scores = out['roadedge_cls_scores'].sigmoid()
        roadedge_attr_scores = out['roadedge_attr_scores'][0].sigmoid()
        roadedge_pts = out['roadedge_pts_preds']
        
        return lane_type_scores, lane_shape_scores, lane_color_scores, lane_split_scores, lane_pts, \
                polygon_cls_scores, polygon_attr_scores, polygon_pts, \
                splitpoint_cls_scores, splitpoint_pts, \
                roadedge_cls_scores, roadedge_attr_scores, roadedge_pts
    
class SubclassSegHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassSegHeadModule, self).__init__()
        self.model = model

    def forward(self, inputs):
        pred_seg  = self.model.seg_head.export_onnx(inputs)
        semantic_seg = pred_seg['semantic_seg'].sigmoid()
        semantic_shape_seg = pred_seg['semantic_shape_seg'].sigmoid()
        semantic_split_seg = pred_seg['semantic_split_seg'].sigmoid()
        return semantic_seg, semantic_shape_seg, semantic_split_seg

def main(args):
    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)

    # initialize parameter
    save_root=args.save_root
    img_h = 480
    img_w = 800
    num_voxel = 30000            #由20000->30000
    num_voxel_per_pillar = 32    #由20->32
    num_features = 4
    num_cameras = 7
    nx = 1024
    fusion_x_size = 180
    fusion_y_size = 64

    # generate input
    img = torch.randn(1, num_cameras, 3, img_h, img_w).cuda()
    #voxels = torch.zeros(num_voxel, num_voxel_per_pillar, num_features+6).cuda()
    voxels = torch.zeros(1, num_features+6, num_voxel, num_voxel_per_pillar).cuda()
    #num_points = torch.zeros(num_voxel).cuda()
    coors = torch.zeros(num_voxel, 4).cuda()
    coors_rpv = (coors[:,2] * nx + coors[:,3]).to(torch.int32) # input 2
    # coors_rpv_float = coors_rpv.to(torch.float)

    # img_feat_downsample = torch.zeros(1, 80, fusion_y_size*2, fusion_x_size*2).cuda()
    img_feat_downsample = torch.zeros(1, 80, fusion_y_size, fusion_x_size).cuda()
    img_feat = torch.zeros(1, 256, fusion_y_size, fusion_x_size).cuda()
    lidar_feat = torch.zeros(1, 256, fusion_y_size, fusion_x_size).cuda()
    bev_feat = torch.zeros(1, 128, fusion_y_size, fusion_x_size).cuda()
    # get infer model
    camera_infer = SubclassCameraModule(model).eval()
    lidar_infer = SubclassLidarModule(model, num_voxel_per_pillar, num_features, fusion_x_size).eval()
    fusionbackbone_infer = SubclassFusionBackboneModule(model).eval()

    obj_head_infer = SubclassObjHeadModuleRot(model).eval()
    lane_head_infer = SubclassLaneHeadModule(model).eval()
    # seg_head_infer = SubclassSegHeadModule(model).eval()
    occ_head_infer = SubclassOccModule(model, args.roadside).eval()

    downsample_model = model.view_transform.downsample
    downsample_model.eval()
    Path(save_root).mkdir(exist_ok=True,parents=True)
    
    ############seg_head_onnx######################
    occ_head_onnx = f"{save_root}/occ.head.onnx"
    bev_feat = torch.rand(1, 128, fusion_y_size, fusion_x_size).cuda()
    # bev_feat = np.fromfile("weights/v7_0415/epoch_37/bev_feat_.bin", dtype=np.float32).reshape(1, 128, fusion_y_size, fusion_x_size)
    # bev_feat = torch.from_numpy(bev_feat).cuda()
    if args.roadside:
        out_occ, out_height, out_roadside = occ_head_infer(bev_feat)
        out_roadside.clone().cpu().detach().numpy().reshape(-1).tofile(f"{save_root}/out_roadside.bin")
    else:
        out_occ, out_height = occ_head_infer(bev_feat)
    
    bev_feat.clone().cpu().detach().numpy().reshape(-1).tofile(f"{save_root}/bevfeats.bin")
    out_occ.clone().cpu().detach().numpy().reshape(-1).tofile(f"{save_root}/out_occ.bin")
    out_height.clone().cpu().detach().numpy().reshape(-1).tofile(f"{save_root}/out_height.bin")
    
    if args.roadside:
        torch.onnx.export(occ_head_infer, bev_feat, occ_head_onnx,
                input_names=["bev_feat"],
                output_names=["pred_occ", "pred_height", "pred_roadside"],
                opset_version=11,
                do_constant_folding=True)
    else:
        torch.onnx.export(occ_head_infer, bev_feat, occ_head_onnx,
            input_names=["bev_feat"],
            output_names=["pred_occ", "pred_height"],
            opset_version=11,
            do_constant_folding=True)
    onnx_orig = onnx.load(occ_head_onnx)
    
    # for node in onnx_orig.graph.node:
    #     if node.op_type == "ArgMax":
    #         print(node)
    #         node.attribute.append(onnx.helper.make_attribute("select_last_index", 0))
    onnx_simp, check = simplify(onnx_orig)
    assert check, "Simplified ONNX model could not be validated"
    onnx.save(onnx_simp, occ_head_onnx)
    print(f"🚀 The export is completed. ONNX save as {occ_head_onnx} 🤗, Have a nice day~")
    
if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("torch.backends.cuda.matmul.allow_tf32:", torch.backends.cuda.matmul.allow_tf32)
    print("torch.backends.cudnn.allow_tf32:", torch.backends.cudnn.allow_tf32)
    args = parse_args()
    main(args)
