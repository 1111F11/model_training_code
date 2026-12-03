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
    args = parser.parse_args()
    return args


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

class SubclassLiderModule(torch.nn.Module):
    def __init__(self, pp_model, num_voxel_per_pillar, num_features, traget_out_x):
        super(SubclassLiderModule, self, ).__init__()
        self.model = pp_model
        self.output_shape = pp_model.cfg.model.pts_middle_encoder.output_shape
        self.in_channels = pp_model.cfg.model.pts_middle_encoder.in_channels
        self.pts_bbox_head = pp_model.pts_bbox_head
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
        # extra feat 
        z_feat = gather_features[:, 2, :, :].unsqueeze(1)
        z_feat_max = torch.max(z_feat, dim=3, keepdim=True)[0]
        z_feat_max = torch.clamp(z_feat_max, min=0.01001, max=3.0)
        z_feat_exp = torch.exp(2.5*z_feat_max) - 1.0 #torch.ones_like(z_feat_max)
        z_feat_log = 1.0 + torch.log(2.5*z_feat_max) #torch.ones_like(z_feat_max) + torch.log(2.5*z_feat_max)

        # PointNet
        voxel_features_new = self.PointNet(gather_features)

        # concat z feats
        voxel_features_new = torch.cat([voxel_features_new, z_feat_exp, z_feat_log], dim=1)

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
        if x.shape[3] != self.traget_out_x:
            pad_size = self.traget_out_x - x.shape[3]
            x = F.pad(x, (pad_size, 0, 0, 0), 'constant', 0.0)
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

class SubclassFusionHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassFusionHeadModule, self).__init__()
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

            if 'vel' in preds_dict[0]:
                vel.append(preds_dict[0]['vel'])

        heatmap = torch.cat(heatmap, dim=1).sigmoid()
        reg = torch.cat(reg, dim=1)
        height = torch.cat(height, dim=1)
        dim = torch.exp(torch.cat(dim, dim=1))
        rot_cls = torch.cat(rot_cls, dim=1)
        rot_off = torch.cat(rot_off, dim=1)
        vel = torch.cat(vel, dim=1)

        return heatmap, reg, height, dim, rot_cls, rot_off, vel

class SubclassLaneHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassLaneHeadModule, self).__init__()
        self.model = model
    
    def forward(self, inputs):
        out = self.model.lane_head.export_onnx(inputs)
        all_scores = out['all_cls_scores']
        all_scores_attrs = out['all_attr_scores']
        all_scores_shape = all_scores_attrs[0]
        all_scores_color = all_scores_attrs[1]
        all_scores_split = all_scores_attrs[2]
        all_pts = out['all_pts_preds']
        all_scores_polygon = out['all_cls_scores_polygon']
        all_pts_polygon = out['all_pts_preds_polygon']
        all_scores_attrs_polygon = out['all_attr_scores_polygon']
        all_scores_arrow = all_scores_attrs_polygon[0]
        all_scores_splitpoint = out['all_cls_scores_splitpoint']
        all_pts_splitpoint = out['all_pts_preds_splitpoint']
        return all_scores, all_scores_shape, all_scores_color, all_scores_split, all_pts, \
                all_scores_polygon, all_scores_arrow, all_pts_polygon, \
                all_scores_splitpoint, all_pts_splitpoint
    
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
    num_voxel = 20000
    num_voxel_per_pillar = 20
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
    coors_rpv = coors[:,2] * nx + coors[:,3] # input 2
    coors_rpv_float = coors_rpv.to(torch.float)

    # img_feat_downsample = torch.zeros(1, 80, fusion_y_size*2, fusion_x_size*2).cuda()
    img_feat_downsample = torch.zeros(1, 80, fusion_y_size, fusion_x_size).cuda()
    img_feat = torch.zeros(1, 256, fusion_y_size, fusion_x_size).cuda()
    lidar_feat = torch.zeros(1, 256, fusion_y_size, fusion_x_size).cuda()
    bev_feat = torch.zeros(1, 128, fusion_y_size, fusion_x_size).cuda()
    # get infer model
    camera_infer = SubclassCameraModule(model).eval()
    lidar_infer = SubclassLiderModule(model, num_voxel_per_pillar, num_features, fusion_x_size).eval()
    fusionbackbone_infer = SubclassFusionBackboneModule(model).eval()
    head_infer = SubclassFusionHeadModule(model).eval()
    lane_head_infer = SubclassLaneHeadModule(model).eval()
    seg_head_infer = SubclassSegHeadModule(model).eval()

    downsample_model = model.view_transform.downsample
    downsample_model.eval()
    Path(save_root).mkdir(exist_ok=True,parents=True)
    camera_backbone_onnx = f"{save_root}/camera.backbone.onnx"
    torch.onnx.export(camera_infer, (img),
                      camera_backbone_onnx,  
                      input_names=["img"],
                      output_names=["camera_feature","camera_depth_weights"],
                      opset_version=11,
                      do_constant_folding=True,
                    )

    camera_vtransform_onnx = f"{save_root}/camera.vtransform.onnx"
    torch.onnx.export(
            downsample_model,
            img_feat_downsample,
            camera_vtransform_onnx,
            input_names=["img_feat_downsample"],
            output_names=["img_feat"],
            opset_version=11,
            do_constant_folding=True,
        )

    lidar_backbone_onnx = f"{save_root}/lidar.backbone.onnx"
    torch.onnx.export(lidar_infer, (voxels, coors_rpv_float), lidar_backbone_onnx, 
            input_names=["voxels", "coors_rpv_float"],
            output_names=["lidar_feat"],
            opset_version=11,
            do_constant_folding=True,
        )

    fusionbackbone_onnx = f"{save_root}/fusion_backbone.onnx"
    torch.onnx.export(fusionbackbone_infer, (img_feat, lidar_feat), fusionbackbone_onnx,
            input_names=["img_feat", "lidar_feat"],
            output_names=["bev_feat"],
            opset_version=11,
            do_constant_folding=True, 
        )
    
    fusion_head_onnx = f"{save_root}/fusion_head.onnx"
    torch.onnx.export(head_infer, bev_feat, fusion_head_onnx,
            input_names=["bev_feat"],
            output_names=["heatmap", "reg", "height", "dim", "rot_cls", "rot_off", "vel"],
            opset_version=11,
            do_constant_folding=True, 
        )
    
    lane_head_onnx = f"{save_root}/lane_head.onnx"
    torch.onnx.export(lane_head_infer, bev_feat, lane_head_onnx, 
            input_names=["bev_feat"],
             output_names=["all_scores", "all_scores_shape", "all_scores_color", "all_scores_split", "all_pts",\
                           "all_scores_polygon", "all_scores_arrow", "all_pts_polygon", "all_scores_splitpoint", "all_pts_splitpoint"],
            opset_version=11,
            do_constant_folding=False,
        )
    onnx_orig = onnx.load(lane_head_onnx)
    onnx_simp, check = simplify(onnx_orig)
    assert check, "Simplified ONNX model could not be validated"
    onnx.save(onnx_simp, lane_head_onnx)
    print(f"🚀 The export is completed. ONNX save as {lane_head_onnx} 🤗, Have a nice day~")

    seg_head_onnx = f"{save_root}/seg_head.onnx"
    torch.onnx.export(seg_head_infer, bev_feat, seg_head_onnx, 
            input_names=["bev_feat"],
            output_names=["semantic_seg", "semantic_shape_seg", "semantic_split_seg"],
            opset_version=11,
            do_constant_folding=True,
        )
    onnx_orig = onnx.load(seg_head_onnx)
    onnx_simp, check = simplify(onnx_orig)
    assert check, "Simplified ONNX model could not be validated"
    onnx.save(onnx_simp, seg_head_onnx)
    print(f"🚀 The export is completed. ONNX save as {seg_head_onnx} 🤗, Have a nice day~")
    
if __name__ == '__main__':
    args = parse_args()
    main(args)
