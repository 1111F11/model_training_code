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

class SubclassLaneHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassLaneHeadModule, self).__init__()
        self.model = model

    def forward(self, inputs):
        out = self.model.lane_head.export_onnx(inputs)
        all_scores = out['all_cls_scores']
        all_scores_shape = out['all_cls_scores_shape']
        all_scores_color = out['all_cls_scores_color']
        all_pts = out['all_pts_preds']
        return all_scores, all_scores_shape, all_scores_color, all_pts
    
class SubclassSegHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassSegHeadModule, self).__init__()
        self.model = model

    def forward(self, inputs):
        out = self.model.seg_head.predict(inputs, None)[0]
        pred_semantic_seg = out.pred_semantic_seg.data #(4,180,200)
        return pred_semantic_seg
        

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


class SubclassCameraModule7v(nn.Module):
    def __init__(self, model):
        super(SubclassCameraModule7v, self).__init__()
        self.model = model

    def forward(self, img1, img2, img3, img4, img5, img6, img7):
        B, C, H, W = img1.size()
        N = 7
        img = torch.stack([img1, img2, img3, img4, img5, img6, img7], dim=1)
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
        if x.shape[3] != self.traget_out_x:
            pad_size = self.traget_out_x - x.shape[3]
            x = F.pad(x, (pad_size, 0, 0, 0), 'constant', 0.0)
        return x
        

class SubclassBEVBackBoneModule(nn.Module):
    def __init__(self, model):
        super(SubclassBEVBackBoneModule, self).__init__()
        self.model = model

    def forward(self, x):
        x = self.model.view_transform.downsample(x)
        x = self.model.pts_backbone(x)
        x = self.model.pts_neck(x)
        return x
            

class SubclassCenterHeadModuleCamera(nn.Module):
    def __init__(self, model):
        super(SubclassCenterHeadModuleCamera, self).__init__()
        self.model = model

    def forward(self, bev_feat):
        preds_dict = self.model.bbox_head([bev_feat])
        return self.get_boxes(preds_dict)

    def get_boxes(self, preds_dicts):
        reg = []
        height = []
        dim = []
        rot = []
        vel = []
        heatmap = []
        for task_id, preds_dict in enumerate(preds_dicts):
            heatmap.append(preds_dict[0]['heatmap'])
            reg.append(preds_dict[0]['reg'])
            height.append(preds_dict[0]['height'])
            dim.append(preds_dict[0]['dim'])
            rot.append(preds_dict[0]['rot'])

            if 'vel' in preds_dict[0]:
                vel.append(preds_dict[0]['vel'])

        heatmap = torch.cat(heatmap, dim=1)
        reg = torch.cat(reg, dim=1)
        height = torch.cat(height, dim=1)
        dim = torch.cat(dim, dim=1)
        rot = torch.cat(rot, dim=1)
        vel = torch.cat(vel, dim=1)

        return heatmap, reg, height, dim, rot, vel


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
    # fusion_x_size = 180
    # fusion_y_size = 64
    fusion_x_size = 180
    fusion_y_size = 64

    # generate input
    img = torch.randn(1, num_cameras, 3, img_h, img_w).cuda()
    img1 = torch.randn(1, 3, img_h, img_w).cuda()
    img2 = torch.randn(1, 3, img_h, img_w).cuda()
    img3 = torch.randn(1, 3, img_h, img_w).cuda()
    img4 = torch.randn(1, 3, img_h, img_w).cuda()
    img5 = torch.randn(1, 3, img_h, img_w).cuda()
    img6 = torch.randn(1, 3, img_h, img_w).cuda()
    img7 = torch.randn(1, 3, img_h, img_w).cuda()
    #voxels = torch.zeros(num_voxel, num_voxel_per_pillar, num_features+6).cuda()
    voxels = torch.zeros(1, num_features+6, num_voxel, num_voxel_per_pillar).cuda()
    #num_points = torch.zeros(num_voxel).cuda()
    coors = torch.zeros(num_voxel, 4).cuda()
    coors_rpv = coors[:,2] * nx + coors[:,3] # input 2
    coors_rpv_float = coors_rpv.to(torch.float)

    # img_feat_downsample = torch.zeros(1, 80, fusion_y_size*2, fusion_x_size*2).cuda()
    # img_feat_downsample = torch.zeros(1, 64, fusion_y_size, fusion_x_size).cuda()
    # img_feat = torch.zeros(1, 64, fusion_y_size, fusion_x_size).cuda() # #(1,256,64,180)
    bev_feat_downsample = torch.zeros(1, 64, fusion_y_size, fusion_x_size).cuda()
    bev_feat = torch.zeros(1, 256, fusion_y_size, fusion_x_size).cuda() # #(1,256,64,180)
    lidar_feat = torch.zeros(1, 256, fusion_y_size, fusion_x_size).cuda()

    # get infer model
    camera_infer = SubclassCameraModule(model).eval()
    camera_infer_7v = SubclassCameraModule7v(model).eval()
    bevbackbone_infer = SubclassBEVBackBoneModule(model).eval()
    # lidar_infer = SubclassLiderModule(model, num_voxel_per_pillar, num_features, fusion_x_size).eval()
    head_infer = SubclassCenterHeadModuleCamera(model).eval()

    downsample_model = model.view_transform.downsample
    downsample_model.eval()

    camera_backbone_onnx = f"{save_root}/camera.backbone.onnx"
    torch.onnx.export(camera_infer, (img),
                      camera_backbone_onnx,  
                      input_names=["img"],
                      output_names=["camera_feature","camera_depth_weights"],
                      opset_version=11,
                      do_constant_folding=True,
                    )
    camera_backbone_onnx_7v = f"{save_root}/camera.backbone7v.onnx"
    cam_input_view = ['camera_front_wide', 'camera_front_narrow', 'camera_front_right', 
                      'camera_front_left', 'camera_back', 'camera_back_left', 'camera_back_right']
    torch.onnx.export(camera_infer_7v, (img1,img2,img3,img4,img5,img6,img7),
                      camera_backbone_onnx_7v,  
                    #   input_names=["img_1","img_2","img_3","img_4","img_5","img_6","img_7"],
                      input_names=cam_input_view,
                      output_names=["camera_feature","camera_depth_weights"],
                      opset_version=11,
                      do_constant_folding=True,
                    )

    camera_vtransform_onnx = f"{save_root}/camera.vtransform.onnx"
    torch.onnx.export(
            # downsample_model,
            bevbackbone_infer,
            bev_feat_downsample,
            camera_vtransform_onnx,
            input_names=["bev_feat_downsample"],
            output_names=["bev_feat"],
            opset_version=11,
            do_constant_folding=True,
        )
    
    # bevbackbone_onnx = f"{save_root}/camera.bevbackbone.onnx"
    # torch.onnx.export(
    #         downsample_model,
    #         bev_feat,
    #         bevbackbone_onnx,
    #         input_names=["img_feat_downsample"],
    #         output_names=["feat_out"],
    #         opset_version=11,
    #         do_constant_folding=True,
    #     )

    lidar_backbone_onnx = f"{save_root}/lidar.backbone.onnx"
    # torch.onnx.export(lidar_infer, (voxels, coors_rpv_float), lidar_backbone_onnx, 
    #         input_names=["voxels", "coors_rpv_float"],
    #         output_names=["lidar_feature"],
    #         opset_version=11,
    #         do_constant_folding=True,
    #     )

    fusion_head_onnx = f"{save_root}/center_head.onnx"
   
    torch.onnx.export(head_infer, (bev_feat), fusion_head_onnx,
            input_names=["bev_feat", ],
            output_names=["heatmap", "reg", "height", "dim", "rot", "vel"],
            opset_version=11,
            do_constant_folding=True, 
        )
   
    img = img.detach().cpu().numpy()
    img1 = img1.detach().cpu().numpy()
    img2 = img2.detach().cpu().numpy()
    img3 = img3.detach().cpu().numpy()
    img4 = img4.detach().cpu().numpy()
    img5 = img5.detach().cpu().numpy()
    img6 = img6.detach().cpu().numpy()
    img7 = img7.detach().cpu().numpy()
    # voxels = voxels.detach().cpu().numpy()
    #num_points = num_points.detach().cpu().numpy()
    # coors = coors.detach().cpu().numpy()
    # coors_rpv_float = coors_rpv_float.detach().cpu().numpy()
    bev_feat_downsample = bev_feat_downsample.detach().cpu().numpy()
    bev_feat = bev_feat.detach().cpu().numpy()

    img.tofile(f"{save_root}/img_input.bin")
    bev_feat_downsample.tofile(f"{save_root}/bev_feat_downsample.bin")
    bev_feat.tofile(f"{save_root}/bev_feat.bin")
    #front_wide', 'front_narrow', 'front_right', 'front_left', 'back', 'back_left', 'back_right'
    img1.tofile(f"{save_root}/camera_front_wide.bin")
    img2.tofile(f"{save_root}/camera_front_narrow.bin")
    img3.tofile(f"{save_root}/camera_front_right.bin")
    img4.tofile(f"{save_root}/camera_front_left.bin")
    img5.tofile(f"{save_root}/camera_back.bin")
    img6.tofile(f"{save_root}/camera_back_left.bin")
    img7.tofile(f"{save_root}/camera_back_right.bin")


if __name__ == '__main__':
    args = parse_args()
    main(args)
