# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv

from mmdet3d.apis import inference_multi_modality_detector, init_model
from mmdet3d.registry import VISUALIZERS
from torch import nn
import torch
import onnx
from onnxsim import simplify

def parse_args():
    parser = ArgumentParser()
    # parser.add_argument('pcd', help='Point cloud file')
    # parser.add_argument('img', help='image file')
    # parser.add_argument('ann', help='ann file')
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

    

    def get_cam_feats_deepth(self, x, d):
        B, N, C, fH, fW = x.shape

        x = x.view(B * N, C, fH, fW)

        x = self.depthnet(x)
        depth = x[:, :self.D].softmax(dim=1)
        # x = depth.unsqueeze(1) * x[:, self.D:(self.D + self.C)].unsqueeze(2)
        feat  = x[:, self.D : (self.D + self.C)].permute(0, 2, 3, 1)

        # x = x.view(B, N, self.C, self.D, fH, fW)
        # x = x.permute(0, 1, 3, 4, 5, 2)
        return feat,depth
    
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
        
        x = get_cam_feats(self.model.view_transform, x)
        
        return x
    

def main(args):
    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)

    device='cuda:0'
    model = model.to(device)

    # # test a single image and point cloud sample
    # data = inference_multi_modality_detector(model, args.pcd, args.img,
    #                                                  args.ann, args.cam_type)
    
    # B, N, C, H, W = data['inputs']['img'].unsqueeze(dim=0).size()
    # img = data['inputs']['imgs']

    img=torch.randn(1, 7, 3, 480, 800).cuda()
    camera_model = SubclassCameraModule(model)
    camera_model.eval()


    downsample_in = torch.zeros(1, 80, 360, 400).cuda()
    downsample_model = model.view_transform.downsample
    downsample_model.eval()
    

    with torch.no_grad():
        # save_root="/home/lengjing/dingzifan/mmdetection3d-main/work_dirs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d"
        save_root = args.save_root
        camera_backbone_onnx = f"{save_root}/camera.backbone.onnx"
        torch.onnx.export(
            camera_model,
            (img),
            camera_backbone_onnx,
            input_names=["img"],
            output_names=["camera_feature","camera_depth_weights"],
            opset_version=11,
            do_constant_folding=True,
        )

        onnx_orig = onnx.load(camera_backbone_onnx)
        onnx_simp, check = simplify(onnx_orig)
        assert check, "Simplified ONNX model could not be validated"
        onnx.save(onnx_simp, camera_backbone_onnx)
        print(f"🚀 The export is completed. ONNX save as {camera_backbone_onnx} 🤗, Have a nice day~")


        camera_vtransform_onnx = f"{save_root}/camera.vtransform.onnx"
        torch.onnx.export(
            downsample_model,
            downsample_in,
            camera_vtransform_onnx,
            input_names=["feat_in"],
            output_names=["feat_out"],
            opset_version=11,
            do_constant_folding=True,
        )
        print(f"🚀 The export is completed. ONNX save as {camera_vtransform_onnx} 🤗, Have a nice day~")


if __name__ == '__main__':
    args = parse_args()
    main(args)
