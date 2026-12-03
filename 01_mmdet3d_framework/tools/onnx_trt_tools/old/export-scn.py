# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv

from mmdet3d.apis import inference_multi_modality_detector, init_model
from mmdet3d.registry import VISUALIZERS
from torch import nn
import torch
import onnx
from onnxsim import simplify
import tools.onnx_trt_tools.exptool as exptool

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


class SubclassliderModule(nn.Module):
    def __init__(self, model):
        super(SubclassliderModule, self).__init__()
        self.model = model

    def forward(self, feats,coords,batch_size):
        x = self.model.pts_middle_encoder(feats, coords, batch_size)
        return x
    



def main(args):
    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)
    voxels = torch.zeros(1, 5).cuda()
    coors  = torch.zeros(1, 4).int().cuda()
    batch_size = 1
    # save_root="/home/lengjing/dingzifan/mmdetection3d-main/work_dirs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d"
    save_root = args.save_root
    lidar_backbone_onnx = f"{save_root}/lidar.backbone.xyz.onnx"
    exptool.export_onnx(model.pts_middle_encoder, voxels, coors, batch_size, 0, lidar_backbone_onnx)
   

if __name__ == '__main__':
    args = parse_args()
    main(args)
