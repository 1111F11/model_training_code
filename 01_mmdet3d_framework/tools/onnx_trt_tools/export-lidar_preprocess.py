# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv
from mmengine.config import Config
from mmdet3d.models.data_preprocessors import Det3DDataPreprocessor
from torch import nn
import torch
import numpy as np
import glob
import os

# voxel_size = [0.15, 0.15, 8.0]
# point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]

# voxel_layer=dict(
#     max_num_points=20,
#     voxel_size=voxel_size,
#     point_cloud_range=point_cloud_range,
#     max_voxels=(30000, 40000))

class LidarPreprocess():
    def __init__(self, config):
        self.config = Config.fromfile(config)
        self.voxel_layer = self.config['model']['data_preprocessor']['voxel_layer']
        self.preprocess = Det3DDataPreprocessor(voxel=True, voxel_type='hard', voxel_layer=self.voxel_layer)
        self.point_cloud_range = self.voxel_layer['point_cloud_range']
        self.voxel_size = self.voxel_layer['voxel_size']
        self.vx = self.voxel_size[0]
        self.vy = self.voxel_size[1]
        self.vz = self.voxel_size[2]
        self.x_offset = self.vx / 2 + self.point_cloud_range[0]
        self.y_offset = self.vy / 2 + self.point_cloud_range[1]
        self.z_offset = self.vz / 2 + self.point_cloud_range[2]
        self.max_pillar_num = self.voxel_layer['max_voxels'][1]

    def pillar_encoder_precprocess(self, features, num_points, coors):
        features_ls = [features]

        # Find distance of x, y, and z from cluster center
        points_mean = features[:, :, :3].sum(
            dim=1, keepdim=True) / num_points.type_as(features).view(
                -1, 1, 1)
        f_cluster = features[:, :, :3] - points_mean
        features_ls.append(f_cluster)

        dtype = features.dtype
        f_center = torch.zeros_like(features[:, :, :3])
        f_center[:, :, 0] = features[:, :, 0] - (coors[:, 3].to(dtype).unsqueeze(1) * self.vx + self.x_offset)
        f_center[:, :, 1] = features[:, :, 1] - (coors[:, 2].to(dtype).unsqueeze(1) * self.vy + self.y_offset)
        f_center[:, :, 2] = features[:, :, 2] - (coors[:, 1].to(dtype).unsqueeze(1) * self.vz + self.z_offset)
        features_ls.append(f_center)

        # Combine together feature decorations
        features = torch.cat(features_ls, dim=-1)
        # The feature decorations were calculated without regard to whether
        # pillar was empty. Need to ensure that
        # empty pillars remain set to zeros.
        voxel_count = features.shape[1]
        mask = get_paddings_indicator(num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(features)
        features *= mask
        return features

    def generate_onnx_lidar_single_input(self, points):
        if not isinstance(points, list):
            points = [points]

        # transfer input to torch
        points = torch.tensor(points)
        nx = int((self.point_cloud_range[3] - self.point_cloud_range[0]) / self.voxel_size[0])
        nx = torch.tensor(nx)

        # initial preprocess and do voxelize
        voxel_dict = self.preprocess.voxelize(points, None)

        features = self.pillar_encoder_precprocess(voxel_dict['voxels'], voxel_dict['num_points'], voxel_dict['coors'])
        fill_features = torch.zeros([self.max_pillar_num - features.shape[0],
                             features.shape[1],features.shape[2]],
                             dtype=features.dtype)
        features = torch.cat([features, fill_features], 0)
        features = features.permute(2, 0, 1)
        features = torch.unsqueeze(features, 0)

        coors = voxel_dict['coors']
        coors_rpv = coors[:,2] * nx + coors[:,3] # input 2
        coors_rpv_float = coors_rpv.to(torch.float)

        return features, coors_rpv_float


def get_paddings_indicator(actual_num,
                           max_num,
                           axis):
    """Create boolean mask by actually number of a padded tensor.

    Args:
        actual_num (torch.Tensor): Actual number of points in each voxel.
        max_num (int): Max number of points in each voxel

    Returns:
        torch.Tensor: Mask indicates which points are valid inside a voxel.
    """
    actual_num = torch.unsqueeze(actual_num, axis + 1)
    # tiled_actual_num: [N, M, 1]
    max_num_shape = [1] * len(actual_num.shape)
    max_num_shape[axis + 1] = -1
    max_num = torch.arange(
        max_num, dtype=torch.int, device=actual_num.device).view(max_num_shape)
    # tiled_actual_num: [[3,3,3,3,3], [4,4,4,4,4], [2,2,2,2,2]]
    # tiled_max_num: [[0,1,2,3,4], [0,1,2,3,4], [0,1,2,3,4]]
    paddings_indicator = actual_num.int() > max_num
    # paddings_indicator shape: [batch_size, max_num]
    return paddings_indicator


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('config', help='Config file')
    parser.add_argument(  
        '--device', default='cuda:0', help='Device used for inference')  #cuda:0
    parser.add_argument(
        '--cam-type',
        type=str,
        default='CAM_FRONT',
        help='choose camera type to inference')
    args = parser.parse_args()
    return args

def main(args):
    lidar_preprocess = LidarPreprocess(args.config)
    root_path = '/media/shengmin/dataset8t/preprocess'
    pcd_list = glob.glob("{}/pcd/*.bin".format(root_path), recursive=True)

    for pcd in pcd_list:
        points = np.fromfile(pcd, dtype=np.float32)
        points = points.reshape(-1, 4)

        # feed config path, and call generate_onnx_lidar_single_input()
        features, coors_rpv_float = lidar_preprocess.generate_onnx_lidar_single_input(points)

        features = features.detach().cpu().numpy()
        coors_rpv_float = coors_rpv_float.detach().cpu().numpy()

        _, tail = os.path.split(pcd)
        feat_path = os.path.join(root_path, 'features', tail)
        coors_path = os.path.join(root_path, 'coors_rpv_float', tail)
        features.tofile(feat_path)
        coors_rpv_float.tofile(coors_path)

if __name__ == '__main__':
    args = parse_args()
    main(args)
