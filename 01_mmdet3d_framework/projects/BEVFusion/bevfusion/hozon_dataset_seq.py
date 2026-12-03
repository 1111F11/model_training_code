# Copyright (c) OpenMMLab. All rights reserved.
import os
from os import path as osp
from typing import Callable, List, Union

import numpy as np

from mmdet3d.registry import DATASETS
from mmdet3d.structures import LiDARInstance3DBoxes
from mmdet3d.structures.bbox_3d.cam_box3d import CameraInstance3DBoxes
from mmdet3d.datasets.det3d_dataset import Det3DDataset
from projects.BEVFusion.bevfusion.hozon_dataset import HozonDataset
import torch

@DATASETS.register_module()
class HozonDatasetSeq(HozonDataset):
    r"""NuScenes Dataset.

    This class serves as the API for experiments on the NuScenes Dataset.

    Please refer to `NuScenes Dataset <https://www.nuscenes.org/download>`_
    for data downloading.

    Args:
        data_root (str): Path of dataset root.
        ann_file (str): Path of annotation file.
        pipeline (list[dict]): Pipeline used for data processing.
            Defaults to [].
        box_type_3d (str): Type of 3D box of this dataset.
            Based on the `box_type_3d`, the dataset will encapsulate the box
            to its original format then converted them to `box_type_3d`.
            Defaults to 'LiDAR' in this dataset. Available options includes:

            - 'LiDAR': Box in LiDAR coordinates.
            - 'Depth': Box in depth coordinates, usually for indoor dataset.
            - 'Camera': Box in camera coordinates.
        load_type (str): Type of loading mode. Defaults to 'frame_based'.

            - 'frame_based': Load all of the instances in the frame.
            - 'mv_image_based': Load all of the instances in the frame and need
                to convert to the FOV-based data type to support image-based
                detector.
            - 'fov_image_based': Only load the instances inside the default
                cam, and need to convert to the FOV-based data type to support
                image-based detector.
        modality (dict): Modality to specify the sensor data used as input.
            Defaults to dict(use_camera=False, use_lidar=True).
        filter_empty_gt (bool): Whether to filter the data with empty GT.
            If it's set to be True, the example with empty annotations after
            data pipeline will be dropped and a random example will be chosen
            in `__getitem__`. Defaults to True.
        test_mode (bool): Whether the dataset is in test mode.
            Defaults to False.
        with_velocity (bool): Whether to include velocity prediction
            into the experiments. Defaults to True.
        use_valid_flag (bool): Whether to use `use_valid_flag` key
            in the info file as mask to filter gt_boxes and gt_names.
            Defaults to False.
   """

    def __init__(self,
                 data_root: str,
                 ann_file: str,
                 pipeline: List[Union[dict, Callable]] = [],
                 box_type_3d: str = 'LiDAR',
                 load_type: str = 'frame_based',
                 modality: dict = dict(
                     use_camera=False,
                     use_lidar=True,
                 ),
                 filter_empty_gt: bool = True,
                 test_mode: bool = False,
                 with_velocity: bool = True,
                 use_valid_flag: bool = False,
                 queue_length=4,
                 **kwargs) -> None:
        super().__init__(
            data_root,ann_file,pipeline,box_type_3d,load_type,modality,filter_empty_gt,
            test_mode,with_velocity,use_valid_flag,**kwargs)
        self.queue_length = queue_length

    def prepare_train_data(self, index):
        """
        Training data preparation.
        Args:
            index (int): Index for accessing the target data.
        Returns:
            dict: Training data dict of the corresponding index.
        """
        data_queue = []

        final_index = index
        first_index = index - self.queue_length +1
        if first_index < 0:
            return None
        
        input_dict = self.get_data_info(final_index)
        if input_dict is None and input_dict['prev'] == 'null':
            return None
        first_input_dict = self.get_data_info(first_index)
        if first_input_dict is None and first_input_dict['next'] == 'null':
            return None
        # ensure the first and final frame in same scene
        if first_input_dict['scene_token'] != input_dict['scene_token']:
            return None

        # get all indices list
        queue_indices = list(range(first_index, final_index+1))
        data_input = []
        next_token = 'null'
        for i,index in enumerate(queue_indices):
            input_dict = self.get_data_info(index)
            cur_token = input_dict['token']
            if i !=0 and cur_token != next_token:
                print('seq continue error')
                return None
            example = self.pipeline(input_dict)
            next_token = input_dict['next']
            if example is None:
                return None
            data_queue.append(example)
            # data_input.append(input_dict)

        example = self.union2one(data_queue)
        return example

    def union2one(self, data_queue):
        # inputs
        points = [data['inputs']['points'] for data in data_queue]
        img = torch.stack([data['inputs']['img'] for data in data_queue], axis=0)

        # data_samples
        cam2img = np.stack([data['data_samples'].cam2img for data in data_queue], axis=0)
        cam2lidar = np.stack([data['data_samples'].cam2lidar for data in data_queue], axis=0)
        lidar2cam = np.stack([data['data_samples'].lidar2cam for data in data_queue], axis=0)
        lidar2img = np.stack([data['data_samples'].lidar2img for data in data_queue], axis=0)
        sample_idx = [data['data_samples'].sample_idx for data in data_queue]
        img_path = [data['data_samples'].img_path for data in data_queue]
        lidar_path = [data['data_samples'].lidar_path for data in data_queue]
        ori_cam2img = np.stack([data['data_samples'].ori_cam2img for data in data_queue], axis=0)
        img_aug_matrix = [data['data_samples'].img_aug_matrix for data in data_queue]
        ego2global = [data['data_samples'].ego2global for data in data_queue]
        # gt
        # gt_depth = [data['data_samples'].gt_depth for data in data_queue]
        # gt_instances_2d = [data['data_samples'].gt_instances_2d for data in data_queue]
        # gt_instances_2d_lane = [data['data_samples'].gt_instances_2d_lane for data in data_queue]

        # gt_instances_3d = [data['data_samples'].gt_instances_3d for data in data_queue]
        # gt_instances_lane = [data['data_samples'].gt_instances_lane for data in data_queue]
        # gt_instances_lane_polygon = [data['data_samples'].gt_instances_lane_polygon for data in data_queue]
        # gt_instances_lane_roadedge = [data['data_samples'].gt_instances_lane_roadedge for data in data_queue]
        # gt_instances_lane_splitpoint = [data['data_samples'].gt_instances_lane_splitpoint for data in data_queue]


        # fill data_queue
        data_queue[-1]['inputs']['points'] = points
        data_queue[-1]['inputs']['img'] = img

        meta_info = {
            'cam2img':cam2img,
            'cam2lidar':cam2lidar,
            'lidar2cam':lidar2cam,
            'lidar2img':lidar2img,
            'sample_idx':sample_idx,
            'img_path':img_path,
            'lidar_path':lidar_path,
            'ori_cam2img':ori_cam2img,
            'img_aug_matrix':img_aug_matrix,
            'ego2global':ego2global
        }

        data_queue[-1]['data_samples'].set_metainfo(meta_info)
        return data_queue[-1]

    def parse_ann_info(self, info: dict) -> Union[dict, None]:
        """Process the `instances` in data info to `ann_info`.

        In `Custom3DDataset`, we simply concatenate all the field
        in `instances` to `np.ndarray`, you can do the specific
        process in subclass. You have to convert `gt_bboxes_3d`
        to different coordinates according to the task.

        Args:
            info (dict): Info dict.

        Returns:
            dict or None: Processed `ann_info`.
        """
        # add s or gt prefix for most keys after concat
        # we only process 3d annotations here, the corresponding
        # 2d annotation process is in the `LoadAnnotations3D`
        # in `transforms`
        ann_info = super().parse_ann_info(info)
        return ann_info

    def __getitem__(self, idx):
        """Get item from infos according to the given index.
        Returns:
            dict: Data dictionary of the corresponding index.
        """
        if self.test_mode:
            return self.prepare_test_data(idx)
        while True:
            data = self.prepare_train_data(idx)
            if data is None:
                # idx = self._rand_another()
                idx = idx + 1
                continue
            return data