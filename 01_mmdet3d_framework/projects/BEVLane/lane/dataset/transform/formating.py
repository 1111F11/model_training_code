from mmdet3d.datasets.transforms.formating import Pack3DDetInputs,to_tensor
from typing import List, Sequence, Union

import numpy as np
from mmengine.structures import InstanceData

from mmdet3d.registry import TRANSFORMS
from mmdet3d.structures import BaseInstance3DBoxes, Det3DDataSample, PointData
from mmdet3d.structures.points import BasePoints

@TRANSFORMS.register_module()
class Pack3DLaneInputs(Pack3DDetInputs):
    INPUTS_KEYS = ['points', 'img']
    INSTANCEDATA_3D_KEYS = [
        'gt_lanes_3d', 'gt_lanes_type', 'gt_lanes_shape', 'gt_lanes_color',
        'gt_lanes_3d_arrow', 'gt_lanes_arrow'
    ]
    INSTANCEDATA_2D_KEYS = [
        'gt_lanes_2d',
        'gt_lanes_type_2d',
    ]

    SEG_KEYS = [
        'gt_seg_map', 'pts_instance_mask', 'pts_semantic_mask',
        'gt_semantic_seg'
    ]
    def __init__(
        self,
        keys: tuple,
        meta_keys: tuple = ('img_path', 'ori_shape', 'img_shape', 'lidar2img',
                            'depth2img', 'cam2img', 'pad_shape',
                            'scale_factor', 'flip', 'pcd_horizontal_flip',
                            'pcd_vertical_flip', 'box_mode_3d', 'box_type_3d',
                            'img_norm_cfg', 'num_pts_feats', 'pcd_trans',
                            'sample_idx', 'pcd_scale_factor', 'pcd_rotation',
                            'pcd_rotation_angle', 'lidar_path',
                            'transformation_3d_flow', 'trans_mat',
                            'affine_aug', 'sweep_img_metas', 'ori_cam2img',
                            'cam2global', 'crop_offset', 'img_crop_offset',
                            'resize_img_shape', 'lidar2cam', 'ori_lidar2img',
                            'num_ref_frames', 'num_views', 'ego2global',
                            'axis_align_matrix')
    ) -> None:
        super().__init__(keys=keys, meta_keys=meta_keys)
    
    def pack_single_results(self, results: dict) -> dict:
        if 'points' in results:
            if isinstance(results['points'], BasePoints):
                results['points'] = results['points'].tensor

        if 'img' in results:
            if isinstance(results['img'], list):
                # process multiple imgs in single frame
                imgs = np.stack(results['img'], axis=0)
                if imgs.flags.c_contiguous:
                    imgs = to_tensor(imgs).permute(0, 3, 1, 2).contiguous()
                else:
                    imgs = to_tensor(
                        np.ascontiguousarray(imgs.transpose(0, 3, 1, 2)))
                results['img'] = imgs
            else:
                img = results['img']
                if len(img.shape) < 3:
                    img = np.expand_dims(img, -1)
                # To improve the computational speed by by 3-5 times, apply:
                # `torch.permute()` rather than `np.transpose()`.
                # Refer to https://github.com/open-mmlab/mmdetection/pull/9533
                # for more details
                if img.flags.c_contiguous:
                    img = to_tensor(img).permute(2, 0, 1).contiguous()
                else:
                    img = to_tensor(
                        np.ascontiguousarray(img.transpose(2, 0, 1)))
                results['img'] = img

        for key in [
                'gt_lanes_type', 'gt_lanes_shape', 'gt_lanes_color'
        ]:
            if key not in results:
                continue
            if isinstance(results[key], list):
                results[key] = [to_tensor(res) for res in results[key]]
            else:
                results[key] = to_tensor(results[key])
        # if 'gt_lanes_3d' in results:
        #     if not isinstance(results['gt_lanes_3d'], BaseInstance3DBoxes):
        #         results['gt_lanes_3d'] = to_tensor(results['gt_lanes_3d'])

        if 'gt_semantic_seg' in results:
            results['gt_semantic_seg'] = to_tensor(
                results['gt_semantic_seg'][None])
        if 'gt_seg_map' in results:
            results['gt_seg_map'] = results['gt_seg_map'][None, ...]

        data_sample = Det3DDataSample()
        gt_instances_lane = InstanceData()
        gt_instances = InstanceData()
        gt_pts_seg = PointData()

        data_metas = {}
        for key in self.meta_keys:
            if key in results:
                data_metas[key] = results[key]
            elif 'images' in results:
                if len(results['images'].keys()) == 1:
                    cam_type = list(results['images'].keys())[0]
                    # single-view image
                    if key in results['images'][cam_type]:
                        data_metas[key] = results['images'][cam_type][key]
                else:
                    # multi-view image
                    img_metas = []
                    cam_types = list(results['images'].keys())
                    for cam_type in cam_types:
                        if key in results['images'][cam_type]:
                            img_metas.append(results['images'][cam_type][key])
                    if len(img_metas) > 0:
                        data_metas[key] = img_metas
            elif 'lidar_points' in results:
                if key in results['lidar_points']:
                    data_metas[key] = results['lidar_points'][key]
        data_sample.set_metainfo(data_metas)

        inputs = {}
        for key in self.keys:
            if key in results:
                if key in self.INPUTS_KEYS:
                    inputs[key] = results[key]
                elif key in self.INSTANCEDATA_3D_KEYS:
                    gt_instances_lane[self._remove_prefix(key)] = results[key]
                elif key in self.INSTANCEDATA_2D_KEYS:
                    if key == 'gt_bboxes_labels':
                        gt_instances['labels'] = results[key]
                    else:
                        gt_instances[self._remove_prefix(key)] = results[key]
                elif key in self.SEG_KEYS:
                    gt_pts_seg[self._remove_prefix(key)] = results[key]
                else:
                    raise NotImplementedError(f'Please modified '
                                              f'`Pack3DDetInputs` '
                                              f'to put {key} to '
                                              f'corresponding field')

        data_sample.gt_instances_lane = gt_instances_lane
        data_sample.gt_instances = gt_instances
        data_sample.gt_pts_seg = gt_pts_seg
        if 'eval_ann_info' in results:
            data_sample.eval_ann_info = results['eval_ann_info']
        else:
            data_sample.eval_ann_info = None

        packed_results = dict()
        packed_results['data_samples'] = data_sample
        packed_results['inputs'] = inputs

        return packed_results
    
@TRANSFORMS.register_module()
class Pack3DBoxLaneInputs(Pack3DDetInputs):
    INPUTS_KEYS = ['points', 'img']
    INSTANCEDATA_3D_KEYS = [
        'gt_bboxes_3d', 'gt_labels_3d', 'attr_labels', 'depths', 'centers_2d',
    ]
    INSTANCEDATA_3D_LANE_KEYS = [
        'gt_lanes_3d', 'gt_lanes_label', 'gt_lanes_attr',
        'gt_lanes_point_label', 'gt_lanes_point_attr',
        'gt_lanes_3d_polygon', 'gt_lanes_label_polygon','gt_lanes_attr_polygon',
        'gt_lanes_3d_splitpoint', 'gt_lanes_label_splitpoint','gt_lanes_attr_splitpoint',
        'gt_lanes_3d_roadedge', 'gt_lanes_label_roadedge','gt_lanes_attr_roadedge',
    ]
    INSTANCEDATA_2D_LANE_KEYS = [
        'gt_lanes_2d',
        'gt_lanes_type_2d',
    ]

    INSTANCEDATA_2D_KEYS = [
        'gt_bboxes',
        'gt_bboxes_labels',
    ]

    SEG_KEYS = [
        'gt_seg_map', 'pts_instance_mask', 'pts_semantic_mask',
        'gt_semantic_seg'
    ]

    DEPTH_KEYS = ['gt_depth']
    def __init__(
        self,
        keys: tuple,
        meta_keys: tuple = ('img_path', 'ori_shape', 'img_shape', 'lidar2img',
                            'depth2img', 'cam2img', 'pad_shape',
                            'scale_factor', 'flip', 'pcd_horizontal_flip',
                            'pcd_vertical_flip', 'box_mode_3d', 'box_type_3d',
                            'img_norm_cfg', 'num_pts_feats', 'pcd_trans',
                            'sample_idx', 'pcd_scale_factor', 'pcd_rotation',
                            'pcd_rotation_angle', 'lidar_path',
                            'transformation_3d_flow', 'trans_mat',
                            'affine_aug', 'sweep_img_metas', 'ori_cam2img',
                            'cam2global', 'crop_offset', 'img_crop_offset',
                            'resize_img_shape', 'lidar2cam', 'ori_lidar2img',
                            'num_ref_frames', 'num_views', 'ego2global',
                            'axis_align_matrix')
    ) -> None:
        super().__init__(keys=keys, meta_keys=meta_keys)
    
    def pack_single_results(self, results: dict) -> dict:
        if 'points' in results:
            if isinstance(results['points'], BasePoints):
                results['points'] = results['points'].tensor

        if 'img' in results:
            if isinstance(results['img'], list):
                # process multiple imgs in single frame
                imgs = np.stack(results['img'], axis=0)
                if imgs.flags.c_contiguous:
                    imgs = to_tensor(imgs).permute(0, 3, 1, 2).contiguous()
                else:
                    imgs = to_tensor(
                        np.ascontiguousarray(imgs.transpose(0, 3, 1, 2)))
                results['img'] = imgs
            else:
                img = results['img']
                if len(img.shape) < 3:
                    img = np.expand_dims(img, -1)
                # To improve the computational speed by by 3-5 times, apply:
                # `torch.permute()` rather than `np.transpose()`.
                # Refer to https://github.com/open-mmlab/mmdetection/pull/9533
                # for more details
                if img.flags.c_contiguous:
                    img = to_tensor(img).permute(2, 0, 1).contiguous()
                else:
                    img = to_tensor(
                        np.ascontiguousarray(img.transpose(2, 0, 1)))
                results['img'] = img

        for key in [
                # 'gt_lanes_type', 'gt_lanes_shape', 'gt_lanes_color','gt_lanes_arrow','gt_lanes_splitpoint','gt_lanes_split',
                'gt_lanes_3d', 'gt_lanes_label', 'gt_lanes_attr',
                'gt_lanes_point_label', 'gt_lanes_point_attr',
                'gt_lanes_3d_polygon', 'gt_lanes_label_polygon','gt_lanes_attr_polygon',
                'gt_lanes_3d_splitpoint', 'gt_lanes_label_splitpoint','gt_lanes_attr_splitpoint',
                'gt_lanes_3d_roadedge', 'gt_lanes_label_roadedge','gt_lanes_attr_roadedge',
                'proposals', 'gt_bboxes', 'gt_bboxes_ignore', 'gt_labels',
                'gt_bboxes_labels', 'attr_labels', 'pts_instance_mask',
                'pts_semantic_mask', 'centers_2d', 'depths', 'gt_labels_3d'
        ]:
            if key not in results:
                continue
            if isinstance(results[key], list):
                results[key] = [to_tensor(res) for res in results[key]]
            else:
                if results[key] is None:
                    continue
                results[key] = to_tensor(results[key])
        # if 'gt_lanes_3d' in results:
        #     if not isinstance(results['gt_lanes_3d'], BaseInstance3DBoxes):
        #         results['gt_lanes_3d'] = to_tensor(results['gt_lanes_3d'])

        if 'gt_semantic_seg' in results:
            results['gt_semantic_seg'] = to_tensor(
                results['gt_semantic_seg'][None])
        if 'gt_seg_map' in results:
            results['gt_seg_map'] = results['gt_seg_map'][None, ...]

        if 'gt_depth' in results:
            results['gt_depth'] = to_tensor(results['gt_depth'][None, ...])

        data_sample = Det3DDataSample()
        gt_instances_lane = InstanceData()
        gt_instances_lane_polygon = InstanceData()
        gt_instances_lane_splitpoint = InstanceData()
        gt_instances_lane_roadedge = InstanceData()
        gt_instances_3d = InstanceData()
        gt_instances_2d = InstanceData()
        gt_instances_2d_lane = InstanceData()
        
        gt_pts_seg = PointData()
        gt_depth = PointData()

        data_metas = {}
        for key in self.meta_keys:
            if key in results:
                data_metas[key] = results[key]
            elif 'images' in results:
                if len(results['images'].keys()) == 1:
                    cam_type = list(results['images'].keys())[0]
                    # single-view image
                    if key in results['images'][cam_type]:
                        data_metas[key] = results['images'][cam_type][key]
                else:
                    # multi-view image
                    img_metas = []
                    cam_types = list(results['images'].keys())
                    for cam_type in cam_types:
                        if key in results['images'][cam_type]:
                            img_metas.append(results['images'][cam_type][key])
                    if len(img_metas) > 0:
                        data_metas[key] = img_metas
            elif 'lidar_points' in results:
                if key in results['lidar_points']:
                    data_metas[key] = results['lidar_points'][key]
        data_sample.set_metainfo(data_metas)

        inputs = {}
        for key in self.keys:
            if key in results:
                if results[key] == None:
                    continue
                if key in self.INPUTS_KEYS:
                    inputs[key] = results[key]
                elif key in self.INSTANCEDATA_3D_LANE_KEYS:
                    if 'polygon' in key:
                        gt_instances_lane_polygon[self._remove_prefix(key)] = results[key]
                    elif 'splitpoint' in key:
                        gt_instances_lane_splitpoint[self._remove_prefix(key)] = results[key]
                    elif 'roadedge' in key:
                        gt_instances_lane_roadedge[self._remove_prefix(key)] = results[key]
                    else:
                        gt_instances_lane[self._remove_prefix(key)] = results[key]
                elif key in self.INSTANCEDATA_3D_KEYS:
                    gt_instances_3d[self._remove_prefix(key)] = results[key]
                elif key in self.INSTANCEDATA_2D_KEYS:
                    if key == 'gt_bboxes_labels':
                        gt_instances_2d['labels'] = results[key]
                    else:
                        gt_instances_2d[self._remove_prefix(key)] = results[key]
                elif key in self.INSTANCEDATA_2D_KEYS:
                    if key == 'gt_lane_labels':
                        gt_instances_2d_lane['labels'] = results[key]
                    else:
                        gt_instances_2d_lane[self._remove_prefix(key)] = results[key]
                elif key in self.SEG_KEYS:
                    gt_pts_seg[self._remove_prefix(key)] = results[key]
                elif key in self.DEPTH_KEYS:
                    gt_depth[self._remove_prefix(key)] = results[key]
                else:
                    raise NotImplementedError(f'Please modified '
                                              f'`Pack3DDetInputs` '
                                              f'to put {key} to '
                                              f'corresponding field')

        data_sample.gt_instances_lane = gt_instances_lane
        data_sample.gt_instances_lane_polygon = gt_instances_lane_polygon
        data_sample.gt_instances_lane_splitpoint = gt_instances_lane_splitpoint
        data_sample.gt_instances_lane_roadedge = gt_instances_lane_roadedge
        data_sample.gt_instances_2d_lane = gt_instances_2d_lane
        data_sample.gt_instances_3d = gt_instances_3d
        data_sample.gt_instances_2d = gt_instances_2d
        data_sample.gt_pts_seg = gt_pts_seg
        data_sample.gt_depth = gt_depth
        if 'eval_ann_info' in results:
            data_sample.eval_ann_info = results['eval_ann_info']
        else:
            data_sample.eval_ann_info = None

        packed_results = dict()
        packed_results['data_samples'] = data_sample
        packed_results['inputs'] = inputs

        return packed_results