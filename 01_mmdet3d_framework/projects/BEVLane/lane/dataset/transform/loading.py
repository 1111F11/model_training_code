from mmdet3d.registry import TRANSFORMS
from mmdet3d.datasets.transforms.loading import LoadAnnotations3D, LoadPointsFromFile
from mmdet3d.datasets.transforms.transforms_3d import PointShuffle
from typing import List, Optional, Union
from mmengine.fileio import get
import numpy as np
import open3d as o3d
import mmengine

import copy
from typing import Optional

import mmcv
import numpy as np
from mmengine.fileio import get

from mmdet3d.datasets.transforms import LoadMultiViewImageFromFiles
from mmdet3d.registry import TRANSFORMS
from mmdet3d.structures.points import BasePoints, get_points_type
import os
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from tools.demo.tos_utils import TosDataHandler
tos_data_handler = TosDataHandler()

@TRANSFORMS.register_module()
class LoadAnnotationsLane3D(LoadAnnotations3D):
    def __init__(self,
                 with_bbox_3d: bool = False,
                 with_label_3d: bool = False,
                 with_attr_label: bool = False,
                 with_mask_3d: bool = False,
                 with_seg_3d: bool = False,
                 with_bbox: bool = False,
                 with_label: bool = False,
                 with_mask: bool = False,
                 with_seg: bool = False,
                 with_bbox_depth: bool = False,
                 with_panoptic_3d: bool = False,
                 with_lane_3d: bool = True,
                 with_lane: bool = False,
                 with_lane_3d_label: bool = True,
                 with_lane_label: bool = False,
                 poly2mask: bool = False,
                 seg_3d_dtype: str = 'np.int64',
                 seg_offset: int = None,
                 dataset_type: str = None,
                 backend_args: Optional[dict] = None) -> None:
        super().__init__(
            with_bbox_3d=with_bbox_3d,
            with_label_3d=with_label_3d,
            with_attr_label=with_attr_label,
            with_mask_3d=with_mask_3d,
            with_seg_3d=with_seg_3d,
            with_bbox=with_bbox,
            with_label=with_label,
            with_mask=with_mask,
            with_seg=with_seg,
            with_bbox_depth=with_bbox_depth,
            with_panoptic_3d=with_panoptic_3d,
            poly2mask=poly2mask,
            seg_3d_dtype=seg_3d_dtype,
            seg_offset=seg_offset,
            dataset_type=dataset_type,
            backend_args=backend_args)
        self.with_lane_3d = with_lane_3d
        self.with_lane = with_lane
        self.with_lane_3d_label = with_lane_3d_label
        self.with_lane_label = with_lane_label

    def _load_lanes_3d(self, results: dict) -> dict:
        
        if 'gt_lanes_pts' in results['ann_info']:
            results['gt_lanes_3d'] = results['ann_info']['gt_lanes_pts']
            if 'gt_lanes_pts_polygon' in results['ann_info']:
                results['gt_lanes_3d_polygon'] = results['ann_info']['gt_lanes_pts_polygon']
            if 'gt_lanes_pts_splitpoint' in results['ann_info']:
                results['gt_lanes_3d_splitpoint'] = results['ann_info']['gt_lanes_pts_splitpoint']
            if 'gt_lanes_pts_roadedge' in results['ann_info']:
                results['gt_lanes_3d_roadedge'] = results['ann_info']['gt_lanes_pts_roadedge']

        else:
            results['gt_lanes_3d'] = None
            results['gt_lanes_3d_polygon'] = None
            results['gt_lanes_3d_splitpoint'] = None
        return results
    
    def _load_lanes_2d(self, results: dict) -> dict:      
        results['gt_lanes_2d'] = results['ann_info']['gt_lanes_2d']
        return results
    
    def _load_lanes_labels_3d(self, results: dict) -> dict:
        """Private function to load label annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded label annotations.
        """
        if 'gt_lanes_label' in results['ann_info']:
            results['gt_lanes_label'] = results['ann_info']['gt_lanes_label']
            results['gt_lanes_attr'] = results['ann_info']['gt_lanes_attr']
            if 'gt_lanes_point_label' in results['ann_info']:
                results['gt_lanes_point_label'] = results['ann_info']['gt_lanes_point_label']
                results['gt_lanes_point_attr'] = results['ann_info']['gt_lanes_point_attr']
            if 'gt_lanes_label_polygon' in results['ann_info']:
                results['gt_lanes_label_polygon'] = results['ann_info']['gt_lanes_label_polygon']
                results['gt_lanes_attr_polygon'] = results['ann_info']['gt_lanes_attr_polygon']
            if 'gt_lanes_label_splitpoint' in results['ann_info']:
                results['gt_lanes_label_splitpoint'] = results['ann_info']['gt_lanes_label_splitpoint']
                results['gt_lanes_attr_splitpoint'] = results['ann_info']['gt_lanes_attr_splitpoint']
            if 'gt_lanes_label_roadedge' in results['ann_info']:
                results['gt_lanes_label_roadedge'] = results['ann_info']['gt_lanes_label_roadedge']
                results['gt_lanes_attr_roadedge'] = results['ann_info']['gt_lanes_attr_roadedge']
        else:
            results['gt_lanes_label'] = None
            results['gt_lanes_attr'] = None
            results['gt_lanes_label_polygon'] = None
            results['gt_lanes_attr_polygon'] = None
            results['gt_lanes_label_splitpoint'] = None
            results['gt_lanes_attr_splitpoint'] = None
        return results
    
    def _load_bboxes_3d(self, results: dict) -> dict:
        """Private function to move the 3D bounding box annotation from
        `ann_info` field to the root of `results`.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 3D bounding box annotations.
        """
        if 'gt_bboxes_3d' not in results['ann_info'] or len(results['ann_info']) == 0:
            results['gt_bboxes_3d'] = None
        else:
            results['gt_bboxes_3d'] = results['ann_info']['gt_bboxes_3d']
        return results
    
    def _load_labels_3d(self, results: dict) -> dict:
        """Private function to load label annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded label annotations.
        """
        if 'gt_labels_3d' not in results['ann_info'] or len(results['ann_info']['gt_labels_3d']) == 0:
            results['gt_labels_3d'] = None
        else:
            results['gt_labels_3d'] = results['ann_info']['gt_labels_3d']
        return results
    
    def _load_semantic_seg_3d(self, results: dict) -> dict:
        """Private function to load 3D semantic segmentation annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing the semantic segmentation annotations.
        """
        if 'pts_semantic_mask_path' in results:
            pts_semantic_mask_path = results['pts_semantic_mask_path']
            pts_semantic_mask = np.load(pts_semantic_mask_path)
            results['pts_semantic_mask'] = pts_semantic_mask
        else:
            results['pts_semantic_mask'] = None
            pts_semantic_mask= np.zeros((0,0))
        # 'eval_ann_info' will be passed to evaluator
        if 'eval_ann_info' in results:
            results['eval_ann_info']['pts_semantic_mask'] = pts_semantic_mask
        return results

    def transform(self, results: dict) -> dict:
        """Function to load multiple types annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 3D bounding box, label, mask and
            semantic segmentation annotations.
        """
        results = super().transform(results)
        if self.with_lane:
            results = self._load_lanes_2d(results)
        if self.with_lane_3d:
            results = self._load_lanes_3d(results)
        if self.with_lane_3d_label:
            results = self._load_lanes_labels_3d(results)
        return results

@TRANSFORMS.register_module()
class PointShuffleV2(PointShuffle):
    """Shuffle input points."""

    def transform(self, input_dict: dict) -> dict:
        """Call function to shuffle points.

        Args:
            input_dict (dict): Result dict from loading pipeline.

        Returns:
            dict: Results after filtering, 'points', 'pts_instance_mask'
            and 'pts_semantic_mask' keys are updated in the result dict.
        """
        idx = input_dict['points'].shuffle()
        idx = idx.numpy()

        pts_instance_mask = input_dict.get('pts_instance_mask', None)
        pts_semantic_mask = input_dict.get('pts_semantic_mask', None)

        if pts_instance_mask is not None:
            input_dict['pts_instance_mask'] = pts_instance_mask[idx]

        return input_dict

@TRANSFORMS.register_module()
class LoadPointsFromFileV2(LoadPointsFromFile):
    """Load Points From File.

    Required Keys:

    - lidar_points (dict)

        - lidar_path (str)

    Added Keys:

    - points (np.float32)

    Args:
        coord_type (str): The type of coordinates of points cloud.
            Available options includes:

            - 'LIDAR': Points in LiDAR coordinates.
            - 'DEPTH': Points in depth coordinates, usually for indoor dataset.
            - 'CAMERA': Points in camera coordinates.
        load_dim (int): The dimension of the loaded points. Defaults to 6.
        use_dim (list[int] | int): Which dimensions of the points to use.
            Defaults to [0, 1, 2]. For KITTI dataset, set use_dim=4
            or use_dim=[0, 1, 2, 3] to use the intensity dimension.
        shift_height (bool): Whether to use shifted height. Defaults to False.
        use_color (bool): Whether to use color features. Defaults to False.
        norm_intensity (bool): Whether to normlize the intensity. Defaults to
            False.
        norm_elongation (bool): Whether to normlize the elongation. This is
            usually used in Waymo dataset.Defaults to False.
        backend_args (dict, optional): Arguments to instantiate the
            corresponding backend. Defaults to None.
    """

    def __init__(self,
                 coord_type: str,
                 load_dim: int = 6,
                 use_dim: Union[int, List[int]] = [0, 1, 2],
                 shift_height: bool = False,
                 use_color: bool = False,
                 norm_intensity: bool = False,
                 norm_elongation: bool = False,
                 backend_args: Optional[dict] = None) -> None:
         super().__init__(coord_type, load_dim, use_dim, shift_height, use_color, norm_intensity, norm_elongation, backend_args)

    def transform(self, results: dict) -> dict:
        """Method to load points data from file.

        Args:
            results (dict): Result dict containing point clouds data.

        Returns:
            dict: The result dict containing the point clouds data.
            Added key and value are described below.

                - points (:obj:`BasePoints`): Point clouds data.
        """
        pts_file_path = results['lidar_points']['lidar_path']
        # if not os.path.exists(pts_file_path):
        if 'bin' not in str(pts_file_path):
            points_class = get_points_type(self.coord_type)
            num_points = 5
            points = np.zeros((num_points,4))
            points = points_class(
            points, points_dim=points.shape[-1], attribute_dims=None)
            results['points'] = points
            return results
        
        if ':' in str(pts_file_path): # this is tos url
            points = tos_data_handler.read_pcd_bin(str(pts_file_path))
        else:
            points = self._load_points(pts_file_path)
        points = points.reshape(-1, self.load_dim)
        points = points[:, self.use_dim]
        if self.norm_intensity:
            assert len(self.use_dim) >= 4, \
                f'When using intensity norm, expect used dimensions >= 4, got {len(self.use_dim)}'  # noqa: E501
            points[:, 3] = np.tanh(points[:, 3])
        if self.norm_elongation:
            assert len(self.use_dim) >= 5, \
                f'When using elongation norm, expect used dimensions >= 5, got {len(self.use_dim)}'  # noqa: E501
            points[:, 4] = np.tanh(points[:, 4])
        attribute_dims = None

        if self.shift_height:
            floor_height = np.percentile(points[:, 2], 0.99)
            height = points[:, 2] - floor_height
            points = np.concatenate(
                [points[:, :3],
                 np.expand_dims(height, 1), points[:, 3:]], 1)
            attribute_dims = dict(height=3)

        if self.use_color:
            assert len(self.use_dim) >= 6
            if attribute_dims is None:
                attribute_dims = dict()
            attribute_dims.update(
                dict(color=[
                    points.shape[1] - 3,
                    points.shape[1] - 2,
                    points.shape[1] - 1,
                ]))

        points_class = get_points_type(self.coord_type)
        points = points_class(
            points, points_dim=points.shape[-1], attribute_dims=attribute_dims)
        results['points'] = points
        return results


@TRANSFORMS.register_module()
class BEVLoadMultiViewImageFromFilesV2(LoadMultiViewImageFromFiles):
    """Load multi channel images from a list of separate channel files.

    ``BEVLoadMultiViewImageFromFiles`` adds the following keys for the
    convenience of view transforms in the forward:
        - 'cam2lidar'
        - 'lidar2img'

    Args:
        to_float32 (bool): Whether to convert the img to float32.
            Defaults to False.
        color_type (str): Color type of the file. Defaults to 'unchanged'.
        backend_args (dict, optional): Arguments to instantiate the
            corresponding backend. Defaults to None.
        num_views (int): Number of view in a frame. Defaults to 5.
        num_ref_frames (int): Number of frame in loading. Defaults to -1.
        test_mode (bool): Whether is test mode in loading. Defaults to False.
        set_default_scale (bool): Whether to set default scale.
            Defaults to True.
    """

    def transform(self, results: dict) -> Optional[dict]:
        """Call function to load multi-view image from files.

        Args:
            results (dict): Result dict containing multi-view image filenames.

        Returns:
            dict: The result dict containing the multi-view image data.
            Added keys and values are described below.

                - filename (str): Multi-view image filenames.
                - img (np.ndarray): Multi-view image arrays.
                - img_shape (tuple[int]): Shape of multi-view image arrays.
                - ori_shape (tuple[int]): Shape of original image arrays.
                - pad_shape (tuple[int]): Shape of padded image arrays.
                - scale_factor (float): Scale factor.
                - img_norm_cfg (dict): Normalization configuration of images.
        """
        # TODO: consider split the multi-sweep part out of this pipeline
        # Derive the mask and transform for loading of multi-sweep data
        if self.num_ref_frames > 0:
            # init choice with the current frame
            init_choice = np.array([0], dtype=np.int64)
            num_frames = len(results['img_filename']) // self.num_views - 1
            if num_frames == 0:  # no previous frame, then copy cur frames
                choices = np.random.choice(
                    1, self.num_ref_frames, replace=True)
            elif num_frames >= self.num_ref_frames:
                # NOTE: suppose the info is saved following the order
                # from latest to earlier frames
                if self.test_mode:
                    choices = np.arange(num_frames - self.num_ref_frames,
                                        num_frames) + 1
                # NOTE: +1 is for selecting previous frames
                else:
                    choices = np.random.choice(
                        num_frames, self.num_ref_frames, replace=False) + 1
            elif num_frames > 0 and num_frames < self.num_ref_frames:
                if self.test_mode:
                    base_choices = np.arange(num_frames) + 1
                    random_choices = np.random.choice(
                        num_frames,
                        self.num_ref_frames - num_frames,
                        replace=True) + 1
                    choices = np.concatenate([base_choices, random_choices])
                else:
                    choices = np.random.choice(
                        num_frames, self.num_ref_frames, replace=True) + 1
            else:
                raise NotImplementedError
            choices = np.concatenate([init_choice, choices])
            select_filename = []
            for choice in choices:
                select_filename += results['img_filename'][choice *
                                                           self.num_views:
                                                           (choice + 1) *
                                                           self.num_views]
            results['img_filename'] = select_filename
            for key in ['cam2img', 'lidar2cam']:
                if key in results:
                    select_results = []
                    for choice in choices:
                        select_results += results[key][choice *
                                                       self.num_views:(choice +
                                                                       1) *
                                                       self.num_views]
                    results[key] = select_results
            for key in ['ego2global']:
                if key in results:
                    select_results = []
                    for choice in choices:
                        select_results += [results[key][choice]]
                    results[key] = select_results
            # Transform lidar2cam to
            # [cur_lidar]2[prev_img] and [cur_lidar]2[prev_cam]
            for key in ['lidar2cam']:
                if key in results:
                    # only change matrices of previous frames
                    for choice_idx in range(1, len(choices)):
                        pad_prev_ego2global = np.eye(4)
                        prev_ego2global = results['ego2global'][choice_idx]
                        pad_prev_ego2global[:prev_ego2global.
                                            shape[0], :prev_ego2global.
                                            shape[1]] = prev_ego2global
                        pad_cur_ego2global = np.eye(4)
                        cur_ego2global = results['ego2global'][0]
                        pad_cur_ego2global[:cur_ego2global.
                                           shape[0], :cur_ego2global.
                                           shape[1]] = cur_ego2global
                        cur2prev = np.linalg.inv(pad_prev_ego2global).dot(
                            pad_cur_ego2global)
                        for result_idx in range(choice_idx * self.num_views,
                                                (choice_idx + 1) *
                                                self.num_views):
                            results[key][result_idx] = \
                                results[key][result_idx].dot(cur2prev)
        # Support multi-view images with different shapes
        # TODO: record the origin shape and padded shape
        filename, cam2img, lidar2cam, cam2lidar, lidar2img = [], [], [], [], []
        for _, cam_item in results['images'].items():
            filename.append(cam_item['img_path'])
            lidar2cam.append(cam_item['lidar2cam'])

            lidar2cam_array = np.array(cam_item['lidar2cam']).astype(
                np.float32)
            lidar2cam_rot = lidar2cam_array[:3, :3]
            lidar2cam_trans = lidar2cam_array[:3, 3:4]
            camera2lidar = np.eye(4)
            camera2lidar[:3, :3] = lidar2cam_rot.T
            camera2lidar[:3, 3:4] = -1 * np.matmul(
                lidar2cam_rot.T, lidar2cam_trans.reshape(3, 1))
            cam2lidar.append(camera2lidar)

            cam2img_array = np.eye(4).astype(np.float32)
            cam2img_array[:3, :3] = np.array(cam_item['cam2img']).astype(
                np.float32)
            cam2img.append(cam2img_array)
            lidar2img.append(cam2img_array @ lidar2cam_array)

        results['img_path'] = filename
        results['cam2img'] = np.stack(cam2img, axis=0)
        results['lidar2cam'] = np.stack(lidar2cam, axis=0)
        results['cam2lidar'] = np.stack(cam2lidar, axis=0)
        results['lidar2img'] = np.stack(lidar2img, axis=0)

        results['ori_cam2img'] = copy.deepcopy(results['cam2img'])
        
        # img is of shape (h, w, c, num_views)
        # h and w can be different for different views
        if filename[0] == 'null':
            imgs = [np.zeros((1080, 1920, 3), dtype=np.uint8) for name in filename]
        else:
            if ':' in str(filename[0]): # this is tos url
                imgs = [
                    tos_data_handler.read_img(str(name)) for name in filename
                ]
            else:
                img_bytes = [
                    get(name, backend_args=self.backend_args) for name in filename
                ]
                imgs = [
                    mmcv.imfrombytes(
                        img_byte,
                        flag=self.color_type,
                        backend='pillow',
                        channel_order='rgb') for img_byte in img_bytes
                ]
        # handle the image with different shape
        img_shapes = np.stack([img.shape for img in imgs], axis=0)
        img_shape_max = np.max(img_shapes, axis=0)
        img_shape_min = np.min(img_shapes, axis=0)
        assert img_shape_min[-1] == img_shape_max[-1]
        if not np.all(img_shape_max == img_shape_min):
            pad_shape = img_shape_max[:2]
        else:
            pad_shape = None
        if pad_shape is not None:
            imgs = [
                mmcv.impad(img, shape=pad_shape, pad_val=0) for img in imgs
            ]
        img = np.stack(imgs, axis=-1)
        if self.to_float32:
            img = img.astype(np.float32)

        results['filename'] = filename
        # unravel to list, see `DefaultFormatBundle` in formating.py
        # which will transpose each image separately and then stack into array
        results['img'] = [img[..., i] for i in range(img.shape[-1])]
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        # Set initial values for default meta_keys
        results['pad_shape'] = img.shape[:2]
        if self.set_default_scale:
            results['scale_factor'] = 1.0
        num_channels = 1 if len(img.shape) < 3 else img.shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False)
        results['num_views'] = self.num_views
        results['num_ref_frames'] = self.num_ref_frames
        return results

@TRANSFORMS.register_module()
class CustomPointToMultiViewDepth(object):

    def __init__(self, grid_config, downsample=1):
        self.downsample = downsample
        self.grid_config = grid_config

    def points2depthmap(self, points, height, width):
        height, width = height // self.downsample, width // self.downsample
        depth_map = np.zeros((height, width), dtype=np.float32)
        coor = np.round(points[:, :2] / self.downsample)
        depth = points[:, 2]
        kept1 = (coor[:, 0] >= 0) & (coor[:, 0] < width) & (
            coor[:, 1] >= 0) & (coor[:, 1] < height) & (
                depth < self.grid_config['depth'][1]) & (
                    depth >= self.grid_config['depth'][0])
        coor, depth = coor[kept1], depth[kept1]
        ranks = coor[:, 0] + coor[:, 1] * width
        sort = (ranks + depth / 100.).argsort()
        coor, depth, ranks = coor[sort], depth[sort], ranks[sort]

        kept2 = np.ones(coor.shape[0], dtype=np.bool)
        kept2[1:] = (ranks[1:] != ranks[:-1])
        coor, depth = coor[kept2], depth[kept2]
        coor = coor.astype(np.long)
        depth_map[coor[:, 1], coor[:, 0]] = depth
        return depth_map

    def __call__(self, results):
        points_lidar = results['points']
        imgs = np.stack(results['img'])
        img_aug_matrix  = results['img_aug_matrix']
        post_rots = [(single_aug_matrix[:3, :3]) for single_aug_matrix in img_aug_matrix]
        post_trans = np.stack([(single_aug_matrix[:3, 3]) for single_aug_matrix in img_aug_matrix], axis=0)
        # import pdb;pdb.set_trace()
        intrins = results['cam2img']
        depth_map_list = []
        
        for cid in range(len(imgs)):
            # import pdb;pdb.set_trace()
            cam2img = intrins[cid]
            
            lidar2cam = results['lidar2cam'][cid].astype(np.float32)
            # lidar2img = cam2img.matmul(lidar2cam)
            lidar2img = cam2img @ lidar2cam

            # points_img = points_lidar.tensor[:, :3].matmul(
            #     lidar2img[:3, :3].T) + lidar2img[:3, 3].unsqueeze(0)

            points_img = points_lidar.tensor[:,:3].numpy() @ lidar2img[:3, :3].T + np.expand_dims(lidar2img[:3, 3], axis=0)

            points_img = np.concatenate(
                [points_img[:, :2] / (points_img[:, 2:3] + 1e-8), points_img[:, 2:3]],
                1)
            # points_img = points_img.matmul(
            #     post_rots[cid].T) + post_trans[cid:cid + 1, :]
            points_img = points_img @ post_rots[cid].T + post_trans[cid:cid + 1, :]
            depth_map = self.points2depthmap(points_img, imgs.shape[1],
                                             imgs.shape[2])
            depth_map_list.append(depth_map)
        depth_map = np.stack(depth_map_list)
        
        ##################################################################
        # import cv2
        # from PIL import Image
        # for image_id in range(imgs.shape[0]):
        #     image = imgs[image_id]
        #     gt_depth_image = depth_map[image_id]
            
        #     gt_depth_image = np.expand_dims(gt_depth_image,2).repeat(3,2)
            
        #     #apply colormap on deoth image(image must be converted to 8-bit per pixel first)
        #     im_color=cv2.applyColorMap(cv2.convertScaleAbs(gt_depth_image,alpha=15),cv2.COLORMAP_JET)
        #     #convert to mat png
        #     image[gt_depth_image>0] = im_color[gt_depth_image>0]
        #     im=Image.fromarray(np.uint8(image))
        #     #save image
        #     im.save('visualize_1/visualize_{}.png'.format(image_id))
        #################################################################

        results['gt_depth'] = depth_map
        return results