from unittest import result
import numpy as np
from numpy import fix, random
import mmcv
from mmdet3d.registry import TRANSFORMS
import torch
from pyquaternion import Quaternion
from PIL import Image
from nuscenes.utils.data_classes import Box as NuScenesBox
from mmdet3d.structures.bbox_3d import LiDARInstance3DBoxes
from projects.BEVFusion.bevfusion.transforms_3d import BEVFusionGlobalRotScaleTrans
from mmcv.transforms import BaseTransform

# from .utils import save_img, save_img_mono3d, save_img_bevlane
import cv2
from .geometry import homography_crop_resize, homography_lidar2img,resize_new_intrinsic
import torchvision
# import open3d as o3d
# from mmdet3d.datasets.TRANSFORMS.loading import LoadPointsFromFile
from math import factorial
from .utils import save_img_bevlane
from mmdet3d.datasets import GlobalRotScaleTrans

@TRANSFORMS.register_module()
class BEVFusionGlobalRotScaleTransWithLane(GlobalRotScaleTrans):
    """Compared with `GlobalRotScaleTrans`, the augmentation order in this
    class is rotation, translation and scaling (RTS)."""

    def _rot_lane_points(self, input_dict):
        if "gt_lanes_3d" in input_dict and input_dict["gt_lanes_3d"] is not None:
            input_dict["gt_lanes_3d"] = [box @ input_dict['pcd_rotation'].numpy() for box in input_dict["gt_lanes_3d"]]
        if "gt_lanes_3d_polygon" in input_dict and input_dict["gt_lanes_3d_polygon"] is not None:
            input_dict["gt_lanes_3d_polygon"] = [box @ input_dict['pcd_rotation'].numpy() for box in input_dict["gt_lanes_3d_polygon"]]
        if "gt_lanes_3d_splitpoint" in input_dict and input_dict["gt_lanes_3d_splitpoint"] is not None:
            input_dict["gt_lanes_3d_splitpoint"] = [box @ input_dict['pcd_rotation'].numpy() for box in input_dict["gt_lanes_3d_splitpoint"]]
        if "gt_lanes_3d_roadedge" in input_dict and input_dict["gt_lanes_3d_roadedge"] is not None:
            input_dict["gt_lanes_3d_roadedge"] = [box @ input_dict['pcd_rotation'].numpy() for box in input_dict["gt_lanes_3d_roadedge"]]

    def _scale_lane_points(self, input_dict):
        scale = input_dict['pcd_scale_factor']
        if "gt_lanes_3d" in input_dict and input_dict["gt_lanes_3d"] is not None:
            input_dict["gt_lanes_3d"] = [box * scale for box in input_dict["gt_lanes_3d"]]
        if "gt_lanes_3d_polygon" in input_dict and input_dict["gt_lanes_3d_polygon"] is not None:
            input_dict["gt_lanes_3d_polygon"] = [box * scale for box in input_dict["gt_lanes_3d_polygon"]]
        if "gt_lanes_3d_splitpoint" in input_dict and input_dict["gt_lanes_3d_splitpoint"] is not None:
            input_dict["gt_lanes_3d_splitpoint"] = [box * scale for box in input_dict["gt_lanes_3d_splitpoint"]]
        if "gt_lanes_3d_roadedge" in input_dict and input_dict["gt_lanes_3d_roadedge"] is not None:
            input_dict["gt_lanes_3d_roadedge"] = [box * scale for box in input_dict["gt_lanes_3d_roadedge"]]

    def transform(self, input_dict: dict) -> dict:
        """Private function to rotate, scale and translate bounding boxes and
        points.

        Args:
            input_dict (dict): Result dict from loading pipeline.

        Returns:
            dict: Results after scaling, 'points', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans' and `gt_bboxes_3d` are updated
            in the result dict.
        """   
        if 'transformation_3d_flow' not in input_dict:
            input_dict['transformation_3d_flow'] = []

        self._rot_bbox_points(input_dict)
        self._rot_lane_points(input_dict)

        if 'pcd_scale_factor' not in input_dict:
            self._random_scale(input_dict)
        # TBD: support translate aug
        self._trans_bbox_points(input_dict)

        self._scale_bbox_points(input_dict)
        self._scale_lane_points(input_dict)

        input_dict['transformation_3d_flow'].extend(['R', 'T', 'S'])

        lidar_augs = np.eye(4)
        lidar_augs[:3, :3] = input_dict['pcd_rotation'].T * input_dict[
            'pcd_scale_factor']
        lidar_augs[:3, 3] = input_dict['pcd_trans'] * \
            input_dict['pcd_scale_factor']

        if 'lidar_aug_matrix' not in input_dict:
            input_dict['lidar_aug_matrix'] = np.eye(4)
        input_dict[
            'lidar_aug_matrix'] = lidar_augs @ input_dict['lidar_aug_matrix']

        return input_dict

@TRANSFORMS.register_module()
class RandomScaleImageMultiViewImage(object):
    """Random scale the image
    Args:
        scales
    """

    def __init__(self, scales=[]):
        self.scales = scales
        assert len(self.scales)==1

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        rand_ind = np.random.permutation(range(len(self.scales)))[0]
        rand_scale = self.scales[rand_ind]

        y_size = [int(img.shape[0] * rand_scale) for img in results['img']]
        x_size = [int(img.shape[1] * rand_scale) for img in results['img']]
        scale_factor = np.eye(4)
        scale_factor[0, 0] *= rand_scale
        scale_factor[1, 1] *= rand_scale
        results['img'] = [mmcv.imresize(img, (x_size[idx], y_size[idx]), return_scale=False) for idx, img in
                          enumerate(results['img'])]
        lidar2img = [scale_factor @ l2i for l2i in results['lidar2img']]
        img_aug_matrix = [scale_factor for _ in results['lidar2img']]
        results['lidar2img'] = lidar2img
        results['img_aug_matrix'] = img_aug_matrix
        results['img_shape'] = [img.shape for img in results['img']]
        results['ori_shape'] = [img.shape for img in results['img']]

        return results

@TRANSFORMS.register_module()
class PadMultiViewImage(object):
    """Pad the multi-view image.
    There are two padding modes: (1) pad to a fixed size and (2) pad to the
    minimum size that is divisible by some number.
    Added keys are "pad_shape", "pad_fixed_size", "pad_size_divisor",
    Args:
        size (tuple, optional): Fixed padding size.
        size_divisor (int, optional): The divisor of padded size.
        pad_val (float, optional): Padding value, 0 by default.
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        # only one of size and size_divisor should be valid
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None
        
    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        if self.size is not None:
            padded_img = [mmcv.impad(
                img, shape=self.size, pad_val=self.pad_val) for img in results['img']]
        elif self.size_divisor is not None:
            padded_img = [mmcv.impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in results['img']]
        # results['ori_shape'] = [img.shape for img in results['img']]
        results['img'] = padded_img
        # int64 to int32
        # results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).int()]) for img in padded_img]        
        # results['pad_shape'] = [img.shape for img in padded_img]
        # results['pad_fixed_size'] = self.size
        # results['pad_size_divisor'] = self.size_divisor

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._pad_img(results)
        # if 'is_debug' in results and results['is_debug']:
        # save_img_bevlane(results, 'PadMultiViewImage')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str

@TRANSFORMS.register_module()
class PadMultiViewDepth(object):
    """Pad the multi-view image.
    There are two padding modes: (1) pad to a fixed size and (2) pad to the
    minimum size that is divisible by some number.
    Added keys are "pad_shape", "pad_fixed_size", "pad_size_divisor",
    Args:
        size (tuple, optional): Fixed padding size.
        size_divisor (int, optional): The divisor of padded size.
        pad_val (float, optional): Padding value, 0 by default.
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        # only one of size and size_divisor should be valid
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        if self.size is not None:
            padded_img = [mmcv.impad(
                img, shape=self.size, pad_val=self.pad_val) for img in results['gt_depth']]
        elif self.size_divisor is not None:
            padded_img = [mmcv.impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in results['gt_depth']]
        results['gt_depth'] = padded_img

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str

@TRANSFORMS.register_module()
class NormalizeMultiviewImage(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, bgr_to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = bgr_to_rgb

    def __call__(self, results):
        """Call function to normalize images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Normalized results, 'img_norm_cfg' key is added into
                result dict.
        """
        results['img'] = [mmcv.imnormalize(
            img, self.mean, self.std, self.to_rgb) for img in results['img']]
        results['img_norm_cfg'] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        if 'is_debug' in results and results['is_debug']:
            save_img(results, 'NormalizeMultiviewImage')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str

@TRANSFORMS.register_module()
class NormalizeMultiviewImage01(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        # self.to_rgb = to_rgb
        self.normalize_img = torchvision.transforms.Compose((
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=mean,
                                             std=std)))
        

    def __call__(self, results):
        """Call function to normalize images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Normalized results, 'img_norm_cfg' key is added into
                result dict.
        # """
        imgs = [self.normalize_img(img) for img in results['img_inputs'][0]]
        img_inputs = list(results['img_inputs'])
        img_inputs[0] = torch.stack(imgs)
        results['img_inputs'] = tuple(img_inputs)
        # results['img_norm_cfg'] = dict(
        #     mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        if 'is_debug' in results and results['is_debug']:
            save_img(results, 'NormalizeMultiviewImage01')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str
@TRANSFORMS.register_module()
class NormalizeMultiviewImageLSS(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        # self.to_rgb = to_rgb
        self.normalize_img = torchvision.transforms.Compose((
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=mean,
                                             std=std)))
        

    def __call__(self, results):
        """Call function to normalize images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Normalized results, 'img_norm_cfg' key is added into
                result dict.
        # """
        imgs = [self.normalize_img(img) for img in results['img']]
        results['img'] = torch.stack(imgs)
        # results['img_inputs'] = tuple(img_inputs)
        # results['img_norm_cfg'] = dict(
        #     mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        if 'is_debug' in results and results['is_debug']:
            save_img(results, 'NormalizeMultiviewImage01')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str

@TRANSFORMS.register_module()
class PhotoMetricDistortionMultiViewImage(object):
    """Apply photometric distortion to image sequentially, every transformation
    is applied with a probability of 0.5. The position of random contrast is in
    second or second to last.
    1. random brightness
    2. random contrast (mode 0)
    3. convert color from BGR to HSV
    4. random saturation
    5. random hue
    6. convert color from HSV to BGR
    7. random contrast (mode 1)
    8. randomly swap channels
    Args:
        brightness_delta (int): delta of brightness.
        contrast_range (tuple): range of contrast.
        saturation_range (tuple): range of saturation.
        hue_delta (int): delta of hue.
    """

    def __init__(self,
                 brightness_delta=32,
                 contrast_range=(0.5, 1.5),
                 saturation_range=(0.5, 1.5),
                 hue_delta=18):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    def __call__(self, results):
        """Call function to perform photometric distortion on images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Result dict with images distorted.
        """
        imgs = results['img']
        new_imgs = []
        for img in imgs:
            assert img.dtype == np.float32, \
                'PhotoMetricDistortion needs the input image of dtype np.float32,'\
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'
            # random brightness
            if random.randint(2):
                delta = random.uniform(-self.brightness_delta,
                                    self.brightness_delta)
                img += delta

            # mode == 0 --> do random contrast first
            # mode == 1 --> do random contrast last
            mode = random.randint(2)
            if mode == 1:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # convert color from BGR to HSV
            img = mmcv.bgr2hsv(img)

            # random saturation
            if random.randint(2):
                img[..., 1] *= random.uniform(self.saturation_lower,
                                            self.saturation_upper)

            # random hue
            if random.randint(2):
                img[..., 0] += random.uniform(-self.hue_delta, self.hue_delta)
                img[..., 0][img[..., 0] > 360] -= 360
                img[..., 0][img[..., 0] < 0] += 360

            # convert color from HSV to BGR
            img = mmcv.hsv2bgr(img)

            # random contrast
            if mode == 0:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # randomly swap channels
            if random.randint(2):
                img = img[..., random.permutation(3)]
            new_imgs.append(img)
        results['img'] = new_imgs
        if 'is_debug' in results and results['is_debug']:
            save_img(results, 'PhotoMetricDistortionMultiViewImage')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(\nbrightness_delta={self.brightness_delta},\n'
        repr_str += 'contrast_range='
        repr_str += f'{(self.contrast_lower, self.contrast_upper)},\n'
        repr_str += 'saturation_range='
        repr_str += f'{(self.saturation_lower, self.saturation_upper)},\n'
        repr_str += f'hue_delta={self.hue_delta})'
        return repr_str


@TRANSFORMS.register_module()
class Bevlane_1_PhotoMetricDistortionMultiViewImage(object):
    """Apply photometric distortion to image sequentially, every transformation
    is applied with a probability of 0.5. The position of random contrast is in
    second or second to last.
    1. random brightness
    2. random contrast (mode 0)
    3. convert color from BGR to HSV
    4. random saturation
    5. random hue
    6. convert color from HSV to BGR
    7. random contrast (mode 1)
    8. randomly swap channels
    Args:
        brightness_delta (int): delta of brightness.
        contrast_range (tuple): range of contrast.
        saturation_range (tuple): range of saturation.
        hue_delta (int): delta of hue.
    """

    def __init__(self,
                 brightness_delta=8,
                 contrast_range=(0.95, 1.05),
                 saturation_range=(0.95, 1.05)):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range

    def __call__(self, results):
        """Call function to perform photometric distortion on images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Result dict with images distorted.
        """
        imgs = results['img']
        new_imgs = []
        for img in imgs:
            assert img.dtype == np.float32, \
                'PhotoMetricDistortion needs the input image of dtype np.float32,'\
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'
            # random brightness
            if random.randint(2):
                delta = random.uniform(-self.brightness_delta,
                                    self.brightness_delta)
                img += delta

            # mode == 0 --> do random contrast first
            # mode == 1 --> do random contrast last
            mode = random.randint(2)
            if mode == 1:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # convert color from BGR to HSV
            img = mmcv.bgr2hsv(img)

            # random saturation
            if random.randint(2):
                img[..., 1] *= random.uniform(self.saturation_lower,
                                            self.saturation_upper)

            # convert color from HSV to BGR
            img = mmcv.hsv2bgr(img)

            # random contrast
            if mode == 0:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            new_imgs.append(img)
        results['img'] = new_imgs
        if 'is_debug' in results and results['is_debug']:
            save_img(results, 'PhotoMetricDistortionMultiViewImage')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(\nbrightness_delta={self.brightness_delta},\n'
        repr_str += 'contrast_range='
        repr_str += f'{(self.contrast_lower, self.contrast_upper)},\n'
        repr_str += 'saturation_range='
        repr_str += f'{(self.saturation_lower, self.saturation_upper)},\n'
        repr_str += f'hue_delta={self.hue_delta})'
        return repr_str


@TRANSFORMS.register_module()
class CropMultiViewImage(object):
    """Crop the image
    Args:
        size (tuple, optional): Fixed padding size.
    """

    def __init__(self, size=None):
        self.size = size

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        results['img'] = [img[:self.size[0], :self.size[1], ...] for img in results['img']]
        results['img_shape'] = [img.shape for img in results['img']]
        results['img_fixed_size'] = self.size
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        return repr_str

@TRANSFORMS.register_module()
class RandomScaleImageMultiViewImage_fix_intrinsic(object):
    """Random scale the image
    Args:
        scales
    """

    def __init__(self, scales=[]):
        self.scales = scales
        assert len(self.scales)==1

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        rand_ind = np.random.permutation(range(len(self.scales)))[0]
        rand_scale = self.scales[rand_ind]

        y_size = [int(img.shape[0] * rand_scale) for img in results['img']] #nusc: (1600,900)
        x_size = [int(img.shape[1] * rand_scale) for img in results['img']]
        scale_factor = torch.eye(4)
        scale_factor[0, 0] *= rand_scale
        scale_factor[1, 1] *= rand_scale
        scale_factor[0, 2] = rand_scale
        scale_factor[1, 2] = rand_scale
        results['img'] = [mmcv.imresize(img, (x_size[idx], y_size[idx]), return_scale=False) for idx, img in
                          enumerate(results['img'])]
        lidar2img = [scale_factor @ l2i for l2i in results['lidar2img']]
        img_aug_matrix = [scale_factor for _ in results['lidar2img']]
        results['lidar2img'] = lidar2img
        results['img_aug_matrix'] = img_aug_matrix
        results['img_shape'] = [img.shape for img in results['img']]
        results['ori_shape'] = [img.shape for img in results['img']]
        cam_intrinsic  = [scale_factor @ intrinsic for intrinsic in results['cam_intrinsic']]
        #cam_intrinsic  = [scale_factor @ np.float32(intrinsic) for intrinsic in results['cam_intrinsic']]
        results['cam_intrinsic'] = cam_intrinsic
        return results


    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.scales}, '
        return repr_str

@TRANSFORMS.register_module()
class ScaleImageDepthMultiViewImage(object):
    """Random scale the image
    Args:
        scales
    """

    def __init__(self, scales=[0.5]):
        self.scales = scales

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        rand_scale = self.scales[0]
        img_shape = results['img_shape']
        y_size = int(img_shape[0] * rand_scale)
        x_size = int(img_shape[1] * rand_scale)
        scale_factor = np.eye(4)
        scale_factor[0, 0] *= rand_scale
        scale_factor[1, 1] *= rand_scale
        results['img'] = [mmcv.imresize(img, (x_size, y_size), return_scale=False) for img in results['img']]
        # lidar2img = [scale_factor @ l2i for l2i in results['lidar2img']]
        # results['lidar2img'] = lidar2img
        results['img_shape'] = [img.shape for img in results['img']]
        results['gt_depth'] = [mmcv.imresize(np.expand_dims(img,axis=2), (x_size, y_size), return_scale=False) for img in results['gt_depth']]
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.scales}, '
        return repr_str

@TRANSFORMS.register_module()
class ScaleDepthMultiView(object):
    """Random scale the image
    Args:
        scales
    """

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        img_shape = results['img_shape'][0]
        y_size = img_shape[0]
        x_size = img_shape[1]
        results['gt_depth'] = [mmcv.imresize(img, (int(x_size/4), int(y_size/4)), return_scale=False) for img in results['gt_depth']]
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.scales}, '
        return repr_str

@TRANSFORMS.register_module()
class HorizontalRandomFlipMultiViewImage(object):

    def __init__(self, flip_ratio=0.5):
        self.flip_ratio = 0.5

    def __call__(self, results):
        if 'is_debug' in results and results['is_debug']:
            save_img(results, 'OriginImage')
        if np.random.rand() >= self.flip_ratio:
            return results
        results = self.flip_bbox(results)
        if 'lidar2cam' in results:
            results = self.flip_cam_params(results)
        results = self.flip_img(results)
        
        # export for debug
        if 'is_debug' in results and results['is_debug']:
            save_img(results, 'HorizontalRandomFlipMultiViewImage')
        return results

    def flip_img(self, results, direction='horizontal'):
        results['img'] = [mmcv.imflip(img, direction) for img in results['img']]
        if 'gt_depth' in results:
            results['gt_depth'] = [mmcv.imflip(img, direction) for img in results['gt_depth']]
        return results

    def flip_cam_params(self, results):
        flip_factor = np.eye(4)
        flip_factor[1, 1] = -1
        lidar2cam = [l2c @ flip_factor for l2c in results['lidar2cam']]
        w = results['img_shape'][1] #  first into tuple shape of multiview image arrays (H,W,3,N)
        # w = results['img_shape'][0][1]
        lidar2img = []
        for cam_intrinsic, l2c in zip(results['cam_intrinsic'], lidar2cam):
            cam_intrinsic[0, 2] = w - cam_intrinsic[0, 2]
            lidar2img.append(cam_intrinsic @ l2c)
        results['lidar2cam'] = lidar2cam
        results['lidar2img'] = lidar2img
        return results

    def flip_bbox(self, input_dict, direction='horizontal'):
        assert direction in ['horizontal', 'vertical']
        if len(input_dict['bbox3d_fields']) == 0:  # test mode
            input_dict['bbox3d_fields'].append('empty_box3d')
            input_dict['empty_box3d'] = input_dict['box_type_3d'](
                np.array([], dtype=np.float32))
        assert len(input_dict['bbox3d_fields']) == 1
        for key in input_dict['bbox3d_fields']:
            if 'points' in input_dict:
                input_dict['points'] = input_dict[key].flip(
                    direction, points=input_dict['points'])
            else:
                input_dict[key].flip(direction)
        return input_dict

@TRANSFORMS.register_module()
class TransformationHomography(object):

    def __init__(self, training=True, data_config=None):

        self.training = training
        self.data_config = data_config

    def sample_augmentation(self,flip=None, scale=None):
        H, W = self.data_config['src_size']
        fH, fW = self.data_config['input_size']
        if self.training:
            resize = float(fW)/float(W)
            resize += np.random.uniform(*self.data_config['resize'])
            resize_dims = (int(W*resize), int(H*resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*self.data_config['crop_h']))*newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = self.data_config['flip'] and np.random.choice([0, 1])
            rotate = np.random.uniform(*self.data_config['rot'])
        else:
            resize = float(fW)/float(W)
            resize += self.data_config.get('resize_test', 0.0) #0.04
            if scale is not None:
                resize = scale
            resize_dims = (int(W * resize), int(H * resize))#(768,432)
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.data_config['crop_h'])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False if flip is None else flip
            rotate = 0
        return resize, resize_dims, crop, flip, rotate

    def get_rot(self, h):
        return torch.Tensor([
            [np.cos(h), np.sin(h)],
            [-np.sin(h), np.cos(h)],
        ])

    def img_transform_core(self, img, resize_dims, crop, flip, rotate):
        # adjust image
        img = img.resize(resize_dims)#(727,408)
        #img = mmcv.imresize(img, resize_dims, return_scale=False)
        img = img.crop(crop)#(704,256)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
            #img = mmcv.imflip(img, 'horizontal')                        ###

        img = img.rotate(rotate)
        return img

    def img_transform(self, img, post_rot, post_tran,
                  resize, resize_dims, crop,
                  flip, rotate):
        # adjust image
        img = self.img_transform_core(img, resize_dims, crop,flip,rotate)

        # post-homography transformation
        post_rot *= resize
        post_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            post_rot = A.matmul(post_rot)
            post_tran = A.matmul(post_tran) + b
        A = self.get_rot(rotate/180*np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        post_rot = A.matmul(post_rot)
        post_tran = A.matmul(post_tran) + b

        return img, post_rot, post_tran

    def get_image_data(self, results, flip=None, scale=None):
        imgs = []
        rots = []
        trans = []
        intrins = []
        post_rots = []
        post_trans = []

        imgs_list = results['img']
        for i, img in enumerate(imgs_list):
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)
            intrin = torch.Tensor(results['cam_intrinsic'][i])
            # rot = torch.Tensor(Quaternion(results['cam2lidar_rots'][i]).rotation_matrix)
            rot = torch.Tensor(results['cam2lidar_rots'][i])
            tran = torch.Tensor(results['cam2lidar_trans'][i])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # img =mmcv.bgr2rgb(img)                          ### bgr 2 rgb is work 
            img = Image.fromarray(img)
            # img_Image = Image.fromarray(np.uint8(img))    #.convert('RGB')  no work 

            resize, resize_dims, crop, flip, rotate = self.sample_augmentation(flip, scale)
            img, post_rot2, post_tran2 = self.img_transform(
                                                     img, post_rot, post_tran,
                                                     resize=resize,
                                                     resize_dims=resize_dims,
                                                     crop=crop,
                                                     flip=flip,
                                                     rotate=rotate)
            #img_Image.save('/home/lengjing/Documents/exper/bev/ref/lift-splat-shoot/runs/trans_after2.png')
            # for convenience, make augmentation matrices 3x3
            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2

            img = np.asarray(img) #RGB
            imgs.append(img)
            intrins.append(intrin)
            rots.append(rot)
            trans.append(tran)
            post_rots.append(post_rot)
            post_trans.append(post_tran)

        return (imgs, torch.stack(rots), torch.stack(trans),
                torch.stack(intrins), torch.stack(post_rots), torch.stack(post_trans))

    def __call__(self, results):

        # results['img_inputs'] = self.get_image_data(results)
        # return results
        imgs, rots, trans, intrins, post_rots, post_trans = self.get_image_data(results)
        results['img'] = imgs
        results['rots'] = rots
        results['trans'] = trans
        results['intrins'] = intrins
        results['post_rots'] = post_rots
        results['post_trans'] = post_trans
        # results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).int()]) for img in results['img']]
        
        return results
    
    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(is_train={self.is_train}, '
        return repr_str

@TRANSFORMS.register_module()
class TransBBoxFromLidarToEgo(object):
    def __init__(self,is_train):
        self.is_train = is_train

    def convert_to_nusc_box(self, box3d):
        # from torch to numpy
        box_gravity_center = box3d.gravity_center.numpy() #[59,3]
        box_dims = box3d.dims.numpy() #[59,3]
        # box_yaw = box3d.yaw.numpy() #[59]
        box_orient = box3d.tensor.numpy()[:,6:] # 
        # our LiDAR coordinate system -> nuScenes box coordinate system
        nus_box_dims = box_dims[:, [1, 0, 2]] # w,h,l -> ?
        box_list=[]
        for i in range(len(box3d)):
            box = NuScenesBox(
                box_gravity_center[i],
                nus_box_dims[i],
                Quaternion(box_orient[i]))
            box_list.append(box)
        return box_list

    def convert_to_ego(self, results):
        gt_bboxes_3d = results['gt_bboxes_3d'] # LiDARInstance3DBoxes in lidar coordinate
        lidar2ego_rots = results['lidar2ego_rots']
        lidar2ego_trans = results['lidar2ego_trans']
        # convert LiDARInstance3DBoxes to NuScenesBox
        boxes = self.convert_to_nusc_box(gt_bboxes_3d)
        box_list = []
        
        for box in boxes:
            box.rotate(Quaternion(lidar2ego_rots))
            box.translate(np.array(lidar2ego_trans))
            box_list.append(box)
        return box_list

    def nus_to_instance3dBox(self, box_list, results):
        gt_bboxes_3d = results['gt_bboxes_3d']
        num_box = len(box_list)
        box_tensor = torch.Tensor(shape=gt_bboxes_3d.tensor.shape)
        for i, box in enumerate(box_list):
            box_tensor[i,:3] = torch.Tensor(box.center)
            box_tensor[i,3:6] = torch.Tensor(box.wlh)
            box_tensor[i,6] =  torch.Tensor(box.orientation.axis) # axis

        gt_bboxes_3d = LiDARInstance3DBoxes(box_tensor)
        return gt_bboxes_3d
        
    def transBBox(self, results):
        box_list = self.convert_to_ego(results)
        gt_bboxes_3d = self.nus_to_instance3dBox(box_list, results)
        results['gt_bboxes_3d'] = gt_bboxes_3d

    def __call__(self, results):
        results = self.transBBox(results)
        return results

@TRANSFORMS.register_module()
class RandomCropMultiViewImage:
    """Random crop the image & bboxes & masks.

    The absolute `crop_size` is sampled based on `crop_type` and `image_size`,
    then the cropped results are generated.

    Args:
        crop_size (tuple): The relative ratio or absolute pixels of
            height and width.
        crop_type (str, optional): one of "relative_range", "relative",
            "absolute", "absolute_range". "relative" randomly crops
            (h * crop_size[0], w * crop_size[1]) part from an input of size
            (h, w). "relative_range" uniformly samples relative crop size from
            range [crop_size[0], 1] and [crop_size[1], 1] for height and width
            respectively. "absolute" crops from an input with absolute size
            (crop_size[0], crop_size[1]). "absolute_range" uniformly samples
            crop_h in range [crop_size[0], min(h, crop_size[1])] and crop_w
            in range [crop_size[0], min(w, crop_size[1])]. Default "absolute".
        allow_negative_crop (bool, optional): Whether to allow a crop that does
            not contain any bbox area. Default False.
        recompute_bbox (bool, optional): Whether to re-compute the boxes based
            on cropped instance masks. Default False.
        bbox_clip_border (bool, optional): Whether clip the objects outside
            the border of the image. Defaults to True.

    Note:
        - If the image is smaller than the absolute crop size, return the
            original image.
        - The keys for bboxes, labels and masks must be aligned. That is,
          `gt_bboxes` corresponds to `gt_labels` and `gt_masks`, and
          `gt_bboxes_ignore` corresponds to `gt_labels_ignore` and
          `gt_masks_ignore`.
        - If the crop does not contain any gt-bbox region and
          `allow_negative_crop` is set to False, skip this image.
    """

    def __init__(self,
                 crop_size,
                 crop_type='absolute',
                 allow_negative_crop=False,
                 recompute_bbox=False,
                 bbox_clip_border=True):
        if crop_type not in [
                'relative_range', 'relative', 'absolute', 'absolute_range'
        ]:
            raise ValueError(f'Invalid crop_type {crop_type}.')
        if crop_type in ['absolute', 'absolute_range']:
            assert crop_size[0] > 0 and crop_size[1] > 0
            assert isinstance(crop_size[0], int) and isinstance(
                crop_size[1], int)
        else:
            assert 0 < crop_size[0] <= 1 and 0 < crop_size[1] <= 1
        self.crop_size = crop_size
        self.crop_type = crop_type
        self.allow_negative_crop = allow_negative_crop
        self.bbox_clip_border = bbox_clip_border
        self.recompute_bbox = recompute_bbox

    def _crop_data(self, results, crop_size, allow_negative_crop):
        """Function to randomly crop images, bounding boxes, masks, semantic
        segmentation maps.

        Args:
            results (dict): Result dict from loading pipeline.
            crop_size (tuple): Expected absolute size after cropping, (h, w).
            allow_negative_crop (bool): Whether to allow a crop that does not
                contain any bbox area. Default to False.

        Returns:
            dict: Randomly cropped results, 'img_shape' key in result dict is
                updated according to crop size.
        """
        assert crop_size[0] > 0 and crop_size[1] > 0
        # results['img'] = [img[:self.size[0], :self.size[1], ...] for img in results['img']]
        # results['img_shape'] = [img.shape for img in results['img']]
        results['img_fixed_size'] = self.crop_size
        resized_imgs = []
        resized_img_shape = []
        for img in results['img']:
            margin_h = max(img.shape[0] - crop_size[0], 0)
            margin_w = max(img.shape[1] - crop_size[1], 0)
            offset_h = np.random.randint(0, margin_h + 1)
            offset_w = np.random.randint(0, margin_w + 1)
            crop_y1, crop_y2 = offset_h, offset_h + crop_size[0]
            crop_x1, crop_x2 = offset_w, offset_w + crop_size[1]

            # crop the image
            img = img[crop_y1:crop_y2, crop_x1:crop_x2, ...]
            img_shape = img.shape
            resized_imgs.append(img)
            resized_img_shape.append(img_shape)

        results['img_shape'] = resized_img_shape
        results['img'] = resized_imgs
        return results

    def _get_crop_size(self, image_size):
        """Randomly generates the absolute crop size based on `crop_type` and
        `image_size`.

        Args:
            image_size (tuple): (h, w).

        Returns:
            crop_size (tuple): (crop_h, crop_w) in absolute pixels.
        """
        h, w = image_size
        if self.crop_type == 'absolute':
            return (min(self.crop_size[0], h), min(self.crop_size[1], w))
        elif self.crop_type == 'absolute_range':
            assert self.crop_size[0] <= self.crop_size[1]
            crop_h = np.random.randint(
                min(h, self.crop_size[0]),
                min(h, self.crop_size[1]) + 1)
            crop_w = np.random.randint(
                min(w, self.crop_size[0]),
                min(w, self.crop_size[1]) + 1)
            return crop_h, crop_w
        elif self.crop_type == 'relative':
            crop_h, crop_w = self.crop_size
            return int(h * crop_h + 0.5), int(w * crop_w + 0.5)
        elif self.crop_type == 'relative_range':
            crop_size = np.asarray(self.crop_size, dtype=np.float32)
            crop_h, crop_w = crop_size + np.random.rand(2) * (1 - crop_size)
            return int(h * crop_h + 0.5), int(w * crop_w + 0.5)

    def __call__(self, results):
        """Call function to randomly crop images, bounding boxes, masks,
        semantic segmentation maps.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Randomly cropped results, 'img_shape' key in result dict is
                updated according to crop size.
        """
        image_size = results['img'][0].shape[:2]
        crop_size = self._get_crop_size(image_size)
        results = self._crop_data(results, crop_size, self.allow_negative_crop)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(crop_size={self.crop_size}, '
        repr_str += f'crop_type={self.crop_type}, '
        repr_str += f'allow_negative_crop={self.allow_negative_crop}, '
        repr_str += f'bbox_clip_border={self.bbox_clip_border})'
        return repr_str

@TRANSFORMS.register_module()
class FixVerticalRandomCropMultiViewImage:
    """Random horizon crop, fix vertical crop from floor.
    Args:
        crop_size (tuple): The relative ratio or absolute pixels of
            height and width.
    """

    def __init__(self,
                 crop_size,
                 fix=False,
                 offset_w=0):
        self.crop_size = crop_size
        self.fix = fix
        self.offset_w = offset_w

    def _crop_data(self, results):
        """Function to randomly crop images, bounding boxes, masks, semantic
        segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
            crop_size (tuple): Expected absolute size after cropping, (h, w).

        Returns:
            dict: Randomly cropped results, 'img_shape' key in result dict is
                updated according to crop size.
        """
        crop_size = self.crop_size
        assert crop_size[0] > 0 and crop_size[1] > 0
        image_size = results['img'][0].shape[:2]

        # results['img'] = [img[:self.size[0], :self.size[1], ...] for img in results['img']]
        # results['img_shape'] = [img.shape for img in results['img']]
        resized_imgs = []
        resized_depths = []
        resized_img_shape = []
        for i, img in enumerate(results['img']):
            margin_w = max(img.shape[1] - crop_size[1], 0)
            if fix==False:
                offset_w = np.random.randint(0, margin_w + 1)
            else:
                # offset_w = self.offset_w
                offset_w = int(margin_w/2)
            offset_h = image_size[0] - crop_size[0] - 1
            crop_y1, crop_y2 = offset_h, offset_h + crop_size[0]
            crop_x1, crop_x2 = offset_w, offset_w + crop_size[1]

            # crop the image
            img = img[crop_y1:crop_y2, crop_x1:crop_x2, ...]
            img_shape = img.shape
            resized_imgs.append(img)
            resized_img_shape.append(img_shape)

            if 'gt_depth' in results:
                depth = results['gt_depth'][i][crop_y1:crop_y2, crop_x1:crop_x2]
                resized_depths.append(depth)


        results['img_shape'] = resized_img_shape
        results['img'] = resized_imgs
        results['img_fixed_size'] = self.crop_size
        if 'gt_depth' in results:
            results['gt_depth'] = resized_depths
        return results

    def __call__(self, results):
        """Call function to randomly crop images, bounding boxes, masks,
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Randomly cropped results, 'img_shape' key in result dict is
                updated according to crop size.
        """
        results = self._crop_data(results)
        if 'is_debug' in results and results['is_debug']:
            save_img(results, 'FixVerticalRandomCropMultiViewImage')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(crop_size={self.crop_size}, '
        return repr_str

@TRANSFORMS.register_module()
class TestFixCropMultiViewImage:
    """fix horizon and vertical crop (x1,x2,y1,y2)=(32,736,176,432).
    Args:
        crop_size (tuple): The relative ratio or absolute pixels of
            height and width.
    """

    def __init__(self, crop_cord=(32,736,176,432)):
        self.crop_cord = crop_cord

    def _crop_data(self, results):
        """Function to randomly crop images, bounding boxes, masks, semantic
        segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
            crop_size (tuple): expect size (x1,x2,y1,y2).

        Returns:
            dict: Randomly cropped results, 'img_shape' key in result dict is
                updated according to crop size.
        """
        crop_cord = self.crop_cord
        assert crop_cord[0] > 0 and crop_cord[2] > 0
        image_size = results['img'][0].shape[:2]

        # results['img'] = [img[:self.size[0], :self.size[1], ...] for img in results['img']]
        # results['img_shape'] = [img.shape for img in results['img']]
        resized_imgs = []
        resized_img_shape = []
        for img in results['img']:
            # crop the image, img shape: (h,w,3)
            img = img[crop_cord[2]:crop_cord[3], crop_cord[0]:crop_cord[1], ...]
            img_shape = img.shape
            resized_imgs.append(img)
            resized_img_shape.append(img_shape)

        results['img_shape'] = resized_img_shape
        results['img'] = resized_imgs
        results['img_fixed_size'] = (crop_cord[3] - crop_cord[2], crop_cord[1]-crop_cord[0])
        # save_img(results, 'TestFixCropMultiViewImage')
        return results

    def __call__(self, results):
        """Call function to randomly crop images, bounding boxes, masks,
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Randomly cropped results, 'img_shape' key in result dict is
                updated according to crop size.
        """
        results = self._crop_data(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(crop_cord={self.crop_cord}, '
        return repr_str

@TRANSFORMS.register_module()
class LoadAddCamIntrinsic(object):

    def __init__(self, is_train=True):

        self.is_train = is_train
        
    def img_transform(self, img_Image, resize_dims, crop,
                  flip, rotate):
        # adjust image
        img_Image = img_Image.resize(resize_dims)
        #img = mmcv.imresize(img, resize_dims, return_scale=False)
        img_Image = img_Image.crop(crop)
        if flip:
            img_Image = img_Image.transpose(method=Image.FLIP_LEFT_RIGHT)
            #img = mmcv.imflip(img, 'horizontal')                        ###

        img_Image = img_Image.rotate(rotate)
        return img_Image
    
    def get_image_data(self, results):
        imgs = []
        intrins = []
        imgs_list = results['img']
        for i, img in enumerate(imgs_list):
            # post_rot = torch.eye(2)
            # post_tran = torch.zeros(2)
            intrin = torch.Tensor(results['cam_intrinsic'][i])
            
            # rot = torch.Tensor(Quaternion(results['cam2lidar_rots'][i]).rotation_matrix)
            # rot = torch.Tensor(results['cam2lidar_rots'][i])
            # tran = torch.Tensor(results['cam2lidar_trans'][i])
            #img =mmcv.bgr2rgb(img)                          ### bgr 2 rgb is work 
            img_Image = Image.fromarray(np.uint8(img))    #.convert('RGB')  no work 

            #resize, resize_dims, crop, flip, rotate = self.sample_augmentation()
            # img_Image, post_rot2, post_tran2 = self.img_transform(
            #                                          img_Image, post_rot, post_tran,
            #                                          resize=resize,
            #                                          resize_dims=resize_dims,
            #                                          crop=crop,
            #                                          flip=flip,
            #                                          rotate=rotate)
            #img_Image.save('/home/lengjing/Documents/exper/bev/ref/lift-splat-shoot/runs/trans_after2.png')
            # for convenience, make augmentation matrices 3x3
            # post_tran = torch.zeros(3)
            # post_rot = torch.eye(3)
            # post_tran[:2] = post_tran2
            # post_rot[:2, :2] = post_rot2

            img = np.asarray(img_Image)
            imgs.append(img)
            intrins.append(intrin)
        return (imgs, torch.stack(intrins))

    def __call__(self, results):

        imgs, intrins = self.get_image_data(results)
        results['img'] = imgs
        results['intrins'] = intrins 
        return results

    
    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(is_train={self.is_train}, '
        return repr_str

@TRANSFORMS.register_module()
class AffineResize_Resize(object):
    """Get the affine transform matrices to the target size.

    Different from :class:`RandomAffine` in MMDetection, this class can
    calculate the affine transform matrices while resizing the input image
    to a fixed size. The affine transform matrices include: 1) matrix
    transforming original image to the network input image size. 2) matrix
    transforming original image to the network output feature map size.

    Args:
        img_scale (tuple): Images scales for resizing.
        down_ratio (int): The down ratio of feature map.
            Actually the arg should be >= 1.
        bbox_clip_border (bool, optional): Whether clip the objects
            outside the border of the image. Defaults to True.
    """

    def __init__(self, img_scale, down_ratio, bbox_clip_border=True):

        self.img_scale = img_scale
        self.down_ratio = down_ratio
        self.bbox_clip_border = bbox_clip_border

    def __call__(self, results):
        """Call function to do affine transform to input image and labels.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Results after affine resize, 'affine_aug', 'trans_mat'
                keys are added in the result dict.
        """
        # The results have gone through RandomShiftScale before AffineResize
        if 'center' not in results:
            img = results['img']
            height, width = img.shape[:2]
            center = np.array([width / 2, height / 2], dtype=np.float32)
            size = np.array([width, height], dtype=np.float32)
            results['affine_aug'] = False
        else:
            # The results did not go through RandomShiftScale before
            # AffineResize
            img = results['img']
            center = results['center']
            size = results['size']

        trans_affine = self._get_transform_matrix(center, size, self.img_scale)
        img = cv2.resize(img,self.img_scale)

        if isinstance(self.down_ratio, tuple):
            trans_mat = [
                self._get_transform_matrix(
                    center, size,
                    (self.img_scale[0] // ratio, self.img_scale[1] // ratio))
                for ratio in self.down_ratio
            ]  # (3, 3)
        else:
            trans_mat = self._get_transform_matrix(
                center, size, (self.img_scale[0] // self.down_ratio,
                               self.img_scale[1] // self.down_ratio))

        results['img'] = img
        results['img_shape'] = img.shape
        results['pad_shape'] = img.shape
        results['trans_mat'] = trans_mat

        self._affine_bboxes(results, trans_affine)

        if 'centers2d' in results:
            centers2d = self._affine_transform(results['centers2d'],
                                               trans_affine)
            valid_index = (centers2d[:, 0] >
                           0) & (centers2d[:, 0] <
                                 self.img_scale[0]) & (centers2d[:, 1] > 0) & (
                                     centers2d[:, 1] < self.img_scale[1])
            results['centers2d'] = centers2d[valid_index]

            for key in results.get('bbox_fields', []):
                if key in ['gt_bboxes']:
                    results[key] = results[key][valid_index]
                    if 'gt_labels' in results:
                        results['gt_labels'] = results['gt_labels'][
                            valid_index]
                    if 'gt_masks' in results:
                        raise NotImplementedError(
                            'AffineResize only supports bbox.')

            for key in results.get('bbox3d_fields', []):
                if key in ['gt_bboxes_3d']:
                    results[key].tensor = results[key].tensor[valid_index]
                    if 'gt_labels_3d' in results:
                        results['gt_labels_3d'] = results['gt_labels_3d'][
                            valid_index]

            results['depths'] = results['depths'][valid_index]
        save_img_mono3d(results, 'AffineResize_Resize')
        return results

    def _affine_bboxes(self, results, matrix):
        """Affine transform bboxes to input image.

        Args:
            results (dict): Result dict from loading pipeline.
            matrix (np.ndarray): Matrix transforming original
                image to the network input image size.
                shape: (3, 3)
        """

        for key in results.get('bbox_fields', []):
            bboxes = results[key]
            bboxes[:, :2] = self._affine_transform(bboxes[:, :2], matrix)
            bboxes[:, 2:] = self._affine_transform(bboxes[:, 2:], matrix)
            if self.bbox_clip_border:
                bboxes[:,
                       [0, 2]] = bboxes[:,
                                        [0, 2]].clip(0, self.img_scale[0] - 1)
                bboxes[:,
                       [1, 3]] = bboxes[:,
                                        [1, 3]].clip(0, self.img_scale[1] - 1)
            results[key] = bboxes

    def _affine_transform(self, points, matrix):
        """Affine transform bbox points to input image.

        Args:
            points (np.ndarray): Points to be transformed.
                shape: (N, 2)
            matrix (np.ndarray): Affine transform matrix.
                shape: (3, 3)

        Returns:
            np.ndarray: Transformed points.
        """
        num_points = points.shape[0]
        hom_points_2d = np.concatenate((points, np.ones((num_points, 1))),
                                       axis=1)
        hom_points_2d = hom_points_2d.T
        affined_points = np.matmul(matrix, hom_points_2d).T
        return affined_points[:, :2]

    def _get_transform_matrix(self, center, scale, output_scale):
        """Get affine transform matrix.

        Args:
            center (tuple): Center of current image.
            scale (tuple): Scale of current image.
            output_scale (tuple[float]): The transform target image scales.

        Returns:
            np.ndarray: Affine transform matrix.
        """
        # TODO: further add rot and shift here.
        src_w = scale[0]
        dst_w = output_scale[0]
        dst_h = output_scale[1]

        src_dir = np.array([0, src_w * -0.5])
        dst_dir = np.array([0, dst_w * -0.5])

        src = np.zeros((3, 2), dtype=np.float32)
        dst = np.zeros((3, 2), dtype=np.float32)
        src[0, :] = center
        src[1, :] = center + src_dir
        dst[0, :] = np.array([dst_w * 0.5, dst_h * 0.5])
        dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5]) + dst_dir

        src[2, :] = self._get_ref_point(src[0, :], src[1, :])
        dst[2, :] = self._get_ref_point(dst[0, :], dst[1, :])

        get_matrix = cv2.getAffineTransform(src, dst)

        matrix = np.concatenate((get_matrix, [[0., 0., 1.]]))

        return matrix.astype(np.float32)

    def _get_ref_point(self, ref_point1, ref_point2):
        """Get reference point to calculate affine transform matrix.

        While using opencv to calculate the affine matrix, we need at least
        three corresponding points separately on original image and target
        image. Here we use two points to get the the third reference point.
        """
        d = ref_point1 - ref_point2
        ref_point3 = ref_point2 + np.array([-d[1], d[0]])
        return ref_point3

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(img_scale={self.img_scale}, '
        repr_str += f'down_ratio={self.down_ratio}) '
        return repr_str

@TRANSFORMS.register_module()
class AffineResize_ResizeCrop(object):
    """Get the affine transform matrices to the target size.

    Different from :class:`RandomAffine` in MMDetection, this class can
    calculate the affine transform matrices while resizing the input image
    to a fixed size. The affine transform matrices include: 1) matrix
    transforming original image to the network input image size. 2) matrix
    transforming original image to the network output feature map size.

    Args:
        img_scale (tuple): Images scales for resizing.
        down_ratio (int): The down ratio of feature map.
            Actually the arg should be >= 1.
        bbox_clip_border (bool, optional): Whether clip the objects
            outside the border of the image. Defaults to True.
    """

    def __init__(self, img_scale, down_ratio, bbox_clip_border=True, crop_size=None):

        self.img_scale = img_scale
        self.down_ratio = down_ratio
        self.bbox_clip_border = bbox_clip_border
        self.crop_size = crop_size

    def __call__(self, results):
        """Call function to do affine transform to input image and labels.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Results after affine resize, 'affine_aug', 'trans_mat'
                keys are added in the result dict.
        """
        # The results have gone through RandomShiftScale before AffineResize
        if 'center' not in results:
            img = results['img']
            height, width = img.shape[:2]
            center = np.array([width / 2, height / 2], dtype=np.float32)
            size = np.array([width, height], dtype=np.float32)
            results['affine_aug'] = False
        else:
            # The results did not go through RandomShiftScale before
            # AffineResize
            img = results['img']
            center = results['center']
            size = results['size']

        trans_affine = self._get_transform_matrix(center, size, self.img_scale)
        img = cv2.resize(img,self.img_scale)

       

        if isinstance(self.down_ratio, tuple):
            trans_mat = [
                self._get_transform_matrix(
                    center, size,
                    (self.img_scale[0] // ratio, self.img_scale[1] // ratio))
                for ratio in self.down_ratio
            ]  # (3, 3)
        else:
            trans_mat = self._get_transform_matrix(
                center, size, (self.img_scale[0] // self.down_ratio,
                               self.img_scale[1] // self.down_ratio))
        results['cam2img'][0] = [self.img_scale[0] / results['ori_shape'][1] * item for item in results['cam2img'][0]]
        results['cam2img'][1] =  [self.img_scale[1] / results['ori_shape'][0] * item for item in results['cam2img'][1]]


        if self.crop_size:
            h = img.shape[0]
            img = img[0:self.crop_size[1],:,:]

        results['img'] = img
        results['img_shape'] = img.shape
        results['pad_shape'] = img.shape
        results['trans_mat'] = trans_mat

        self._affine_bboxes(results, trans_affine)

        if 'centers2d' in results:
            centers2d = self._affine_transform(results['centers2d'],
                                               trans_affine)
            # valid_index = (centers2d[:, 0] >
            #                0) & (centers2d[:, 0] <
            #                      self.img_scale[0]) & (centers2d[:, 1] > 0) & (
            #                          centers2d[:, 1] < self.img_scale[1])
            valid_index = (centers2d[:, 0] >
                           0) & (centers2d[:, 0] <
                                 self.crop_size[0]) & (centers2d[:, 1] > 0) & (
                                     centers2d[:, 1] < self.crop_size[1])
            results['centers2d'] = centers2d[valid_index]

            for key in results.get('bbox_fields', []):
                if key in ['gt_bboxes']:
                    results[key] = results[key][valid_index]
                    if 'gt_labels' in results:
                        results['gt_labels'] = results['gt_labels'][
                            valid_index]
                    if 'gt_masks' in results:
                        raise NotImplementedError(
                            'AffineResize only supports bbox.')

            for key in results.get('bbox3d_fields', []):
                if key in ['gt_bboxes_3d']:
                    results[key].tensor = results[key].tensor[valid_index]
                    if 'gt_labels_3d' in results:
                        results['gt_labels_3d'] = results['gt_labels_3d'][
                            valid_index]

            results['depths'] = results['depths'][valid_index]
        # save_img_mono3d(results, 'AffineResize_ResizeCrop2')
        return results

    def _affine_bboxes(self, results, matrix):
        """Affine transform bboxes to input image.

        Args:
            results (dict): Result dict from loading pipeline.
            matrix (np.ndarray): Matrix transforming original
                image to the network input image size.
                shape: (3, 3)
        """

        for key in results.get('bbox_fields', []):
            bboxes = results[key]
            bboxes[:, :2] = self._affine_transform(bboxes[:, :2], matrix)
            bboxes[:, 2:] = self._affine_transform(bboxes[:, 2:], matrix)
            if self.bbox_clip_border:
                bboxes[:,
                       [0, 2]] = bboxes[:,
                                        [0, 2]].clip(0, self.crop_size[0] - 1)
                bboxes[:,
                       [1, 3]] = bboxes[:,
                                        [1, 3]].clip(0, self.crop_size[1] - 1)
            results[key] = bboxes

    def _affine_transform(self, points, matrix):
        """Affine transform bbox points to input image.

        Args:
            points (np.ndarray): Points to be transformed.
                shape: (N, 2)
            matrix (np.ndarray): Affine transform matrix.
                shape: (3, 3)

        Returns:
            np.ndarray: Transformed points.
        """
        num_points = points.shape[0]
        hom_points_2d = np.concatenate((points, np.ones((num_points, 1))),
                                       axis=1)
        hom_points_2d = hom_points_2d.T
        affined_points = np.matmul(matrix, hom_points_2d).T
        return affined_points[:, :2]

    def _get_transform_matrix(self, center, scale, output_scale):
        """Get affine transform matrix.

        Args:
            center (tuple): Center of current image.
            scale (tuple): Scale of current image.
            output_scale (tuple[float]): The transform target image scales.

        Returns:
            np.ndarray: Affine transform matrix.
        """
        # TODO: further add rot and shift here.
        src_w = scale[0]
        dst_w = output_scale[0]
        dst_h = output_scale[1]

        src_dir = np.array([0, src_w * -0.5])
        dst_dir = np.array([0, dst_w * -0.5])

        src = np.zeros((3, 2), dtype=np.float32)
        dst = np.zeros((3, 2), dtype=np.float32)
        src[0, :] = center
        src[1, :] = center + src_dir
        dst[0, :] = np.array([dst_w * 0.5, dst_h * 0.5])
        dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5]) + dst_dir

        src[2, :] = self._get_ref_point(src[0, :], src[1, :])
        dst[2, :] = self._get_ref_point(dst[0, :], dst[1, :])

        get_matrix = cv2.getAffineTransform(src, dst)

        matrix = np.concatenate((get_matrix, [[0., 0., 1.]]))

        return matrix.astype(np.float32)

    def _get_ref_point(self, ref_point1, ref_point2):
        """Get reference point to calculate affine transform matrix.

        While using opencv to calculate the affine matrix, we need at least
        three corresponding points separately on original image and target
        image. Here we use two points to get the the third reference point.
        """
        d = ref_point1 - ref_point2
        ref_point3 = ref_point2 + np.array([-d[1], d[0]])
        return ref_point3

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(img_scale={self.img_scale}, '
        repr_str += f'down_ratio={self.down_ratio}) '
        return repr_str

@TRANSFORMS.register_module()
class FixScaleImageMultiViewImage(object):  
    """Random scale the image
    Args:
        scales
    """

    def __init__(self, img_scale):
        self.img_scale = img_scale

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        scale_x = self.img_scale[0] / results['img'][0].shape[1]
        scale_y = self.img_scale[1] / results['img'][0].shape[0]
        results['img'] = [cv2.resize(img, self.img_scale) for img in results['img']]
        lidar2img_list = []
        cam_intrinsic_list = []
        for cam_intrinsic,lidar2cam in zip(results['cam_intrinsic'], results['lidar2cam']):
            cam_intrinsic[0,:] *= scale_x
            cam_intrinsic[1,:] *= scale_y
            viewpad = np.eye(4)
            viewpad[:cam_intrinsic.shape[0], :cam_intrinsic.shape[1]] = cam_intrinsic
            lidar2img = (viewpad @ lidar2cam)
            lidar2img = torch.from_numpy(lidar2img)
            lidar2img_list.append(lidar2img)
        lidar2img_list = torch.stack(lidar2img_list)
        results['lidar2img'] = lidar2img_list
        results['cam_intrinsic'] = cam_intrinsic_list
        homography_crop_resize
        if 'gt_depth' in results:
            results['gt_depth'] = [mmcv.imresize(np.expand_dims(img,axis=2), self.img_scale, return_scale=False) for img in results['gt_depth']]
       
        # results['img_shape'] = [(img.shape) for img in results['img']]
        results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).int()]) for img in results['img']]
        results['scale_factor'] = (scale_x,scale_y)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.img_scale}, '
        return repr_str

@TRANSFORMS.register_module()
class FixScaleCropImageMultiViewImage(object):  
    """Random scale the image
    Args:
        scales
    """

    def __init__(self, img_scale, crop_y):
        self.img_scale = img_scale
        self.crop_y = crop_y

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        # save_img(results, 'FixScaleCropImageMultiViewImage_before')
        H_c = homography_crop_resize(results['img'][0].shape, self.crop_y,self.img_scale[::-1])

        img_list = []
        for img in results['img']:
            resized_img = img[self.crop_y:results['img'][0].shape[0],:,:]
            resized_img = cv2.resize(resized_img, self.img_scale)
            img_list.append(resized_img)
        
        results['img'] = img_list
            
        lidar2img_list = []
        cam_intrinsic_list = []
        for cam_intrinsic,lidar2cam in zip(results['cam_intrinsic'], results['lidar2cam']):
            H_crop = np.eye(4)
            H_crop[:H_c.shape[0],:H_c.shape[1]] = H_c
            lidar2img = homography_lidar2img(cam_intrinsic, lidar2cam, H_crop)
            lidar2img = torch.from_numpy(lidar2img)
            lidar2img_list.append(lidar2img)
            new_cam_intrinsic = (H_crop*cam_intrinsic) # change to new intrinsic
            new_cam_intrinsic = torch.from_numpy(new_cam_intrinsic)
            cam_intrinsic_list.append(new_cam_intrinsic)
        lidar2img_list = torch.stack(lidar2img_list)
        results['lidar2img'] = lidar2img_list
        results['cam_intrinsic'] = cam_intrinsic_list

        if 'gt_depth' in results:
            results['gt_depth'] = [mmcv.imresize(np.expand_dims(img,axis=2), self.img_scale, return_scale=False) for img in results['gt_depth']]
       
        # results['img_shape'] = [(img.shape) for img in results['img']]
        results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).int()]) for img in results['img']]
        # results['scale_factor'] = (scale_x,scale_y)
        # save_img(results, 'FixScaleCropImageMultiViewImage')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.img_scale}, '
        return repr_str


@TRANSFORMS.register_module()
class ResizeCropFlipImage(object):
    """Random resize, Crop and flip the image
    Args:
        size (tuple, optional): Fixed padding size.
    """

    def __init__(self, data_aug_conf=None, training=True, shape_is_int=True, crop_from_bottom=True, lidar2cam_to_tensor=False):
        self.data_aug_conf = data_aug_conf
        self.training = training
        self.shape_is_int = shape_is_int
        self.crop_from_bottom = crop_from_bottom
        self.lidar2cam_to_tensor = lidar2cam_to_tensor

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """

        imgs = results["img"]
        N = len(imgs)
        new_imgs = []
        resize, resize_dims, crop, flip, rotate = self._sample_augmentation()
        for i in range(N):
            img = Image.fromarray(np.uint8(imgs[i]))
            # augmentation (resize, crop, horizontal flip, rotate)
            # resize, resize_dims, crop, flip, rotate = self._sample_augmentation()  ###different view use different aug (BEV Det)
            img, ida_mat = self._img_transform_cv(
                img,
                resize=resize,
                resize_dims=resize_dims,
                crop=crop,
                flip=flip,
                rotate=rotate,
            )
            new_imgs.append(np.array(img).astype(np.float32))
            results['cam_intrinsic'][i][:3, :3] = ida_mat @ results['cam_intrinsic'][i][:3, :3]

        results["img"] = new_imgs
        results['lidar2img'] = []
        for i in range(len(results['lidar2cam'])):
            temp = results['cam_intrinsic'][i] @ results['lidar2cam'][i]
            temp = np.float32(temp)
            temp = torch.from_numpy(temp)
            results['lidar2img'].append(temp)
            
        #results['lidar2img'] = [torch.from_numpy(np.float32(results['cam_intrinsic'][i] @ results['lidar2cam'][i]) for i in range(len(results['lidar2cam'])))]
        results['lidar2img'] = torch.stack(results['lidar2img'])
        results['cam_intrinsic'] = [torch.from_numpy(results['cam_intrinsic'][i]) for i in range(len(results['cam_intrinsic']))]
        results['cam_intrinsic'] = torch.stack(results['cam_intrinsic'])
        if self.lidar2cam_to_tensor:
            results['lidar2cam'] = [torch.from_numpy(results['lidar2cam'][i]) for i in range(len(results['lidar2cam']))]
            results['lidar2cam'] = torch.stack(results['lidar2cam'])
            # results['cam_dist'] = [torch.from_numpy(results['cam_dist'][i]) for i in range(len(results['cam_dist']))]
            # results['cam_dist'] = torch.stack(results['cam_dist'])
        if self.shape_is_int:
            results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).int()]) for img in results['img']]
        else:
            results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).float()]) for img in results['img']]
        results['pad_shape'] = [img.shape for img in results["img"]]
        # save_img(results, 'ResizeCropFlipImage')
        
        # img_aug_matrix = [ida_mat for _ in results['lidar2img']]
        # results['img_aug_matrix'] = img_aug_matrix
        return results

    def _get_rot(self, h):

        return torch.Tensor(
            [
                [np.cos(h), np.sin(h)],
                [-np.sin(h), np.cos(h)],
            ]
        )

    def _img_transform(self, img, resize, resize_dims, crop, flip, rotate):
        ida_rot = torch.eye(2)
        ida_tran = torch.zeros(2)
        # adjust image
        img = img.resize(resize_dims, resample=0)
        img = img.crop(crop)
        
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)

        # post-homography transformation
        ida_rot *= resize
        ida_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            ida_rot = A.matmul(ida_rot)
            ida_tran = A.matmul(ida_tran) + b
        A = self._get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        ida_rot = A.matmul(ida_rot)
        ida_tran = A.matmul(ida_tran) + b
        ida_mat = torch.eye(3)
        ida_mat[:2, :2] = ida_rot
        ida_mat[:2, 2] = ida_tran
        return img, ida_mat

    def _img_transform_cv(self, img, resize, resize_dims, crop, flip, rotate):
        ida_rot = torch.eye(2)
        ida_tran = torch.zeros(2)
        # adjust image
        img_cv = np.array(img)
        img_cv = cv2.resize(img_cv, resize_dims)
        img = Image.fromarray(img_cv)
        img = img.crop(crop)
        
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)

        # post-homography transformation
        ida_rot *= resize
        ida_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            ida_rot = A.matmul(ida_rot)
            ida_tran = A.matmul(ida_tran) + b
        A = self._get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        ida_rot = A.matmul(ida_rot)
        ida_tran = A.matmul(ida_tran) + b
        ida_mat = torch.eye(3)
        ida_mat[:2, :2] = ida_rot
        ida_mat[:2, 2] = ida_tran
        return img, ida_mat

    def _sample_augmentation(self):
        H, W = self.data_aug_conf["H"], self.data_aug_conf["W"]
        fH, fW = self.data_aug_conf["final_dim"]
        if self.training:
            resize = np.random.uniform(*self.data_aug_conf["resize_lim"])
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            if self.crop_from_bottom:
                crop_h = int((1 - np.random.uniform(*self.data_aug_conf["bot_pct_lim"])) * newH) - fH
            else:
                crop_h = 0
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            if self.data_aug_conf["rand_flip"] and np.random.choice([0, 1]):
                flip = True
            rotate = np.random.uniform(*self.data_aug_conf["rot_lim"])
        else:
            # resize = max(fH / H, fW / W)
            resize = 0.5
            # resize = (self.data_aug_conf["resize_lim"][0]+self.data_aug_conf["resize_lim"][1])*0.5
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.data_aug_conf["bot_pct_lim"])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            # print('crop size: ', crop)
            flip = False
            rotate = 0
        return resize, resize_dims, crop, flip, rotate


@TRANSFORMS.register_module()
class BevLane_1_ResizeCropFlipImage(ResizeCropFlipImage):

    def _sample_augmentation(self):
        H, W = self.data_aug_conf["H"], self.data_aug_conf["W"]
        fH, fW = self.data_aug_conf["final_dim"]
        if self.training:
            resize = np.random.uniform(*self.data_aug_conf["resize_lim"])
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = []
            for crop_h in [0, newH-fH]:
                crop.append((crop_w, crop_h, crop_w + fW, crop_h + fH))
            flip = False
            if self.data_aug_conf["rand_flip"] and np.random.choice([0, 1]):
                flip = True
            rotate = np.random.uniform(*self.data_aug_conf["rot_lim"])
        else:
            resize = 0.5
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_w = int(max(0, newW - fW) / 2)
            crop = []
            for crop_h in [0, newH-fH]:
                crop.append((crop_w, crop_h, crop_w + fW, crop_h + fH))
            flip = False
            rotate = 0
        return resize, resize_dims, crop, flip, rotate

    def __call__(self, results):
        # if 'is_debug' in results and results['is_debug']:
        #     for i, (img, lidar2img) in enumerate(zip(results['img'], results['lidar2img'])):
        #         save_img_bevlane(results['gt_bboxes_3d_lane'], img, lidar2img.numpy(), 
        #             f'BevLane_1_ResizeCropFlipImage-before-{i}', max_distance=120)

        imgs = results["img"]
        N = len(imgs)
        new_imgs = []
        resize, resize_dims, crop, flip, rotate = self._sample_augmentation()
        for i in range(N):
            img = Image.fromarray(np.uint8(imgs[i]))
            img, ida_mat = self._img_transform_cv(
                img,
                resize=resize,
                resize_dims=resize_dims,
                crop=crop[i],
                flip=flip,
                rotate=rotate,
            )
            new_imgs.append(np.array(img).astype(np.float32))
            results['cam2img'][i][:3, :3] = ida_mat @ results['cam2img'][i][:3, :3]

        # cv2.imwrite('/root/huangbin/workspace/dl_framework-latest-hb/data/bevlane/data/20230608_debug_single_dvpp/crop_pth/1678186420.566667/0.jpg', new_imgs[0].astype(np.uint8))
        # cv2.imwrite('/root/huangbin/workspace/dl_framework-latest-hb/data/bevlane/data/20230608_debug_single_dvpp/crop_pth/1678186420.566667/1.jpg', new_imgs[1].astype(np.uint8))
        # crop_img_0 = cv2.imread('/root/huangbin/workspace/dl_framework-latest-hb/data/bevlane/data/20230608_debug_single_dvpp/crop/1678186420.566667/precprocess_fisheye_front_1678186420.566667_0.png')
        # crop_img_1 = cv2.imread('/root/huangbin/workspace/dl_framework-latest-hb/data/bevlane/data/20230608_debug_single_dvpp/crop/1678186420.566667/precprocess_front_1678186420.566667_1.png')
        # new_imgs = [crop_img_0.astype(np.float32), crop_img_1.astype(np.float32)]
        results["img"] = new_imgs
        results['lidar2img'] = []
        for i in range(len(results['lidar2cam'])):
            temp = results['cam2img'][i] @ results['lidar2cam'][i]
            temp = np.float32(temp)
            temp = torch.from_numpy(temp)
            results['lidar2img'].append(temp)

        results['lidar2img'] = torch.stack(results['lidar2img'])
        results['cam2img'] = [torch.from_numpy(results['cam2img'][i]) for i in range(len(results['cam2img']))]
        results['cam2img'] = torch.stack(results['cam2img'])
        if self.lidar2cam_to_tensor:
            results['lidar2cam'] = [torch.from_numpy(results['lidar2cam'][i]) for i in range(len(results['lidar2cam']))]
            results['lidar2cam'] = torch.stack(results['lidar2cam'])
        if self.shape_is_int:
            results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).int()]) for img in results['img']]
        else:
            results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).float()]) for img in results['img']]
        results['pad_shape'] = [img.shape for img in results["img"]]

        # if 'is_debug' in results and results['is_debug']:
        #     for i, (img, lidar2img) in enumerate(zip(results['img'], results['lidar2img'])):
        #         save_img_bevlane(results['gt_bboxes_3d_lane'], img, lidar2img.numpy(), 
        #             f'BevLane_1_ResizeCropFlipImage-after-{i}', max_distance=120)

        return results


@TRANSFORMS.register_module()
class GlobalRotScaleTransImage(object):
    """Random resize, Crop and flip the image
    Args:
        size (tuple, optional): Fixed padding size.
    """

    def __init__(
        self,
        rot_range=[-0.3925, 0.3925],
        scale_ratio_range=[0.95, 1.05],
        translation_std=[0, 0, 0],
        reverse_angle=False,
        training=True,
    ):

        self.rot_range = rot_range
        self.scale_ratio_range = scale_ratio_range
        self.translation_std = translation_std

        self.reverse_angle = reverse_angle
        self.training = training

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        # random rotate
        rot_angle = np.random.uniform(*self.rot_range)

        self.rotate_bev_along_z(results, rot_angle)
        if self.reverse_angle:
            rot_angle *= -1
        results["gt_bboxes_3d"].rotate(
            np.array(rot_angle)
        )  

        # random scale
        scale_ratio = np.random.uniform(*self.scale_ratio_range)
        self.scale_xyz(results, scale_ratio)
        results["gt_bboxes_3d"].scale(scale_ratio)

        # TODO: support translation

        return results

    def rotate_bev_along_z(self, results, angle):
        rot_cos = torch.cos(torch.tensor(angle))
        rot_sin = torch.sin(torch.tensor(angle))

        rot_mat = torch.tensor([[rot_cos, -rot_sin, 0, 0], [rot_sin, rot_cos, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        rot_mat_inv = torch.inverse(rot_mat)

        num_view = len(results["lidar2img"])
        for view in range(num_view):
            results["lidar2img"][view] = results["lidar2img"][view].float() @ rot_mat_inv
        return

    def scale_xyz(self, results, scale_ratio):
        rot_mat = torch.tensor(
            [
                [scale_ratio, 0, 0, 0],
                [0, scale_ratio, 0, 0],
                [0, 0, scale_ratio, 0],
                [0, 0, 0, 1],
            ]
        )

        rot_mat_inv = torch.inverse(rot_mat)

        num_view = len(results["lidar2img"])
        for view in range(num_view):
            results["lidar2img"][view] = results["lidar2img"][view].float() @ rot_mat_inv
        return

@TRANSFORMS.register_module()
class BevLane_1_GlobalRotScaleTransImage(GlobalRotScaleTransImage):

    def scale_xyz(self, results, scale_ratio):
        rot_mat = torch.tensor(
            [
                [scale_ratio, 0, 0, 0],
                [0, scale_ratio, 0, 0],
                [0, 0, scale_ratio, 0],
                [0, 0, 0, 1],
            ]
        )

        rot_mat_inv = torch.inverse(rot_mat)

        num_view = len(results["lidar2img"])
        for view in range(num_view):
            results["lidar2img"][view] = results["lidar2img"][view].float() @ rot_mat_inv
        results["gt_bboxes_3d_lane"] = [gt_bbox_3d * scale_ratio for gt_bbox_3d in results["gt_bboxes_3d_lane"]]
        return results

    def rotate_bev_along_z(self, results, angle):
        rot_cos = torch.cos(torch.tensor(angle))
        rot_sin = torch.sin(torch.tensor(angle))

        rot_mat = torch.tensor([[rot_cos, -rot_sin, 0, 0], [rot_sin, rot_cos, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        rot_mat_inv = torch.inverse(rot_mat)

        num_view = len(results["lidar2img"])
        for view in range(num_view):
            results["lidar2img"][view] = results["lidar2img"][view].float() @ rot_mat_inv
        if len(results["gt_bboxes_3d_lane"][0].shape) == 1:
            results["gt_bboxes_3d_lane"] = [(box.reshape(-1, 3) @ rot_mat_inv[:3, :3].numpy()).reshape(-1) for box in results["gt_bboxes_3d_lane"]]
        elif results["gt_bboxes_3d_lane"][0].shape[1] == 3:
            results["gt_bboxes_3d_lane"] = [box @ rot_mat_inv[:3, :3].numpy() for box in results["gt_bboxes_3d_lane"]]
        elif results["gt_bboxes_3d_lane"][0].shape[1] == 2:
            results["gt_bboxes_3d_lane"] = [(np.hstack(
                [box, np.zeros([box.shape[0], 1])]) @ rot_mat_inv[:3, :3].numpy())[:, :2] for box in results["gt_bboxes_3d_lane"]]
        else:
            raise NotImplementedError
        return results

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        if 'is_debug' in results and results['is_debug']:
            for i, (img, lidar2img) in enumerate(zip(results['img'], results['lidar2img'])):
                save_img_bevlane(results['gt_bboxes_3d_lane'], img, lidar2img.numpy(), 
                    f'BevLane_1_GlobalRotScaleTransImage-before-{i}', max_distance=120)

        # random rotate
        rot_angle = np.random.uniform(*self.rot_range)
        results = self.rotate_bev_along_z(results, rot_angle)

        # random scale
        scale_ratio = np.random.uniform(*self.scale_ratio_range)
        results = self.scale_xyz(results, scale_ratio)

        # TODO: support translation

        if 'is_debug' in results and results['is_debug']:
            for i, (img, lidar2img) in enumerate(zip(results['img'], results['lidar2img'])):
                save_img_bevlane(results['gt_bboxes_3d_lane'], img, lidar2img.numpy(), 
                    f'BevLane_1_GlobalRotScaleTransImage-after-{i}', max_distance=120)

        return results

@TRANSFORMS.register_module()
class ScaleDistanceRandom(object):
    """Random resize, Crop and flip the image
    Args:
        size (tuple, optional): Fixed padding size.
    """
    def __init__(
        self,
        scale_ratio_range=[1.0, 2.0],
        training=True,
    ):
        if training:
            self.scale_ratio_range=scale_ratio_range
        else:
            self.scale_ratio_range=[1.0,1.0]
        
    def __call__(self,results):
        # random scale
        scale_ratio = np.random.uniform(*self.scale_ratio_range)
        scale_ratio = 1.0
        self.scale_dist_bbox(results, scale_ratio)
        self.scale_focal(results, scale_ratio)
        # save_img_mono3d(results, 'ScaleDistanceRandom')
        return results
        
    def scale_dist_bbox(self, input_dict, scale_ratio):
        box3d = input_dict["gt_bboxes_3d"] #
        # box3d corners convert to camera frame
        # camera frame scale dist
        # convert camera frame  to lidar frame
        points_3d = box3d.gravity_center # (N,3)

        ones = np.ones((points_3d.shape[0],1))
        points_3d_cam = np.matmul(input_dict['lidar2cam'][0], np.concatenate((points_3d,ones),axis=1).T).T
        points_3d_cam[:,2] *= scale_ratio
        # box3d.center[:,0] *= scale_ratio #[59,3]
        lidar2cam = input_dict['lidar2cam'][0]
        cam2lidar_r = np.linalg.inv(lidar2cam[:3,:3])
        cam2lidar_t = (-cam2lidar_r @ lidar2cam[:3,3].T)
        cam2lidar = np.eye(4)
        cam2lidar[:3,:3] = cam2lidar_r
        cam2lidar[:3,3] = cam2lidar_t
        points_3d = np.matmul(cam2lidar, points_3d_cam.T).T
        points_3d = points_3d[:,:3] # (N,3)
        new_box = torch.cat((torch.tensor(points_3d),box3d.dims,box3d.yaw.unsqueeze(1),torch.zeros((points_3d.shape[0],2))),1)
        new_box = LiDARInstance3DBoxes(new_box,box_dim=new_box.shape[-1], origin=(0.5, 0.5, 0.5))
        input_dict["gt_bboxes_3d"] = new_box
    
    def scale_focal(self, input_dict, scale_ratio):
        # lidar2cam: torch (N,4,4)
        for v in range(len(input_dict['lidar2cam'])):
            lidar2cam = input_dict['lidar2cam'][v]
            cam_intrinsic = input_dict['cam_intrinsic'][v]
            
            cam_intrinsic[0,0] *= scale_ratio
            cam_intrinsic[1,1] *= scale_ratio
            if isinstance(lidar2cam, np.ndarray):
                lidar2img = cam_intrinsic.numpy() @ lidar2cam
            else:
                lidar2img = torch.matmul(cam_intrinsic, lidar2cam)
            input_dict['cam_intrinsic'][v] = cam_intrinsic
            input_dict['lidar2img'][v] = torch.tensor(lidar2img)

@TRANSFORMS.register_module(force=True)
class ResizeMultiViewImages(object):
    """Resize mulit-view images and change intrinsics
    If set `change_intrinsics=True`, key 'cam_intrinsics' and 'ego2img' will be changed

    Args:
        size (tuple, optional): resize target size, (h, w).
        change_intrinsics (bool): whether to update intrinsics.
    """
    def __init__(self, size, change_intrinsics=True):
        self.size = size
        self.change_intrinsics = change_intrinsics

    def __call__(self, results:dict):

        new_imgs, post_intrinsics, lidar2imgs = [], [], []

        for img,  cam_intrinsic, lidar2img in zip(results['img'], \
                results['cam_intrinsic'], results['lidar2img']):
            tmp, scaleW, scaleH = mmcv.imresize(img,
                                                # NOTE: mmcv.imresize expect (w, h) shape
                                                (self.size[1], self.size[0]),
                                                return_scale=True)
            new_imgs.append(tmp)

            rot_resize_matrix = np.array([
                [scaleW, 0,      0,    0],
                [0,      scaleH, 0,    0],
                [0,      0,      1,    0],
                [0,      0,      0,    1]], dtype=np.float32)
            cam_intrinsic[:3,:3] = rot_resize_matrix[:3,:3] @ cam_intrinsic[:3,:3]
            cam_intrinsic = torch.from_numpy(cam_intrinsic)
            lidar2img = torch.from_numpy(rot_resize_matrix) @ lidar2img
             
            post_intrinsics.append(cam_intrinsic)
            lidar2imgs.append(lidar2img)

        results['img'] = new_imgs
        results['img_shape'] = [img.shape for img in new_imgs]
        results['pad_shape'] = [img.shape for img in new_imgs]
        if self.change_intrinsics:
            results.update({
                'cam_intrinsic': torch.stack(post_intrinsics),
                'lidar2img': torch.stack(lidar2imgs),
            })

        return results
    
    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'change_intrinsics={self.change_intrinsics})'

        return repr_str

@TRANSFORMS.register_module(force=True)
class PadMultiViewImagesIntrinsicFix(object):
    """Pad multi-view images and change intrinsics
    There are two padding modes: (1) pad to a fixed size and (2) pad to the
    minimum size that is divisible by some number.
    Added keys are "pad_shape", "pad_fixed_size", "pad_size_divisor",
    If set `change_intrinsics=True`, key 'cam_intrinsics' and 'ego2img' will be changed.

    Args:
        size (tuple, optional): Fixed padding size, (h, w).
        size_divisor (int, optional): The divisor of padded size.
        pad_val (float, optional): Padding value, 0 by default.
        change_intrinsics (bool): whether to update intrinsics.
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0, change_intrinsics=False):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        # only one of size and size_divisor should be valid
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

        self.change_intrinsics = change_intrinsics

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        original_shape = [img.shape for img in results['img']]

        if self.size is not None:
            padded_img = [mmcv.impad(
                img, shape=self.size, pad_val=self.pad_val) for img in results['img']]
        elif self.size_divisor is not None:
            padded_img = [mmcv.impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in results['img']]
        results['img'] = padded_img
        
        if self.change_intrinsics:
            post_intrinsics, post_ego2imgs = [], []
            for img, oshape, cam_intrinsic, lidar2img in zip(results['img'], \
                    original_shape, results['cam_intrinsic'], results['lidar2img']):
                scaleW = img.shape[1] / oshape[1]
                scaleH = img.shape[0] / oshape[0]
                if isinstance(cam_intrinsic, np.ndarray):
                    cam_intrinsic = torch.from_numpy(cam_intrinsic)
                if isinstance(lidar2img, np.ndarray):
                    lidar2img = torch.from_numpy(lidar2img)
                rot_resize_matrix = cam_intrinsic.new_tensor([ 
                                        [scaleW, 0,      0,    0],
                                        [0,      scaleH, 0,    0],
                                        [0,      0,      1,    0],
                                        [0,      0,      0,    1]])
                cam_intrinsic[:3, :3] = rot_resize_matrix[:3, :3] @ cam_intrinsic[:3,:3]
                post_ego2img = rot_resize_matrix @ lidar2img
                post_intrinsics.append(cam_intrinsic)
                post_ego2imgs.append(post_ego2img)
        
            results.update({
                'cam_intrinsic': torch.stack(post_intrinsics),
                'lidar2img': torch.stack(post_ego2imgs),
            })

        results['ori_shape'] = [img.shape for img in results['img']]
        # int64 to int32
        results['img_shape'] = [tuple([torch.Tensor(list(img.shape)).int()]) for img in padded_img]        
        results['pad_shape'] = [img.shape for img in padded_img]
        results['pad_fixed_size'] = self.size
        results['pad_size_divisor'] = self.size_divisor
        results['img_fixed_size'] = self.size
        results['img_size_divisor'] = self.size_divisor

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        repr_str += f'change_intrinsics={self.change_intrinsics})'

        return repr_str

@TRANSFORMS.register_module()
class ResizeFrontView:

    def __init__(self):
        pass

    def __call__(self, results):
        assert 'ring_front_center' in results['img_paths'][0], \
            'the first image should be the front view'

        #image
        front_view = results['img'][0]
        h, w, _ = front_view.shape
        resiezed_front_view, w_scale, h_scale = mmcv.imresize(
            front_view,
            (h, w),
            return_scale=True,
        )
        results['img'][0] = resiezed_front_view
        results['img_shape'][0] = resiezed_front_view.shape

        # gt
        scale_factor = np.array(
            [w_scale, h_scale, w_scale, h_scale],
            dtype=np.float32,
        )
        results['scale_factor'] = scale_factor
        if 'gt_te' in results:
            results['gt_te'] = results['gt_te'] * results['scale_factor']

        # intrinsic
        lidar2cam_r = results['rots'][0]
        lidar2cam_t = (-results['trans'][0]) @ lidar2cam_r.T
        lidar2cam_rt = np.eye(4)
        lidar2cam_rt[:3, :3] = lidar2cam_r.T
        lidar2cam_rt[3, :3] = -lidar2cam_t

        intrinsic = results['cam2imgs'][0]
        viewpad = np.eye(4, dtype=np.float32)
        viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic

        cam_s = np.eye(4, dtype=np.float32)
        cam_s[0, 0] *= w_scale
        cam_s[1, 1] *= h_scale

        viewpad = cam_s @ viewpad 
        intrinsic = viewpad[:intrinsic.shape[0], :intrinsic.shape[1]]
        lidar2img_rt = (viewpad @ lidar2cam_rt.T)

        results['cam_intrinsic'][0] = viewpad
        results['lidar2img'][0] = lidar2img_rt
        results['cam2imgs'][0] = intrinsic

        return results

@TRANSFORMS.register_module()
class CustomParameterizeLane:

    def __init__(self, method, method_para):
        method_list = ['bezier', 'polygon', 'bezier_Direction_attribute', 'bezier_Endpointfixed']
        self.method = method
        if not self.method in method_list:
            raise Exception("Not implemented!")
        self.method_para = method_para

    def __call__(self, results):
        centerlines = results['gt_lc']
        para_centerlines = getattr(self, self.method)(centerlines, **self.method_para)
        results['gt_lc'] = para_centerlines
        return results

    def comb(self, n, k):
        return factorial(n) // (factorial(k) * factorial(n - k))

    def fit_bezier(self, points, n_control):
        n_points = len(points)
        A = np.zeros((n_points, n_control))
        t = np.arange(n_points) / (n_points - 1)
        for i in range(n_points):
            for j in range(n_control):
                A[i, j] = self.comb(n_control - 1, j) * np.power(1 - t[i], n_control - 1 - j) * np.power(t[i], j)
        conts = np.linalg.lstsq(A, points, rcond=None)
        return conts

    def fit_bezier_Endpointfixed(self, points, n_control):
        n_points = len(points)
        A = np.zeros((n_points, n_control))
        t = np.arange(n_points) / (n_points - 1)
        for i in range(n_points):
            for j in range(n_control):
                A[i, j] = self.comb(n_control - 1, j) * np.power(1 - t[i], n_control - 1 - j) * np.power(t[i], j)
        A_BE = A[1:-1, 1:-1]
        _points = points[1:-1]
        _points = _points - A[1:-1, 0].reshape(-1, 1) @ points[0].reshape(1, -1) - A[1:-1, -1].reshape(-1, 1) @ points[-1].reshape(1, -1)

        conts = np.linalg.lstsq(A_BE, _points, rcond=None)

        control_points = np.zeros((n_control, points.shape[1]))
        control_points[0] = points[0]
        control_points[-1] = points[-1]
        control_points[1:-1] = conts[0]

        return control_points

    def bezier(self, input_data, n_control=2):

        coeffs_list = []
        for idx, centerline in enumerate(input_data):
            sorted_x = np.array(centerline[:, 1])
            sorted_y = np.array(centerline[:, 0])
            points = np.array(list(zip(sorted_x, sorted_y)))
            res = self.fit_bezier(points, n_control)[0]
            start_res = res[0]
            end_res = res[-1]
            first_diff = (np.sum(np.square(start_res - points[0]))) + (np.sum(np.square(end_res - points[-1])))
            second_diff = (np.sum(np.square(start_res - points[-1]))) + (np.sum(np.square(end_res - points[0])))

            if first_diff <= second_diff:
                fin_res = res
            else:
                fin_res = np.zeros_like(res)
                for m in range(len(res)):
                    fin_res[len(res) - m - 1] = res[m]

            fin_res = np.clip(fin_res, 0, 1)
            coeffs_list.append(np.reshape(np.float32(fin_res), (-1)))

        return np.array(coeffs_list)

    def bezier_Direction_attribute(self, input_data, n_control=3):
        coeffs_list = []
        for idx, centerline in enumerate(input_data):
            centerline[:, 1] = centerline[:, 1]
            centerline[:, 0] = centerline[:, 0]
            sorted_x = np.array(centerline[:, 1])
            sorted_y = np.array(centerline[:, 0])
            points = np.array(list(zip(sorted_x, sorted_y)))
            res = self.fit_bezier(points, n_control)[0]
            fin_res = np.clip(res, 0, 1)
            start_res = res[0]
            end_res = res[-1]
            first_diff = (np.sum(np.square(start_res - points[0]))) + (np.sum(np.square(end_res - points[-1])))
            second_diff = (np.sum(np.square(start_res - points[-1]))) + (np.sum(np.square(end_res - points[0])))
            if first_diff <= second_diff:
                da = 0
            else:
                da = 1
            fin_res = np.append(fin_res, da)
            coeffs_list.append(np.reshape(np.float32(fin_res), (-1)))
        return np.array(coeffs_list)

    def bezier_Endpointfixed(self, input_data, n_control=2):
        coeffs_list = []
        for idx, centerline in enumerate(input_data):
            res = self.fit_bezier_Endpointfixed(centerline, n_control)
            coeffs = res.flatten()
            coeffs_list.append(coeffs)
        return np.array(coeffs_list, dtype=np.float32)

    def polygon(self, input_data, key_rep='Bounding Box'):
        keypoints = []
        for idx, centerline in enumerate(input_data):
            centerline[:, 1] = centerline[:, 1]
            centerline[:, 0] = centerline[:, 0]
            sorted_x = np.array(centerline[:, 1])
            sorted_y = np.array(centerline[:, 0])
            points = np.array(list(zip(sorted_x, sorted_y)))
            if key_rep not in ['Bounding Box', 'SME', 'Extreme Points']:
                raise Exception(f"{key_rep} not existed!")
            elif key_rep == 'Bounding Box':
                res = np.array(
                    [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]).reshape((2, 2))
                keypoints.append(np.reshape(np.float32(res), (-1)))
            elif key_rep == 'SME':
                res = np.array([points[0], points[-1], points[int(len(points) / 2)]])
                keypoints.append(np.reshape(np.float32(res), (-1)))
            else:
                min_x = np.min([points[:, 0] for p in points])
                ind_left = np.where(points[:, 0] == min_x)
                max_x = np.max([points[:, 0] for p in points])
                ind_right = np.where(points[:, 0] == max_x)
                max_y = np.max([points[:, 1] for p in points])
                ind_top = np.where(points[:, 1] == max_y)
                min_y = np.min([points[:, 1] for p in points])
                ind_botton = np.where(points[:, 1] == min_y)
                res = np.array(
                    [points[ind_left[0][0]], points[ind_right[0][0]], points[ind_top[0][0]], points[ind_botton[0][0]]])
                keypoints.append(np.reshape(np.float32(res), (-1)))
        return np.array(keypoints)

@TRANSFORMS.register_module()
class CustomPadMultiViewImage:

    def __init__(self, size_divisor=None, pad_val=0):
        self.size_divisor = size_divisor
        self.pad_val = pad_val

    def __call__(self, results):
        max_h = max([img.shape[0] for img in results['img']])
        max_w = max([img.shape[1] for img in results['img']])
        padded_img = [mmcv.impad(img, shape=(max_h, max_w), pad_val=self.pad_val) for img in results['img']]
        if self.size_divisor is not None:
            padded_img = [mmcv.impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in padded_img]
        
        results['img'] = padded_img
        results['pad_shape'] = [img.shape for img in padded_img]
        results['pad_fixed_size'] = None
        results['pad_size_divisor'] = self.size_divisor

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str

@TRANSFORMS.register_module()
class MultitaskBEVFusionGlobalRotScaleTrans(BEVFusionGlobalRotScaleTrans):
    def transform(self, input_dict: dict) -> dict:
        if input_dict.get('task') != 'object':
            return input_dict
        return super().transform(input_dict)

@TRANSFORMS.register_module()       
class MultitaskBEVFusionGlobalRotScaleTransWithLane(BEVFusionGlobalRotScaleTransWithLane):
    def transform(self, input_dict: dict) -> dict:
        if input_dict.get('task') != 'lane':
            return input_dict
        return super().transform(input_dict)


@TRANSFORMS.register_module()
class MultitaskBEVFusionRandomFlip3D(BaseTransform):
    """Compared with `RandomFlip3D`, this class directly records the lidar
    augmentation matrix in the `data`."""

    def transform(self, data: dict):
        if data.get('task') not in ['object']:
            return data
        
        flip_horizontal = np.random.choice([0, 1])

        rotation = np.eye(3)
        if flip_horizontal:
            rotation = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]]) @ rotation
            if 'points' in data:
                data['points'].flip('horizontal')
            if 'gt_bboxes_3d' in data:
                data['gt_bboxes_3d'].flip('horizontal')
            # if 'pts_semantic_mask' in data and data['pts_semantic_mask'] is not None:
            #     data['pts_semantic_mask'] = data['pts_semantic_mask'][:, ::-1].copy()

        if 'lidar_aug_matrix' not in data:
            data['lidar_aug_matrix'] = np.eye(4)
        data['lidar_aug_matrix'][:3, :] = rotation @ data['lidar_aug_matrix'][:3, :]
        return data
    
@TRANSFORMS.register_module()
class MultitaskPhotoMetricDistortion(Bevlane_1_PhotoMetricDistortionMultiViewImage):
    def __call__(self, results):
        return super().__call__(results)