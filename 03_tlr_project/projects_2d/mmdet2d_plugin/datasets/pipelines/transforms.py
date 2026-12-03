# Copyright (c) HozonAuto. All rights reserved.
import numpy as np
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import Resize
import math
import mmcv
import random
import cv2
try:
    from imagecorruptions import corrupt
except ImportError:
    corrupt = None
# from mmdet.core import  find_inside_bboxes
@PIPELINES.register_module()
class HozonCrop:
    def __init__(self,
                 crop_size,
                 crop_type='absolute',
                 allow_negative_crop=False,
                 recompute_bbox=False,
                 bbox_clip_border=True,
                 filter_infos=['gt_labels',]):
        if crop_type not in [
                'relative_range', 'relative', 'absolute', 'absolute_range'
        ]:
            raise ValueError(f'Invalid crop_type {crop_type}.')
        self.crop_size = crop_size
        self.crop_type = crop_type
        self.allow_negative_crop = allow_negative_crop
        self.bbox_clip_border = bbox_clip_border
        self.recompute_bbox = recompute_bbox
        self.filter_infos = filter_infos
        
    def check_box_edge(self, coord, edge_thres, edge_max):
        return (coord < edge_thres) | ((edge_max - coord) < edge_thres)
    
    def check_box_valid(self, bboxes, img_shape):
        edge_index = self.check_box_edge(bboxes[:, 0], 2, img_shape[1]) | self.check_box_edge(bboxes[:, 1], 2, img_shape[0]) | \
                    self.check_box_edge(bboxes[:, 2], 2, img_shape[1]) | self.check_box_edge(bboxes[:, 3], 2, img_shape[0])
        min_size_index = min((bboxes[:, 2] - bboxes[:, 0]) ,(bboxes[:, 3] - bboxes[:, 1])) > 20
        return (not edge_index) | (edge_index & min_size_index)
        
    def _crop_data(self, results, crop_size, allow_negative_crop):
        for key in results.get('img_fields', ['img']):
            if 'camera-71' in results['img_info']['filename']:
                crop_size = crop_size[0]
            else:
                crop_size = crop_size[1]
            img = results[key]
            h_top_offset = max(crop_size[0] - 0, 0)
            w_left_offset = max(crop_size[2] - 0, 0)
            h_bottom_offset = max(img.shape[0] - crop_size[1], 0)
            w_right_offset = max(img.shape[1] - crop_size[3], 0)
            # crop the image
            img = img[crop_size[0]:crop_size[1], crop_size[2]:crop_size[3], ...]
            img_shape = img.shape
            results[key] = img
        results['img_shape'] = img_shape
        results['pad_shape'] = img_shape
        bbox_offset = np.array([w_left_offset, h_top_offset, w_left_offset, h_top_offset],
                                   dtype=np.float32)
        results['bbox_offset'] = bbox_offset
        results['crop_size'] = crop_size
        # crop bboxes accordingly and clip to the image boundary
        if len(results.get('gt_bboxes', [])) == 0:
            return results

        for key in results.get('bbox_fields', []):
            # e.g. gt_bboxes and gt_bboxes_ignore
            old_boxes = results[key]
            old_area = (old_boxes[:, 2]- old_boxes[:, 0]) * (old_boxes[:, 3] - old_boxes[:, 1])
            bboxes = results[key] - bbox_offset
            if self.bbox_clip_border:
                bboxes[:, 0::2] = np.clip(bboxes[:, 0::2], 0, img_shape[1]-1)
                bboxes[:, 1::2] = np.clip(bboxes[:, 1::2], 0, img_shape[0]-1)
            valid_inds  = (bboxes[:, 2]- bboxes[:, 0]) > 1 & (
                (bboxes[:, 3] - bboxes[:, 1])>1)
            new_area = (bboxes[:, 2]- bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
            valid_inds = valid_inds & (new_area > (0.25*old_area))
                
            # If the crop does not contain any gt-bbox area and
            # allow_negative_crop is False, skip this image.
            if (key == 'gt_bboxes' and not valid_inds.any()
                    and not allow_negative_crop):
                return None

            results[key] = bboxes[valid_inds, :]
            results['gt_labels'] = results['gt_labels'].reshape(-1,1)
            for filter_info in self.filter_infos:
                results[filter_info] = results[filter_info][valid_inds, :]
            results['gt_labels'] = results['gt_labels'].reshape(-1)

        return results
    
    def __call__(self, results):
        results = self._crop_data(results, self.crop_size, self.allow_negative_crop)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(crop_size={self.crop_size}, '
        repr_str += f'crop_type={self.crop_type}, '
        repr_str += f'allow_negative_crop={self.allow_negative_crop}, '
        repr_str += f'bbox_clip_border={self.bbox_clip_border})'
        return repr_str


@PIPELINES.register_module()
class HozonElementResize(Resize):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
   
    def _resize_corners(self, results):
        """Resize corners with ``results['scale_factor']``."""
        img_shape = results['img_shape'] #h,w,c
        w_scale = results['scale_factor'][0]
        h_scale = results['scale_factor'][1]
        # 处理 cir_tri_rec_bum 数据
        gt_ctrb_corners = results.get('gt_ctrb_corners', None)
        if gt_ctrb_corners is not None:
            b, corner_num = gt_ctrb_corners.shape
            corner_scale_factor = np.tile([w_scale,h_scale] , (corner_num // 2))
            if gt_ctrb_corners is not None:
                if isinstance(corner_scale_factor, float):
                    gt_ctrb_corners = gt_ctrb_corners * corner_scale_factor
                else:
                    gt_ctrb_corners = gt_ctrb_corners * corner_scale_factor

                gt_ctrb_corners[:, 0::2] = np.clip(gt_ctrb_corners[:, 0::2], 0, img_shape[1] - 1)
                gt_ctrb_corners[:, 1::2] = np.clip(gt_ctrb_corners[:, 1::2], 0, img_shape[0] - 1)
                results['gt_ctrb_corners'] = gt_ctrb_corners
        
        # 处理 arrow 数据
        gt_arrow_corners = results.get('gt_arrow_corners', None)
        if gt_arrow_corners is not None:
            b, corner_num = gt_arrow_corners.shape
            corner_scale_factor = np.tile([w_scale,h_scale] , (corner_num // 2))
            if gt_arrow_corners is not None:
                if isinstance(corner_scale_factor, float):
                    gt_arrow_corners = gt_arrow_corners * corner_scale_factor
                else:
                    gt_arrow_corners = gt_arrow_corners * corner_scale_factor

                gt_arrow_corners[:, 0::2] = np.clip(gt_arrow_corners[:, 0::2], 0, img_shape[1] - 1)
                gt_arrow_corners[:, 1::2] = np.clip(gt_arrow_corners[:, 1::2], 0, img_shape[0] - 1)
                results['gt_arrow_corners'] = gt_arrow_corners
        
        # 处理 pole 数据
        gt_pole_corners = results.get('gt_pole_corners', None)
        if gt_pole_corners is not None:
            b, corner_num = gt_pole_corners.shape
            corner_scale_factor = np.tile([w_scale,h_scale] , (corner_num // 2))
            if gt_pole_corners is not None:
                if isinstance(corner_scale_factor, float):
                    gt_pole_corners = gt_pole_corners * corner_scale_factor
                else:
                    gt_pole_corners = gt_pole_corners * corner_scale_factor

                gt_pole_corners[:, 0::2] = np.clip(gt_pole_corners[:, 0::2], 0, img_shape[1] - 1)
                gt_pole_corners[:, 1::2] = np.clip(gt_pole_corners[:, 1::2], 0, img_shape[0] - 1)
                results['gt_pole_corners'] = gt_pole_corners
        
    def __call__(self, results):
        results = super().__call__(results)
        ### resize cir tri rec arrow 角点
        self._resize_corners(results)
        return results


@PIPELINES.register_module()
class HozonPoleResize(Resize):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
   
    def _resize_corners(self, results):
        """Resize corners with ``results['scale_factor']``."""
        img_shape = results['img_shape'] #h,w,c
        w_scale = results['scale_factor'][0]
        h_scale = results['scale_factor'][1]
                
        # 处理 pole 数据
        gt_pole_corners = results.get('gt_pole_corners', None)
        if gt_pole_corners is not None:
            b, corner_num = gt_pole_corners.shape
            corner_scale_factor = np.tile([w_scale,h_scale] , (corner_num // 2))
            if gt_pole_corners is not None:
                if isinstance(corner_scale_factor, float):
                    gt_pole_corners = gt_pole_corners * corner_scale_factor
                else:
                    gt_pole_corners = gt_pole_corners * corner_scale_factor
                gt_pole_corners[:, 0::2] = np.clip(gt_pole_corners[:, 0::2], 0, img_shape[1] - 1)
                gt_pole_corners[:, 1::2] = np.clip(gt_pole_corners[:, 1::2], 0, img_shape[0] - 1)
                results['gt_pole_corners'] = gt_pole_corners
        
    def __call__(self, results):
        results = super().__call__(results)
        ### resize cir tri rec arrow 角点
        self._resize_corners(results)
        return results


@PIPELINES.register_module()
class HozonTsrPoleResize(Resize):
    def __init__(self, prefered_scale=(640, 208), prefered_scale_ratio=0.5, **kwargs):
        super().__init__(**kwargs)
        self.prefered_scale = prefered_scale
        self.prefered_scale_ratio = prefered_scale_ratio
        
    def _random_scale(self, results):    
        super()._random_scale(results)
        if random.uniform(0, 1) < self.prefered_scale_ratio:
            results['scale'] = self.prefered_scale
            
    def __call__(self, results):
        results = super().__call__(results)
        return results

@PIPELINES.register_module()
class HozonIhbcResize(Resize):
    def __init__(self, prefered_scale=(640, 208), prefered_scale_ratio=0.5, **kwargs):
        super().__init__(**kwargs)
        self.prefered_scale = prefered_scale
        self.prefered_scale_ratio = prefered_scale_ratio
        
    def _random_scale(self, results):    
        super()._random_scale(results)
        if random.uniform(0, 1) < self.prefered_scale_ratio:
            results['scale'] = self.prefered_scale
            
    def __call__(self, results):
        results = super().__call__(results)
        return results


@PIPELINES.register_module()
class HozonTsrRandomAffine:
    """Random affine transform data augmentation.

    This operation randomly generates affine transform matrix which including
    rotation, translation, shear and scaling transforms.

    Args:
        max_rotate_degree (float): Maximum degrees of rotation transform.
            Default: 10.
        max_translate_ratio (float): Maximum ratio of translation.
            Default: 0.1.
        scaling_ratio_range (tuple[float]): Min and max ratio of
            scaling transform. Default: (0.5, 1.5).
        max_shear_degree (float): Maximum degrees of shear
            transform. Default: 2.
        border (tuple[int]): Distance from height and width sides of input
            image to adjust output shape. Only used in mosaic dataset.
            Default: (0, 0).
        border_val (tuple[int]): Border padding values of 3 channels.
            Default: (114, 114, 114).
        min_bbox_size (float): Width and height threshold to filter bboxes.
            If the height or width of a box is smaller than this value, it
            will be removed. Default: 2.
        min_area_ratio (float): Threshold of area ratio between
            original bboxes and wrapped bboxes. If smaller than this value,
            the box will be removed. Default: 0.2.
        max_aspect_ratio (float): Aspect ratio of width and height
            threshold to filter bboxes. If max(h/w, w/h) larger than this
            value, the box will be removed.
        bbox_clip_border (bool, optional): Whether to clip the objects outside
            the border of the image. In some dataset like MOT17, the gt bboxes
            are allowed to cross the border of images. Therefore, we don't
            need to clip the gt bboxes in these cases. Defaults to True.
        skip_filter (bool): Whether to skip filtering rules. If it
            is True, the filter rule will not be applied, and the
            `min_bbox_size` and `min_area_ratio` and `max_aspect_ratio`
            is invalid. Default to True.
    """

    def __init__(self,
                    dataugment_ratio,
                    max_rotate_degree=10.0,
                    max_translate_ratio=0.1,
                    scaling_ratio_range=(0.5, 1.5),
                    max_shear_degree=2.0,
                    border=(0, 0),
                    border_val=(114, 114, 114),
                    min_bbox_size=2,
                    min_area_ratio=0.2,
                    max_aspect_ratio=20,
                    bbox_clip_border=True,
                    skip_filter=True):
        assert 0 <= max_translate_ratio <= 1
        assert scaling_ratio_range[0] <= scaling_ratio_range[1]
        assert scaling_ratio_range[0] > 0
        self.max_rotate_degree = max_rotate_degree
        self.max_translate_ratio = max_translate_ratio
        self.scaling_ratio_range = scaling_ratio_range
        self.max_shear_degree = max_shear_degree
        self.border = border
        self.border_val = border_val
        self.min_bbox_size = min_bbox_size
        self.min_area_ratio = min_area_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.bbox_clip_border = bbox_clip_border
        self.skip_filter = skip_filter
        self.dataugment_ratio = dataugment_ratio

    def __call__(self, results):
        if random.uniform(0, 1) > self.dataugment_ratio:
            return results

        img = results['img']
        height = img.shape[0] + self.border[0] * 2
        width = img.shape[1] + self.border[1] * 2

        # Rotation
        rotation_degree = random.uniform(-self.max_rotate_degree,
                                         self.max_rotate_degree)
        rotation_matrix = self._get_rotation_matrix(rotation_degree)

        # Scaling
        scaling_ratio = random.uniform(self.scaling_ratio_range[0],
                                       self.scaling_ratio_range[1])
        scaling_matrix = self._get_scaling_matrix(scaling_ratio)

        # Shear
        x_degree = random.uniform(-self.max_shear_degree,
                                  self.max_shear_degree)
        y_degree = random.uniform(-self.max_shear_degree,
                                  self.max_shear_degree)
        shear_matrix = self._get_shear_matrix(x_degree, y_degree)

        # Translation
        trans_x = random.uniform(-self.max_translate_ratio,
                                 self.max_translate_ratio) * width
        trans_y = random.uniform(-self.max_translate_ratio,
                                 self.max_translate_ratio) * height
        translate_matrix = self._get_translation_matrix(trans_x, trans_y)

        warp_matrix = (
            translate_matrix @ shear_matrix @ rotation_matrix @ scaling_matrix)

        img = cv2.warpPerspective(
            img,
            warp_matrix,
            dsize=(width, height),
            borderValue=self.border_val)
        results['img'] = img
        results['img_shape'] = img.shape

        for key in results.get('bbox_fields', []):
            bboxes = results[key]
            num_bboxes = len(bboxes)
            if num_bboxes:
                # homogeneous coordinates
                xs = bboxes[:, [0, 0, 2, 2]].reshape(num_bboxes * 4)
                ys = bboxes[:, [1, 3, 3, 1]].reshape(num_bboxes * 4)
                ones = np.ones_like(xs)
                points = np.vstack([xs, ys, ones])

                warp_points = warp_matrix @ points
                warp_points = warp_points[:2] / warp_points[2]
                xs = warp_points[0].reshape(num_bboxes, 4)
                ys = warp_points[1].reshape(num_bboxes, 4)

                warp_bboxes = np.vstack(
                    (xs.min(1), ys.min(1), xs.max(1), ys.max(1))).T

                if self.bbox_clip_border:
                    warp_bboxes[:, [0, 2]] = \
                        warp_bboxes[:, [0, 2]].clip(0, width)
                    warp_bboxes[:, [1, 3]] = \
                        warp_bboxes[:, [1, 3]].clip(0, height)

                # remove outside bbox
                valid_index = self.find_inside_bboxes(warp_bboxes, height, width)
                if not self.skip_filter:
                    # filter bboxes
                    filter_index = self.filter_gt_bboxes(
                        bboxes * scaling_ratio, warp_bboxes)
                    valid_index = valid_index & filter_index

                results[key] = warp_bboxes[valid_index]
                if key in ['gt_bboxes']:
                    if 'gt_labels' in results:
                        results['gt_labels'] = results['gt_labels'][
                            valid_index]

                if 'gt_masks' in results:
                    raise NotImplementedError(
                        'RandomAffine only supports bbox.')
        return results

    def find_inside_bboxes(self,bboxes, img_h, img_w):
        """Find bboxes as long as a part of bboxes is inside the image.

        Args:
            bboxes (Tensor): Shape (N, 4).
            img_h (int): Image height.
            img_w (int): Image width.

        Returns:
            Tensor: Index of the remaining bboxes.
        """
        inside_inds = (bboxes[:, 0] < img_w) & (bboxes[:, 2] > 0) \
            & (bboxes[:, 1] < img_h) & (bboxes[:, 3] > 0)
        return inside_inds

    def filter_gt_bboxes(self, origin_bboxes, wrapped_bboxes):
        origin_w = origin_bboxes[:, 2] - origin_bboxes[:, 0]
        origin_h = origin_bboxes[:, 3] - origin_bboxes[:, 1]
        wrapped_w = wrapped_bboxes[:, 2] - wrapped_bboxes[:, 0]
        wrapped_h = wrapped_bboxes[:, 3] - wrapped_bboxes[:, 1]
        aspect_ratio = np.maximum(wrapped_w / (wrapped_h + 1e-16),
                                  wrapped_h / (wrapped_w + 1e-16))

        wh_valid_idx = (wrapped_w > self.min_bbox_size) & \
                       (wrapped_h > self.min_bbox_size)
        area_valid_idx = wrapped_w * wrapped_h / (origin_w * origin_h +
                                                  1e-16) > self.min_area_ratio
        aspect_ratio_valid_idx = aspect_ratio < self.max_aspect_ratio
        return wh_valid_idx & area_valid_idx & aspect_ratio_valid_idx

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(max_rotate_degree={self.max_rotate_degree}, '
        repr_str += f'max_translate_ratio={self.max_translate_ratio}, '
        repr_str += f'scaling_ratio={self.scaling_ratio_range}, '
        repr_str += f'max_shear_degree={self.max_shear_degree}, '
        repr_str += f'border={self.border}, '
        repr_str += f'border_val={self.border_val}, '
        repr_str += f'min_bbox_size={self.min_bbox_size}, '
        repr_str += f'min_area_ratio={self.min_area_ratio}, '
        repr_str += f'max_aspect_ratio={self.max_aspect_ratio}, '
        repr_str += f'skip_filter={self.skip_filter})'
        return repr_str

    @staticmethod
    def _get_rotation_matrix(rotate_degrees):
        radian = math.radians(rotate_degrees)
        rotation_matrix = np.array(
            [[np.cos(radian), -np.sin(radian), 0.],
             [np.sin(radian), np.cos(radian), 0.], [0., 0., 1.]],
            dtype=np.float32)
        return rotation_matrix

    @staticmethod
    def _get_scaling_matrix(scale_ratio):
        scaling_matrix = np.array(
            [[scale_ratio, 0., 0.], [0., scale_ratio, 0.], [0., 0., 1.]],
            dtype=np.float32)
        return scaling_matrix

    @staticmethod
    def _get_share_matrix(scale_ratio):
        scaling_matrix = np.array(
            [[scale_ratio, 0., 0.], [0., scale_ratio, 0.], [0., 0., 1.]],
            dtype=np.float32)
        return scaling_matrix

    @staticmethod
    def _get_shear_matrix(x_shear_degrees, y_shear_degrees):
        x_radian = math.radians(x_shear_degrees)
        y_radian = math.radians(y_shear_degrees)
        shear_matrix = np.array([[1, np.tan(x_radian), 0.],
                                 [np.tan(y_radian), 1, 0.], [0., 0., 1.]],
                                dtype=np.float32)
        return shear_matrix

    @staticmethod
    def _get_translation_matrix(x, y):
        translation_matrix = np.array([[1, 0., x], [0., 1, y], [0., 0., 1.]],
                                      dtype=np.float32)
        return translation_matrix


@PIPELINES.register_module()
class HozonCorrupt:
    """Corruption augmentation.

    Corruption transforms implemented based on
    `imagecorruptions <https://github.com/bethgelab/imagecorruptions>`_.

    Args:
        corruption (str): Corruption name.
        severity (int, optional): The severity of corruption. Default: 1.
    """

    def __init__(self, dataugment_ratio, corruption_name_list, max_severity=1):
        self.corruption_name_list = corruption_name_list
        self.max_severity = max_severity
        self.dataugment_ratio = dataugment_ratio

    def __call__(self, results):
        """Call function to corrupt image.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Result dict with images corrupted.
        """

        if corrupt is None:
            raise RuntimeError('imagecorruptions is not installed')
        if 'img_fields' in results:
            assert results['img_fields'] == ['img'], \
                'Only single img_fields is allowed'
                
        if random.uniform(0, 1) > self.dataugment_ratio:
            return results
        
        max_corrupt = len(self.corruption_name_list)
        rand_value = random.randint(0,max_corrupt-1)
        corruption_name = self.corruption_name_list[rand_value]
        severity = random.randint(1,self.max_severity)
        results['img'] = corrupt(
            results['img'].astype(np.uint8),
            corruption_name=corruption_name,
            severity=severity)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(corruption={self.corruption}, '
        repr_str += f'severity={self.severity})'
        return repr_str

@PIPELINES.register_module()
class HozonE2eTlrResize():
    def __init__(self, img_scale, backend='cv2',
                 interpolation='bilinear',):
        self.img_scale = img_scale
        self.interpolation = interpolation
        self.backend = backend
        
    def __call__(self, results):
        seqimgs = results['ori_imgs']
        T,N,H,W,C = seqimgs.shape
        reshape_seq_imgs = seqimgs.reshape(T*N, H, W, C)
        seq_resize_tmp_imgs = []
        for i in range(T*N):
            resize_img, w_scale, h_scale = mmcv.imresize(
                    reshape_seq_imgs[i],
                    self.img_scale,
                    return_scale=True,
                    interpolation=self.interpolation,
                    backend=self.backend)
            seq_resize_tmp_imgs.append(resize_img)
        
        seq_resize_imgs = np.stack(seq_resize_tmp_imgs, axis=0).reshape(T, N, self.img_scale[1], self.img_scale[0], C)  
        results['imgs'] = seq_resize_imgs

        scale_factor = np.array([w_scale, h_scale, w_scale, h_scale], dtype=np.float32)
        results['img_shape'] = resize_img.shape
        results['scale_factor'] = scale_factor
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(img_scale={self.img_scale},'
        return repr_str


@PIPELINES.register_module()
class HozonE2eTlrNormalize:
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
        self.to_rgb = to_rgb

    def __call__(self, results):
        
        seqimgs = results['imgs']
        T,N,H,W,C = seqimgs.shape
        reshape_seq_imgs = seqimgs.reshape(T*N, H, W, C)
        seq_normal_tmp_imgs = []
        for i in range(T*N):
            normal_img =  mmcv.imnormalize(reshape_seq_imgs[i], self.mean, self.std, self.to_rgb)
            seq_normal_tmp_imgs.append(normal_img)
        seq_normal_imgs = np.stack(seq_normal_tmp_imgs, axis=0).reshape(T, N, H, W, C)  
        results['imgs'] = seq_normal_imgs
        results['img_norm_cfg'] = dict(mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results
  
    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str



@PIPELINES.register_module()
class HozonE2eTlrCrop:
    def __init__(self,
                 crop_size,
                ):
        if len(crop_size[0]) == 2:
            self.crop_mode = 'alone_crop'
        else:
            self.crop_mode = 'unify_crop'
        
        if self.crop_mode == 'alone_crop':
            self.front_crop_size = crop_size[0][0] # h1,h2,w1,w2
            self.fish_front_crop_size = crop_size[0][1] # h1,h2,w1,w2
        else:
            self.crop_size = crop_size[0] # h1,h2,w1,w2
        
    def _crop_data(self, results):
        for key in results.get('img_fields', ['ori_imgs']):
            if self.crop_mode == 'alone_crop':
                imgs = results[key]
                cropped_images = []

                # crop the image
                cropped_images.append(imgs[:, 0, self.front_crop_size[0]:self.front_crop_size[1], self.front_crop_size[2]:self.front_crop_size[3], ...])
                cropped_images.append(imgs[:, 1, self.fish_front_crop_size[0]:self.fish_front_crop_size[1], self.fish_front_crop_size[2]:self.fish_front_crop_size[3], ...])
                imgs = np.stack(cropped_images, axis=1)
                results['crop_imgs'] = imgs
            else:      
                imgs = results[key]
                # crop the image
                imgs = imgs[:, :, self.crop_size[0]:self.crop_size[1], self.crop_size[2]:self.crop_size[3], ...]
                results['crop_imgs'] = imgs
            
        return results
    
    def __call__(self, results):
        results = self._crop_data(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(crop_size={self.crop_size}, '
        return repr_str