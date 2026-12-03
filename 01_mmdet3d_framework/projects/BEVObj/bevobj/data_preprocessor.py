import math
from numbers import Number
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import random
import torch
from mmdet.models import DetDataPreprocessor
from mmdet.models.utils.misc import samplelist_boxtype2tensor
from mmengine.model import stack_batch
from mmengine.utils import is_seq_of
from torch import Tensor
from torch.nn import functional as F

from mmdet3d.models import Det3DDataPreprocessor
from mmdet3d.registry import MODELS
from mmdet3d.structures.det3d_data_sample import SampleList
from mmdet3d.utils import OptConfigType


@MODELS.register_module()
class FailureTrainingDataPreprocessor(Det3DDataPreprocessor):
    def __init__(self,
                 voxel: bool = False,
                 voxel_type: str = 'hard',
                 voxel_layer: OptConfigType = None,
                 batch_first: bool = True,
                 max_voxels: Optional[int] = None,
                 mean: Sequence[Number] = None,
                 std: Sequence[Number] = None,
                 pad_size_divisor: int = 1,
                 pad_value: Union[float, int] = 0,
                 pad_mask: bool = False,
                 mask_pad_value: int = 0,
                 pad_seg: bool = False,
                 seg_pad_value: int = 255,
                 bgr_to_rgb: bool = False,
                 rgb_to_bgr: bool = False,
                 boxtype2tensor: bool = True,
                 non_blocking: bool = False,
                 drop_rate: float = 0.0,
                 lidar_fail_test: bool = False,
                 camera_fail_test: bool = False,
                 batch_augments: Optional[List[dict]] = None) -> None:
        super(FailureTrainingDataPreprocessor, self).__init__(
            mean=mean,
            std=std,
            pad_size_divisor=pad_size_divisor,
            pad_value=pad_value,
            pad_mask=pad_mask,
            mask_pad_value=mask_pad_value,
            pad_seg=pad_seg,
            seg_pad_value=seg_pad_value,
            bgr_to_rgb=bgr_to_rgb,
            rgb_to_bgr=rgb_to_bgr,
            boxtype2tensor=boxtype2tensor,
            non_blocking=non_blocking,
            batch_augments=batch_augments,
            voxel=voxel,
            voxel_type=voxel_type,
            voxel_layer=voxel_layer,
            batch_first=batch_first,
            max_voxels=max_voxels)
        self.drop_rate = drop_rate
        self.lidar_fail_test = lidar_fail_test
        self.camera_fail_test = camera_fail_test

    def simple_process(self, data: dict, training: bool = False) -> dict:
        """Perform normalization, padding and bgr2rgb conversion for img data
        based on ``BaseDataPreprocessor``, and voxelize point cloud if `voxel`
        is set to be True.

        Args:
            data (dict): Data sampled from dataloader.
            training (bool): Whether to enable training time augmentation.
                Defaults to False.

        Returns:
            dict: Data in the same format as the model input.
        """
        if 'img' in data['inputs']:
            batch_pad_shape = self._get_pad_shape(data)

        data = self.collate_data(data)
        inputs, data_samples = data['inputs'], data['data_samples']
        batch_inputs = dict()

        if training:
            # ID in prob_array 0: no failure, 1: lidar failure, 2: camera failure
            prob_array = self.failure_training_prob(len(inputs['points']), self.drop_rate)

        if 'points' in inputs:
            # set failure training for points
            if training:
                for idx, fail_id in enumerate(prob_array):
                    if fail_id == 1:
                        inputs['points'][idx] = torch.zeros_like(inputs['points'][idx])
            else:
                # lidar failuer test
                if self.lidar_fail_test == True:
                    for idx in range(len(inputs['points'])):
                        inputs['points'][idx] = torch.zeros_like(inputs['points'][idx])

            batch_inputs['points'] = inputs['points']

            if self.voxel:
                voxel_dict = self.voxelize(inputs['points'], data_samples)
                batch_inputs['voxels'] = voxel_dict

        if 'imgs' in inputs:
            imgs = inputs['imgs']

            # set failure training for img
            if training:
                fail_mask = (prob_array == 2)
                imgs[fail_mask] = torch.zeros_like(imgs[0])
            else:
                if self.camera_fail_test == True:
                    imgs = torch.zeros_like(imgs)

            if data_samples is not None:
                # NOTE the batched image size information may be useful, e.g.
                # in DETR, this is needed for the construction of masks, which
                # is then used for the transformer_head.
                batch_input_shape = tuple(imgs[0].size()[-2:])
                for data_sample, pad_shape in zip(data_samples,
                                                  batch_pad_shape):
                    data_sample.set_metainfo({
                        'batch_input_shape': batch_input_shape,
                        'pad_shape': pad_shape
                    })

                if self.boxtype2tensor:
                    samplelist_boxtype2tensor(data_samples)
                if self.pad_mask:
                    self.pad_gt_masks(data_samples)
                if self.pad_seg:
                    self.pad_gt_sem_seg(data_samples)

            if training and self.batch_augments is not None:
                for batch_aug in self.batch_augments:
                    imgs, data_samples = batch_aug(imgs, data_samples)
            batch_inputs['imgs'] = imgs

        return {'inputs': batch_inputs, 'data_samples': data_samples}

    def failure_training_prob(self, batch_size: int, prob: float):
        prob_array = []
        for _ in range(batch_size):
            is_failure = random.random() < prob
            if is_failure == True:
                modal_prob = random.random() < 0.5
                if modal_prob:
                    prob_array.append(1)
                else:
                    prob_array.append(2)
            else:
                prob_array.append(0)
        return np.array(prob_array, dtype=np.int32)


