# Copyright (c) OpenMMLab. All rights reserved.
# Copyright (c) 2019 Western Digital Corporation or its affiliates.

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import (ConvModule, bias_init_with_prob, constant_init, is_norm,
                      normal_init)
from mmcv.runner import force_fp32

from mmdet.core import (MlvlPointGenerator, bbox_xyxy_to_cxcywh,
                        build_assigner, build_sampler, multi_apply)

from mmdet.models.builder import HEADS, build_loss
from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
from mmdet.models.dense_heads.dense_test_mixins import BBoxTestMixin
from .Hozon_Base_Dense_Head import HozonBaseDenseHead
import math
from mmcv.ops.nms import batched_nms


@HEADS.register_module()
class TsrYoloHead(HozonBaseDenseHead, BBoxTestMixin):
    """YOLOV3Head Paper link: https://arxiv.org/abs/1804.02767.

    Args:
        num_classes (int): The number of object classes (w/o background)
        in_channels (List[int]): Number of input channels per scale.
        out_channels (List[int]): The number of output channels per scale
            before the final 1x1 layer. Default: (1024, 512, 256).
        anchor_generator (dict): Config dict for anchor generator
        bbox_coder (dict): Config of bounding box coder.
        featmap_strides (List[int]): The stride of each scale.
            Should be in descending order. Default: (32, 16, 8).
        one_hot_smoother (float): Set a non-zero value to enable label-smooth
            Default: 0.
        conv_cfg (dict): Config dict for convolution layer. Default: None.
        norm_cfg (dict): Dictionary to construct and config norm layer.
            Default: dict(type='BN', requires_grad=True)
        act_cfg (dict): Config dict for activation layer.
            Default: dict(type='LeakyReLU', negative_slope=0.1).
        loss_cls (dict): Config of classification loss.
        loss_conf (dict): Config of confidence loss.
        loss_xy (dict): Config of xy coordinate loss.
        loss_wh (dict): Config of wh coordinate loss.
        train_cfg (dict): Training config of YOLOV3 head. Default: None.
        test_cfg (dict): Testing config of YOLOV3 head. Default: None.
        init_cfg (dict or list[dict], optional): Initialization config dict.
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 feat_channels,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='ReLU'), 
                 strides=[8, 16, 32],
                 stacked_convs = 1,
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     reduction='sum',
                     loss_weight=1.0),
                 loss_bbox=dict(
                     type='IoULoss',
                     mode='square',
                     eps=1e-16,
                     reduction='sum',
                     loss_weight=5.0),
                 loss_obj=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     reduction='sum',
                     loss_weight=1.0),
                loss_l1=dict(
                    type='L1Loss',
                    reduction='sum',
                    loss_weight=1.0),
                loss_proh_directions=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0),
                loss_proh_objects=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0),
                loss_limit_speeds=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0),
                train_cfg=None,
                test_cfg=None,
                init_cfg=dict(
                    type='Kaiming',
                    layer='Conv2d',
                    a=math.sqrt(5),
                    distribution='uniform',
                    mode='fan_in',
                    nonlinearity='leaky_relu'),
                task_flag=0,
                task_name='Tsr'
                     ):
        super(TsrYoloHead, self).__init__(init_cfg)
        # Check params

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.strides = strides
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.stacked_convs = stacked_convs
        self.use_l1 = False

        self.task_flag = task_flag
        self.task_name = task_name
        
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.num_levels = len(strides)

        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_obj = build_loss(loss_obj)
        self.loss_l1 = build_loss(loss_l1)
        self.loss_proh_directions = build_loss(loss_proh_directions)
        self.loss_proh_objects = build_loss(loss_proh_objects)
        self.loss_limit_speeds = build_loss(loss_limit_speeds)

        self.prior_generator = MlvlPointGenerator(strides, offset=0)

        if self.train_cfg:
            self.assigner = build_assigner(self.train_cfg.assigner)
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = build_sampler(sampler_cfg, context=self)
        self._init_layers()
    
    
    @property
    def proh_directions_dim(self):
        return 9
    
    @property
    def proh_objects_dim(self):
        return 4

    @property
    def limit_speeds_dim(self):
        return 16

    def _init_layers(self):
        self.multi_level_cls_convs = nn.ModuleList()
        self.multi_level_reg_convs = nn.ModuleList()
        self.multi_level_conv_cls = nn.ModuleList()
        self.multi_level_conv_reg = nn.ModuleList()
        self.multi_level_conv_obj = nn.ModuleList()
        self.multi_level_proh_directions = nn.ModuleList()
        self.multi_level_proh_objects = nn.ModuleList()
        self.multi_level_limit_speeds = nn.ModuleList()

        for _ in self.strides:
            self.multi_level_cls_convs.append(self._build_stacked_convs())
            self.multi_level_reg_convs.append(self._build_stacked_convs())
            conv_cls, conv_reg, conv_obj = self._build_predictor()
            self.multi_level_conv_cls.append(conv_cls)
            self.multi_level_conv_reg.append(conv_reg)
            self.multi_level_conv_obj.append(conv_obj)
            
            self.multi_level_proh_directions.append(self._build_proh_directions_predictor())
            self.multi_level_proh_objects.append(self._build_proh_objects_predictor())
            self.multi_level_limit_speeds.append(self._build_limit_speeds_predictor())


    def _build_stacked_convs(self):
        """Initialize conv layers of a single level head."""
        stacked_convs = []
        for i in range(self.stacked_convs):
            chn = self.in_channels if i == 0 else self.feat_channels
            stacked_convs.append(
                ConvModule(
                    chn,
                    self.feat_channels,
                    3,
                    stride=1,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
        return nn.Sequential(*stacked_convs)

    def _build_predictor(self):
        """Initialize predictor layers of a single level head."""
        conv_cls = nn.Conv2d(self.feat_channels, self.num_classes, 1)
        conv_reg = nn.Conv2d(self.feat_channels, 4, 1)
        conv_obj = nn.Conv2d(self.feat_channels, 1, 1)
        return conv_cls, conv_reg, conv_obj
    
    def _build_proh_directions_predictor(self):
        conv_proh_directions = []
        conv_proh_directions.append(
            nn.Conv2d(
                self.feat_channels,
                self.proh_directions_dim,
                1
            ))
        return nn.Sequential(*conv_proh_directions)

    def _build_proh_objects_predictor(self):
        conv_proh_objects = []
        conv_proh_objects.append(
            nn.Conv2d(
                self.feat_channels,
                self.proh_objects_dim,
                1
            ))
        return nn.Sequential(*conv_proh_objects)

    def _build_limit_speeds_predictor(self):
        conv_limit_speeds = []
        conv_limit_speeds.append(
            nn.Conv2d(
                self.feat_channels,
                self.limit_speeds_dim,
                1
            ))
        return nn.Sequential(*conv_limit_speeds)

    def init_weights(self):
        super(TsrYoloHead, self).init_weights()
        # Use prior in model initialization to improve stability
        bias_init = bias_init_with_prob(0.01)
        for conv_cls, conv_obj in zip(self.multi_level_conv_cls,
                                      self.multi_level_conv_obj):
            conv_cls.bias.data.fill_(bias_init)
            conv_obj.bias.data.fill_(bias_init)


    def forward_single(self, x, cls_convs, reg_convs, conv_cls, conv_reg, conv_obj, conv_proh_directions, conv_proh_objects, \
                        conv_limit_speeds):
        """Forward feature of a single scale level."""
        cls_feat = cls_convs(x)
        reg_feat = reg_convs(x)

        cls_score = conv_cls(cls_feat)
        bbox_pred = conv_reg(reg_feat)
        objectness = conv_obj(reg_feat)

        proh_directions_pred = conv_proh_directions(cls_feat)
        proh_objects_pred = conv_proh_objects(cls_feat)
        limit_speeds_pred = conv_limit_speeds(cls_feat)

        return cls_score, bbox_pred, objectness, proh_directions_pred, proh_objects_pred, limit_speeds_pred

    def forward(self, feats):
        cls_scores, bbox_preds, objectnesses, proh_directions_preds, proh_objects_preds, limit_speeds_preds \
              = multi_apply(self.forward_single, feats,
                                                self.multi_level_cls_convs,
                                                self.multi_level_reg_convs,
                                                self.multi_level_conv_cls,
                                                self.multi_level_conv_reg,
                                                self.multi_level_conv_obj,
                                                self.multi_level_proh_directions,
                                                self.multi_level_proh_objects,
                                                self.multi_level_limit_speeds,
                                                )

        return cls_scores, bbox_preds, objectnesses, proh_directions_preds, proh_objects_preds, limit_speeds_preds
    
    def _bbox_decode(self, priors, bbox_preds):
        xys = (bbox_preds[..., :2] * priors[:, 2:]) + priors[:, :2]
        whs = bbox_preds[..., 2:].exp() * priors[:, 2:]

        tl_x = (xys[..., 0] - whs[..., 0] / 2)
        tl_y = (xys[..., 1] - whs[..., 1] / 2)
        br_x = (xys[..., 0] + whs[..., 0] / 2)
        br_y = (xys[..., 1] + whs[..., 1] / 2)

        decoded_bboxes = torch.stack([tl_x, tl_y, br_x, br_y], -1)
        return decoded_bboxes

    def empty_loss(self,
                   cls_scores,
                   **kwargs):
        device = cls_scores[0].device
        return dict(
            loss_cls=torch.zeros(1, device=device),
            loss_bbox=torch.zeros(1, device=device),
            loss_obj=torch.zeros(1, device=device),
            loss_proh_directions=torch.zeros(1, device=device),
            loss_proh_objects=torch.zeros(1, device=device),
            loss_limit_speeds=torch.zeros(1, device=device),
            loss_l1=torch.zeros(1, device=device)
            )


    @force_fp32(apply_to=('cls_scores','bbox_preds', 'objectnesses', 'proh_directions_preds', 'proh_objects_preds', 'limit_speeds_preds'))
    def loss(self,
             cls_scores,
             bbox_preds,
             objectnesses,
             proh_directions_preds,
             proh_objects_preds,
             limit_speeds_preds,
             gt_bboxes,
             gt_labels,
             img_metas,
             **kwargs):
        if self.task_flag != img_metas[0].get('task_flag', None):
            return self.empty_loss(cls_scores,
                                   **kwargs)

        (loss_dict,scattered_priors,sampling_results,pos_masks,num_total_samples) = self._get_loss_bboxes(cls_scores,
                    bbox_preds, objectnesses, gt_bboxes, gt_labels, img_metas,**kwargs)

        gt_proh_directions = kwargs.get('gt_proh_directions', None)
        gt_proh_objects = kwargs.get('gt_proh_objects', None)
        gt_limit_speeds = kwargs.get('gt_limit_speeds', None)
        gt_attr_flags = kwargs.get('gt_attr_flags', None)

        loss_dict.update(self._get_tsr_attrs(proh_directions_preds, proh_objects_preds, limit_speeds_preds, 
        gt_proh_directions, gt_proh_objects, gt_limit_speeds, gt_attr_flags, scattered_priors, sampling_results, pos_masks, num_total_samples))
        return loss_dict

    def _get_loss_bboxes(self,cls_scores, bbox_preds, objectnesses, gt_bboxes, gt_labels, img_metas, **kwargs):
        num_imgs = len(img_metas)
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes, cls_scores[0].device, with_stride=True)

        flatten_cls_preds = [
            cls_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                 self.num_classes)
            for cls_pred in cls_scores
        ]

        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]
        flatten_objectness = [
            objectness.permute(0, 2, 3, 1).reshape(num_imgs, -1)
            for objectness in objectnesses
        ]

        flatten_cls_preds = torch.cat(flatten_cls_preds, dim=1)
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
        flatten_objectness = torch.cat(flatten_objectness, dim=1)
        flatten_priors = torch.cat(mlvl_priors)
        scattered_priors = flatten_priors.unsqueeze(0).repeat(num_imgs, 1, 1)
        flatten_bboxes = self._bbox_decode(flatten_priors, flatten_bbox_preds)
      
        # Acquire gt&priors assignment
        (assign_results, sampling_results) = multi_apply(
            self._get_assign_single, flatten_cls_preds.detach(),
            flatten_objectness.detach(),
            scattered_priors,
            flatten_bboxes.detach(), gt_bboxes, gt_labels)

        # Bbox related loss
        (pos_masks, cls_targets, obj_targets, bbox_targets, l1_targets,
         num_fg_imgs) = multi_apply(
             self._get_bbox_target_single, flatten_cls_preds.detach(),
             flatten_objectness,
             scattered_priors,
             assign_results, sampling_results)
        num_total_samples = max(sum(num_fg_imgs), 1)
        pos_masks = torch.cat(pos_masks, 0)
        cls_targets = torch.cat(cls_targets, 0)
        obj_targets = torch.cat(obj_targets, 0)
        bbox_targets = torch.cat(bbox_targets, 0)

        if self.use_l1:
            l1_targets = torch.cat(l1_targets, 0)
            
        loss_bbox = self.loss_bbox(
            flatten_bboxes.view(-1, 4)[pos_masks],
            bbox_targets) / num_total_samples
        loss_obj = self.loss_obj(flatten_objectness.view(-1, 1),
                                obj_targets) / num_total_samples
        
        loss_cls = self.loss_cls(
            flatten_cls_preds.view(-1, self.num_classes)[pos_masks],
            cls_targets) / num_total_samples

        loss_dict = dict(
            loss_cls = loss_cls,  loss_bbox = loss_bbox,  loss_obj = loss_obj)

        if self.use_l1:
            loss_l1 = self.loss_l1(
                flatten_bbox_preds.view(-1, 4)[pos_masks],
                l1_targets) / num_total_samples
            loss_dict.update(loss_l1 = loss_l1)
        else:
            loss_dict.update(loss_l1 = torch.zeros(1, device=cls_scores[0].device))

        return loss_dict, scattered_priors, sampling_results, pos_masks, num_total_samples

    @torch.no_grad()
    def _get_assign_single(self, cls_preds, objectness, priors, decoded_bboxes,
                           gt_bboxes, gt_labels):
        num_gts = gt_labels.size(0)
        gt_bboxes = gt_bboxes.to(decoded_bboxes.dtype)
        # No target
        if num_gts == 0:
            return None, None
        # YOLOX uses center priors with 0.5 offset to assign targets,
        # but use center priors without offset to regress bboxes.
        offset_priors = torch.cat(
            [priors[:, :2] + priors[:, 2:] * 0.5, priors[:, 2:]], dim=-1)
        assign_result = self.assigner.assign(
            cls_preds.sigmoid() * objectness.unsqueeze(1).sigmoid(),
            offset_priors, decoded_bboxes, gt_bboxes, gt_labels)

        sampling_result = self.sampler.sample(assign_result, priors, gt_bboxes)
        return assign_result, sampling_result

    @torch.no_grad()
    def _get_bbox_target_single(self, cls_preds, objectness, priors, assign_result, sampling_result):
        num_priors = priors.size(0)
        # No target
        if sampling_result is None or assign_result is None:
            cls_target = cls_preds.new_zeros((0, self.num_classes))
            bbox_target = cls_preds.new_zeros((0, 4))
            l1_target = cls_preds.new_zeros((0, 4))
            obj_target = cls_preds.new_zeros((num_priors, 1))
            foreground_mask = cls_preds.new_zeros(num_priors).bool()
            return (foreground_mask, cls_target, obj_target, bbox_target,
                    l1_target, 0)

        pos_inds = sampling_result.pos_inds
        num_pos_per_img = pos_inds.size(0)

        pos_ious = assign_result.max_overlaps[pos_inds]
    
        # IOU aware classification score
        cls_target = F.one_hot(sampling_result.pos_gt_labels,
                               self.num_classes) * pos_ious.unsqueeze(-1)
        
        obj_target = torch.zeros_like(objectness).unsqueeze(-1)
        obj_target[pos_inds] = 1
        bbox_target = sampling_result.pos_gt_bboxes
        l1_target = cls_preds.new_zeros((num_pos_per_img, 4))
        if self.use_l1:
            l1_target = self._get_l1_target(l1_target, bbox_target,
                                            priors[pos_inds])
        foreground_mask = torch.zeros_like(objectness).to(torch.bool)
        foreground_mask[pos_inds] = 1
        return (foreground_mask, cls_target, obj_target, bbox_target,
                l1_target, num_pos_per_img)
    
    def _get_l1_target(self, l1_target, gt_bboxes, priors, eps=1e-8):
        """Convert gt bboxes to center offset and log width height."""
        gt_cxcywh = bbox_xyxy_to_cxcywh(gt_bboxes)
        l1_target[:, :2] = (gt_cxcywh[:, :2] - priors[:, :2]) / priors[:, 2:]
        l1_target[:, 2:] = torch.log(gt_cxcywh[:, 2:] / priors[:, 2:] + eps)
        return l1_target
    
    def _get_tsr_attrs_target_single(self, priors, gt_proh_directions, gt_proh_objects, gt_limit_speeds, gt_attr_flags, sampling_results):
        num_priors = priors.size(0)
        proh_directions_target = priors.new_zeros((num_priors, self.proh_directions_dim))
        proh_objects_target = priors.new_zeros((num_priors, self.proh_objects_dim))
        limit_speeds_target = priors.new_zeros((num_priors, self.limit_speeds_dim))
        attr_flags_exists_target = priors.new_zeros((num_priors, 1))

        if sampling_results is None:
            return proh_directions_target, proh_objects_target, limit_speeds_target, attr_flags_exists_target
        
        gt_proh_directions = gt_proh_directions.to(torch.int64)
        gt_proh_objects = gt_proh_objects.to(torch.int64)
        gt_limit_speeds = gt_limit_speeds.to(torch.int64)
        gt_attr_flags = gt_attr_flags.unsqueeze(dim=1)
        # if (len(sampling_results.pos_inds) !=  len(gt_limit_speeds)) and len(gt_limit_speeds) >=2:
        #     print()

        proh_directions_target[sampling_results.pos_inds] = F.one_hot(gt_proh_directions, num_classes=self.proh_directions_dim).float()[sampling_results.pos_assigned_gt_inds].long()
        proh_objects_target[sampling_results.pos_inds] = F.one_hot(gt_proh_objects, num_classes=self.proh_objects_dim).float()[sampling_results.pos_assigned_gt_inds].long()
        limit_speeds_target[sampling_results.pos_inds] = F.one_hot(gt_limit_speeds, num_classes=self.limit_speeds_dim).float()[sampling_results.pos_assigned_gt_inds].long()
        attr_flags_exists_target[sampling_results.pos_inds] = gt_attr_flags[sampling_results.pos_assigned_gt_inds].long()
        # print("Attrs len")
        # print(len(sampling_results.pos_inds))
        # print(len(gt_limit_speeds))
        # print(len(sampling_results.pos_assigned_gt_inds))
        
        return proh_directions_target, proh_objects_target, limit_speeds_target, attr_flags_exists_target


    def _get_tsr_attrs(self,proh_directions_preds, proh_objects_preds, limit_speeds_preds,
        gt_proh_directions, gt_proh_objects, gt_limit_speeds, gt_attr_flags, scattered_priors, sampling_results, pos_masks, num_total_samples):
                          
        num_imgs = proh_directions_preds[0].size(0)
        (proh_directions_target, proh_objects_target, limit_speeds_target, attr_flags_exists_target) = multi_apply(
            self._get_tsr_attrs_target_single, scattered_priors, gt_proh_directions, gt_proh_objects, gt_limit_speeds, gt_attr_flags, sampling_results)

        flatten_proh_direction_preds = [proh_directions_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.proh_directions_dim) 
                                    for proh_directions_pred in proh_directions_preds]
        flatten_proh_direction_preds = torch.cat(flatten_proh_direction_preds, dim=1).view(-1,self.proh_directions_dim)

        flatten_proh_object_preds = [proh_objects_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.proh_objects_dim) 
                                    for proh_objects_pred in proh_objects_preds]
        flatten_proh_object_preds = torch.cat(flatten_proh_object_preds, dim=1).view(-1,self.proh_objects_dim)

        flatten_limit_speed_preds = [limit_speeds_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.limit_speeds_dim) 
                                    for limit_speeds_pred in limit_speeds_preds]
        flatten_limit_speed_preds = torch.cat(flatten_limit_speed_preds, dim=1).view(-1,self.limit_speeds_dim)

        proh_directions_target = torch.cat(proh_directions_target, 0)
        proh_objects_target = torch.cat(proh_objects_target, 0)
        limit_speeds_target = torch.cat(limit_speeds_target, 0)

        attr_flags_exists_target = torch.cat(attr_flags_exists_target, 0).view(-1, 1)
        num_total_flags = max(torch.sum(attr_flags_exists_target), 1)
        pos_masks = pos_masks.view(-1, 1)
        loss_proh_directions = self.loss_proh_directions(
            flatten_proh_direction_preds, proh_directions_target, weight=attr_flags_exists_target) / num_total_flags
        loss_proh_objects = self.loss_proh_objects(
            flatten_proh_object_preds, proh_objects_target, weight=attr_flags_exists_target) / num_total_flags
        loss_limit_speeds = self.loss_limit_speeds(
            flatten_limit_speed_preds, limit_speeds_target, weight=attr_flags_exists_target) / num_total_flags
        
        loss_dict = dict(loss_proh_directions = loss_proh_directions,  loss_proh_objects = loss_proh_objects,  
                            loss_limit_speeds = loss_limit_speeds)
        return loss_dict


    def get_bboxes(self,
                   cls_scores,
                   bbox_preds,
                   objectnesses,
                   proh_directions_preds,
                   proh_objects_preds,
                   limit_speeds_preds,
                   img_metas,
                   cfg=None,
                   rescale=False,
                   crop_offset=False,
                   with_nms=True):
        """Transform network output for a batch into bbox predictions. It has
        been accelerated since PR #5991.

        Args:
            pred_maps (list[Tensor]): Raw predictions for a batch of images.
            img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            cfg (mmcv.Config | None): Test / postprocessing configuration,
                if None, test_cfg would be used. Default: None.
            rescale (bool): If True, return boxes in original image space.
                Default: False.
            with_nms (bool): If True, do nms before return boxes.
                Default: True.

        Returns:
            list[tuple[Tensor, Tensor]]: Each item in result_list is 2-tuple.
                The first item is an (n, 5) tensor, where 5 represent
                (tl_x, tl_y, br_x, br_y, score) and the score between 0 and 1.
                The shape of the second tensor in the tuple is (n,), and
                each element represents the class label of the corresponding
                box.
        """
        assert len(cls_scores) == len(bbox_preds) == len(objectnesses)
        cfg = self.test_cfg if cfg is None else cfg
        scale_factors = [img_meta['scale_factor'] for img_meta in img_metas]

        num_imgs = len(img_metas)
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes, cls_scores[0].device, with_stride=True)
        
        # flatten cls_scores, bbox_preds and objectness
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                  self.num_classes)
            for cls_score in cls_scores
        ]
        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]
        flatten_objectness = [
            objectness.permute(0, 2, 3, 1).reshape(num_imgs, -1)
            for objectness in objectnesses
        ]

        flatten_cls_scores = torch.cat(flatten_cls_scores, dim=1).sigmoid()
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
        flatten_objectness = torch.cat(flatten_objectness, dim=1).sigmoid()
        flatten_priors = torch.cat(mlvl_priors)
        flatten_bboxes = self._bbox_decode(flatten_priors, flatten_bbox_preds)

        if rescale:
            flatten_bboxes[..., :4] /= flatten_bboxes.new_tensor(
                scale_factors).unsqueeze(1)
        
        if crop_offset:
            bbox_offset = [img_meta['bbox_offset'] for img_meta in img_metas]
            flatten_bboxes  += flatten_bboxes.new_tensor(bbox_offset).unsqueeze(1)
        
        #  flatten proh_directions_preds 
        flatten_proh_directions_preds  = [
            proh_directions_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1,  self.proh_directions_dim)
            for proh_directions_pred in proh_directions_preds]

        #  flatten proh_objects_preds 
        flatten_proh_objects_preds = [
            proh_objects_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1,  self.proh_objects_dim)
            for proh_objects_pred in proh_objects_preds]      

        #  flatten limit_speeds_preds 
        flatten_limit_speeds_preds = [
            limit_speeds_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1,  self.limit_speeds_dim)
            for limit_speeds_pred in limit_speeds_preds]

        flatten_proh_directions_preds = torch.cat(flatten_proh_directions_preds, dim=1).sigmoid()
        flatten_proh_objects_preds = torch.cat(flatten_proh_objects_preds, dim=1).sigmoid()
        flatten_limit_speeds_preds = torch.cat(flatten_limit_speeds_preds, dim=1).sigmoid()

        result_list = []
        for img_id in range(len(img_metas)):
            cls_scores = flatten_cls_scores[img_id]
            score_factor = flatten_objectness[img_id]
            bboxes = flatten_bboxes[img_id]
            max_scores, labels = torch.max(cls_scores, 1)
            valid_mask = score_factor * max_scores >= cfg.score_Tsr_thr
            bboxes = bboxes[valid_mask]
            scores = max_scores[valid_mask] * score_factor[valid_mask]
            labels = labels[valid_mask]

            # decode attrs 
            proh_directions_preds = flatten_proh_directions_preds[img_id]
            proh_objects_preds = flatten_proh_objects_preds[img_id]
            limit_speeds_preds = flatten_limit_speeds_preds[img_id]

            proh_direction_max_scores, proh_direction_labels = torch.max(proh_directions_preds, 1)
            proh_objects_max_scores, proh_objects_labels = torch.max(proh_objects_preds, 1)
            limit_max_scores, limit_labels = torch.max(limit_speeds_preds, 1)
            
            # decode valid
            proh_direction_max_scores = proh_direction_max_scores[valid_mask]
            proh_objects_max_scores = proh_objects_max_scores[valid_mask]
            limit_max_scores = limit_max_scores[valid_mask]

            proh_direction_labels = proh_direction_labels[valid_mask]
            proh_objects_labels = proh_objects_labels[valid_mask]
            limit_labels = limit_labels[valid_mask]

            result = []
            if labels.numel() == 0:
                result.append(bboxes)
                result.append(scores)
                result.append(proh_direction_max_scores)
                result.append(proh_direction_labels)
                result.append(proh_objects_max_scores)
                result.append(proh_objects_labels)
                result.append(limit_max_scores)
                result.append(limit_labels)
                result = torch.cat(result, dim=-1)
                result_list.append([result, labels])
            else:
                dets, keep = batched_nms(bboxes, scores, labels, cfg.nms)
                result.append(dets)
                result.append(proh_direction_max_scores[keep].unsqueeze(-1))
                result.append(proh_direction_labels[keep].unsqueeze(-1))
                result.append(proh_objects_max_scores[keep].unsqueeze(-1))
                result.append(proh_objects_labels[keep].unsqueeze(-1))
                result.append(limit_max_scores[keep].unsqueeze(-1))
                result.append(limit_labels[keep].unsqueeze(-1))
                result = torch.cat(result, dim=-1)
                result_list.append([result, labels[keep]])
        return result_list
    
    def _bbox_decode_onnx(self, priors, bbox_preds):
        bbox_preds_xy = (bbox_preds[..., :2] * priors[:, 2:]) + priors[:, :2]
        bbox_preds_wh = bbox_preds[..., 2:].exp() * priors[:, 2:]
        return torch.cat([bbox_preds_xy,bbox_preds_wh],dim=-1)
 
    def get_onnx_decode_bboxes(self,
                    cls_scores,
                    bbox_preds,
                    objectnesses,
                    proh_directions_preds,
                    proh_objects_preds,
                    limit_speeds_preds,
                    ):
        num_imgs = cls_scores[0].shape[0]
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
        featmap_sizes = [[int(cls_score.shape[2:][0]),int(cls_score.shape[2:][1])] for cls_score in cls_scores]

        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes, cls_scores[0].device, with_stride=True)
        
        # flatten cls_scores, bbox_preds and objectness
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(-1, featmap_sizes[i][0]*featmap_sizes[i][1],
                                                self.num_classes)
            for i,cls_score in enumerate(cls_scores)
        ]
        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(-1,  featmap_sizes[i][0]*featmap_sizes[i][1], 4)
            for i,bbox_pred in enumerate(bbox_preds)
        ]
        flatten_objectness = [
            objectness.permute(0, 2, 3, 1).reshape(-1,  featmap_sizes[i][0]*featmap_sizes[i][1])
            for i,objectness in enumerate(objectnesses)
        ]

        flatten_cls_scores = torch.cat(flatten_cls_scores, dim=1).sigmoid()
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
        flatten_objectness = torch.cat(flatten_objectness, dim=1).sigmoid()
        flatten_priors = torch.cat(mlvl_priors)
        flatten_bboxes = self._bbox_decode_onnx(flatten_priors, flatten_bbox_preds)

         #  flatten proh_directions_preds 
        flatten_proh_directions_preds  = [
            proh_directions_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1,  self.proh_directions_dim)
            for proh_directions_pred in proh_directions_preds]

        #  flatten proh_objects_preds 
        flatten_proh_objects_preds = [
            proh_objects_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1,  self.proh_objects_dim)
            for proh_objects_pred in proh_objects_preds]      

        #  flatten limit_speeds_preds 
        flatten_limit_speeds_preds = [
            limit_speeds_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1,  self.limit_speeds_dim)
            for limit_speeds_pred in limit_speeds_preds]

        flatten_proh_directions_preds = torch.cat(flatten_proh_directions_preds, dim=1).sigmoid()
        flatten_proh_objects_preds = torch.cat(flatten_proh_objects_preds, dim=1).sigmoid()
        flatten_limit_speeds_preds = torch.cat(flatten_limit_speeds_preds, dim=1).sigmoid()

        return [flatten_cls_scores, flatten_bboxes, flatten_objectness, flatten_proh_directions_preds, flatten_proh_objects_preds,
        flatten_limit_speeds_preds]
        