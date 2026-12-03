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

from mmdet.models.builder import HEADS, build_loss, build_head
from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
from mmdet.models.dense_heads.dense_test_mixins import BBoxTestMixin
from .Hozon_Base_Dense_Head import HozonBaseDenseHead
import math
from mmcv.ops.nms import batched_nms
import random

@HEADS.register_module()
class Hozontlrheade2e2drandomv1(HozonBaseDenseHead, BBoxTestMixin):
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
                 down_conv_channles = [512,256],
                 decoder_mlp_channles = [256,1024],
                 remove_mutl_face = False,
                 num_classes = None,
                 num_query = None,
                 embed_dim = None,
                 E2eEncoder = None,
                 loss_cls_bc=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    reduction='mean',
                    loss_weight=1.0),
                 loss_cls_ta=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    reduction='mean',
                    loss_weight=1.0),
                 loss_cls_lf=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    reduction='mean',
                    loss_weight=1.0),
                 loss_cls_st=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    reduction='mean',
                    loss_weight=1.0),
                 loss_cls_ri=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    reduction='mean',
                    loss_weight=1.0),
                 use_focal_loss = False,
                 label_smoothing_value = False,
                 task_flag=0,
                 task_name = 'e2etlr',
                 loss_compute_index = False,
                 
                 # 2d
                 shape_color_flag=False,
                 num_classes_2d=4,
                 in_channels=256,
                 feat_channels=256,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='ReLU'), 
                 strides=16,
                 stacked_convs = 1,
                 loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0),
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
                        loss_weight=2.0),
                 loss_shape=dict(
                        type='CrossEntropyLoss',
                        use_sigmoid=True,
                        reduction='sum',
                        loss_weight=1.0
                        ),
                 loss_color=dict(
                        type='CrossEntropyLoss',
                        use_sigmoid=True,
                        reduction='sum',
                        loss_weight=1.0
                        ),
                train_cfg=None,
                test_cfg=None,
                init_cfg=dict(
                    type='Kaiming',
                    layer='Conv2d',
                    a=math.sqrt(5),
                    distribution='uniform',
                    mode='fan_in',
                    nonlinearity='leaky_relu'),
                     ):
        super(Hozontlrheade2e2drandomv1, self).__init__()
        self.down_conv_channles = down_conv_channles
        self.decoder_mlp_channles = decoder_mlp_channles
        self.remove_mutl_face = remove_mutl_face
        self.num_classes = num_classes
        self.num_query = E2eEncoder['num_query']
        self.embed_dim = E2eEncoder['embed_dim']
        self.E2eTlrEncoder = build_head(E2eEncoder)
        self.query_embed = nn.Embedding(self.num_query, self.embed_dim)
        self.task_name = task_name
        self.down_conv = nn.Sequential(
                nn.Conv2d(self.down_conv_channles[0], self.down_conv_channles[1], 3, 1 , 1), 
                nn.BatchNorm2d(self.down_conv_channles[1]),
                nn.ReLU(),
                nn.Conv2d(self.down_conv_channles[1],self.down_conv_channles[2], 3, 2, 1 ),
                nn.BatchNorm2d(self.down_conv_channles[2])
            )
        self.decoder_mlp_query_bc = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[0],self.decoder_mlp_channles[0]*2),
            nn.ReLU(),
            nn.Linear(self.decoder_mlp_channles[0]*2,self.decoder_mlp_channles[1]),
        )
        self.decoder_mlp_query_other = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[0],self.decoder_mlp_channles[0]*2),
            nn.ReLU(),
            nn.Linear(self.decoder_mlp_channles[0]*2,self.decoder_mlp_channles[1]),
        )
        
        # 大类 broadcategory head
        self.bc_head = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1]),
            nn.ReLU(),
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1])
        )
        self.bc_head_class = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.num_classes[0]),
        )
        # 掉头 turn around head
        self.ta_head = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1]),
            nn.ReLU(),
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1])
        )
        self.ta_head_class = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.num_classes[1]),
        )
        # 左转 left head
        self.lf_head = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1]),
            nn.ReLU(),
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1])
        )
        self.lf_head_class = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.num_classes[2]),
        )
        # 直行 straight head
        self.st_head = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1]),
            nn.ReLU(),
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1])
        )
        self.st_head_class = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.num_classes[3]),
        )
        # 右转 right head
        self.ri_head = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1]),
            nn.ReLU(),
            nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1])
        )
        self.ri_head_class = nn.Sequential(
            nn.Linear(self.decoder_mlp_channles[1], self.num_classes[4]),
        )
        self.loss_cls_bc = build_loss(loss_cls_bc)        
        self.loss_cls_ta = build_loss(loss_cls_ta)        
        self.loss_cls_lf = build_loss(loss_cls_lf)        
        self.loss_cls_st = build_loss(loss_cls_st) 
        self.loss_cls_ri = build_loss(loss_cls_ri)        
        self.label_smoothing_value = label_smoothing_value
        self.use_focal_loss = use_focal_loss
        self.task_flag = task_flag
        self.loss_compute_index = loss_compute_index

        # Check 2d params
        self.shape_color_flag = shape_color_flag
        self.num_classes_2d = num_classes_2d
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.strides = strides
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.stacked_convs = stacked_convs
        self.use_l1 = False
        # self.task_flag = task_flag
        # self.task_name = task_name
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.num_levels = len(strides)
        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_obj = build_loss(loss_obj)
        self.loss_shape = build_loss(loss_shape)
        self.loss_color = build_loss(loss_color)

        self.prior_generator = MlvlPointGenerator(strides, offset=0)
        if self.train_cfg:
            self.assigner = build_assigner(self.train_cfg.assigner)
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = build_sampler(sampler_cfg, context=self)
        self._init_layers()

    @property
    def bc_label_index(self):
        return 0

    @property
    def ta_label_index(self):
        return 1
    
    @property
    def lf_label_index(self):
        return 2
    
    @property
    def st_label_index(self):
        return 3
    
    @property
    def ri_label_index(self):
        return 4
    
    @property
    def bc_num_classes(self):
        return self.num_classes[0]
    
    @property
    def ta_num_classes(self):
        return self.num_classes[1]
    
    @property
    def lf_num_classes(self):
        return self.num_classes[2]
    
    @property
    def st_num_classes(self):
        return self.num_classes[3]
    
    @property
    def ri_num_classes(self):
        return self.num_classes[4]
    ''' init model '''

    # 2d 
    @property
    def shape_dim(self):
        return 8

    @property
    def color_dim(self):
        return 4

    @property
    def lamp_dim(self):
        return 3

    # 2d
    def _init_layers(self):
        self.multi_level_cls_convs = nn.ModuleList()
        self.multi_level_reg_convs = nn.ModuleList()
        self.multi_level_conv_cls = nn.ModuleList()
        self.multi_level_conv_reg = nn.ModuleList()
        self.multi_level_conv_obj = nn.ModuleList()
        if self.shape_color_flag:
            self.multi_level_shape_1_lamp = nn.ModuleList()
            self.multi_level_color_1_lamp = nn.ModuleList()
            self.multi_level_shape_2_and_3_lamp = nn.ModuleList()
            self.multi_level_color_2_and_3_lamp = nn.ModuleList()

        for _ in self.strides:
            self.multi_level_cls_convs.append(self._build_stacked_convs())
            self.multi_level_reg_convs.append(self._build_stacked_convs())
            conv_cls, conv_reg, conv_obj = self._build_predictor()
            self.multi_level_conv_cls.append(conv_cls)
            self.multi_level_conv_reg.append(conv_reg)
            self.multi_level_conv_obj.append(conv_obj)
            if self.shape_color_flag:
                self.multi_level_shape_1_lamp.append(self._build_shape_1_lamp_predictor())
                self.multi_level_color_1_lamp.append(self._build_color_1_lamp_predictor())
                self.multi_level_shape_2_and_3_lamp.append(self._build_shape_1_and_2_lamp_predictor())
                self.multi_level_color_2_and_3_lamp.append(self._build_color_1_and_2_lamp_predictor())
    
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
        conv_cls = nn.Conv2d(self.feat_channels, self.num_classes_2d, 1)
        conv_reg = nn.Conv2d(self.feat_channels, 4, 1)
        conv_obj = nn.Conv2d(self.feat_channels, 1, 1)
        return conv_cls, conv_reg, conv_obj
    
    def _build_shape_1_lamp_predictor(self):
        conv_shapes = []
        conv_shapes.append(
            nn.Conv2d(
                self.feat_channels,
                self.shape_dim,
                1
            ))
        return nn.Sequential(*conv_shapes)
    
    def _build_color_1_lamp_predictor(self):
        conv_shapes = []
        conv_shapes.append(
            nn.Conv2d(
                self.feat_channels,
                self.color_dim,
                1
            ))
        return nn.Sequential(*conv_shapes)
    
    def _build_shape_1_and_2_lamp_predictor(self):
        conv_shapes = []
        conv_shapes.append(
            nn.Conv2d(
                self.feat_channels,
                (self.lamp_dim-1)*self.shape_dim,
                1
            ))
        return nn.Sequential(*conv_shapes)
    
    def _build_color_1_and_2_lamp_predictor(self):
        conv_shapes = []
        conv_shapes.append(
            nn.Conv2d(
                self.feat_channels,
                (self.lamp_dim-1)*self.color_dim,
                1
            ))
        return nn.Sequential(*conv_shapes)

    def init_weights(self):
        super(Hozontlrheade2e2drandomv1, self).init_weights()
        # Use prior in model initialization to improve stability
        bias_init = bias_init_with_prob(0.01)
        for conv_cls, conv_obj in zip(self.multi_level_conv_cls,
                                      self.multi_level_conv_obj):
            conv_cls.bias.data.fill_(bias_init)
            conv_obj.bias.data.fill_(bias_init)

    def forward_single(self, x, cls_convs, reg_convs, conv_cls, conv_reg, conv_obj, conv_shape_1_lamp=None,
                       conv_color_1_lamp=None, conv_shape_2_and_3_lamp=None, conv_color_2_and_3_lamp=None):
        """Forward feature of a single scale level."""
        cls_feat = cls_convs(x)
        reg_feat = reg_convs(x)
        cls_score = conv_cls(cls_feat)
        bbox_pred = conv_reg(reg_feat)
        objectness = conv_obj(reg_feat)
        
        if self.shape_color_flag:
            shape_1_lamp_pred = conv_shape_1_lamp(cls_feat)
            color_1_lamp_pred = conv_color_1_lamp(cls_feat)
            shape_2_and_3_lamp_pred = conv_shape_2_and_3_lamp(cls_feat)
            color_2_and_3_lamp_pred = conv_color_2_and_3_lamp(cls_feat)
            shape_preds = torch.cat([shape_1_lamp_pred, shape_2_and_3_lamp_pred], dim=1)
            color_preds = torch.cat([color_1_lamp_pred, color_2_and_3_lamp_pred], dim=1)
            
            return cls_score, bbox_pred, objectness, shape_preds, color_preds
        
        else:
            return cls_score, bbox_pred, objectness, None, None

    def forward_train(self,
                      x,
                      img_metas,
                      sizeinfo,
                      gt_labels,
                      gt_bboxes,
                      gt_labels_2d,
                      gt_colors,
                      gt_shapes,
                      gt_sub_flags,
                      gt_flags,
                      **kwargs):
        e2e_preds, cls_scores_preds, bbox_preds, objectnesses, shape_preds, color_preds = self(x, sizeinfo)
        
        losses = self.loss(e2e_preds,
                        cls_scores_preds, 
                        bbox_preds, 
                        objectnesses, 
                        shape_preds, 
                        color_preds,
                        gt_labels,
                        img_metas,
                        gt_bboxes,
                        gt_labels_2d,
                        gt_colors,
                        gt_shapes,
                        gt_sub_flags,
                        gt_flags,
                        **kwargs)
        return losses

    def label_smoothing(self, label):
        if self.label_smoothing_value == False:
            return label
        else:
            label[label == 1] = 1 - self.label_smoothing_value
            label[label == 0] =  self.label_smoothing_value / (len(label) - 1)
        return label
    
    def forward(self, x_feature, sizeinfo):
        ### e2e forward ###
        B, T, N = sizeinfo
        vectors = self.down_conv(x_feature)
        query = self.query_embed.weight
        agent_all_features = self.E2eTlrEncoder(query, vectors, sizeinfo) 
        model_pred_lists = []

        for agent_all_feature in agent_all_features:
            agent_all_feature_bc = self.decoder_mlp_query_bc(agent_all_feature[:,0,:])
            agent_all_feature_other = self.decoder_mlp_query_other(agent_all_feature[:,1,:])
            bc_output = self.bc_head(agent_all_feature_bc)       
            ta_output = self.ta_head(agent_all_feature_other)
            lf_output = self.lf_head(agent_all_feature_other)
            st_output = self.st_head(agent_all_feature_other)
            ri_output = self.ri_head(agent_all_feature_other)
            bc_pred = self.bc_head_class(bc_output)
            ta_pred = self.ta_head_class(ta_output)
            lf_pred = self.lf_head_class(lf_output)
            st_pred = self.st_head_class(st_output)        
            ri_pred = self.ri_head_class(ri_output)
            model_pred_lists.append([bc_pred, ta_pred, lf_pred, st_pred, ri_pred])
        
        ### 2d forward ###
        if self.shape_color_flag:
            cls_scores, bbox_preds, objectnesses, shape_preds, color_preds \
                = multi_apply(self.forward_single, [x_feature],
                                                    self.multi_level_cls_convs,
                                                    self.multi_level_reg_convs,
                                                    self.multi_level_conv_cls,
                                                    self.multi_level_conv_reg,
                                                    self.multi_level_conv_obj,
                                                    self.multi_level_shape_1_lamp,
                                                    self.multi_level_color_1_lamp,
                                                    self.multi_level_shape_2_and_3_lamp,
                                                    self.multi_level_color_2_and_3_lamp
                                                    )

        else:
            cls_scores, bbox_preds, objectnesses, shape_preds, color_preds \
                = multi_apply(self.forward_single, [x_feature],
                                                    self.multi_level_cls_convs,
                                                    self.multi_level_reg_convs,
                                                    self.multi_level_conv_cls,
                                                    self.multi_level_conv_reg,
                                                    self.multi_level_conv_obj
                                                    )

        return model_pred_lists, cls_scores, bbox_preds, objectnesses, shape_preds, color_preds

    
    def _bbox_decode(self, priors, bbox_preds):
        xys = (bbox_preds[..., :2] * priors[:, 2:]) + priors[:, :2]
        whs = bbox_preds[..., 2:].exp() * priors[:, 2:]
        tl_x = (xys[..., 0] - whs[..., 0] / 2)
        tl_y = (xys[..., 1] - whs[..., 1] / 2)
        br_x = (xys[..., 0] + whs[..., 0] / 2)
        br_y = (xys[..., 1] + whs[..., 1] / 2)
        decoded_bboxes = torch.stack([tl_x, tl_y, br_x, br_y], -1)
        return decoded_bboxes
    
    def loss(self,
             model_pred_lists,
             cls_scores,
             bbox_preds,
             objectnesses, 
             shape_preds=None,
             color_preds=None,
             gt_labels=None,
             img_metas=None,
             gt_bboxes=None,
             gt_labels_2d=None,
             gt_colors=None,
             gt_shapes=None,
             gt_sub_flags=None,
             gt_flags=None,
             **kwargs):

        ### loss e2e compute ###
        ### conver label reformat ###
        gt_labels = torch.stack(gt_labels, dim=0)
        bc_label = gt_labels[:,self.bc_label_index].to(torch.int64)
        ta_label = gt_labels[:,self.ta_label_index].to(torch.int64)
        lf_label = gt_labels[:,self.lf_label_index].to(torch.int64)
        st_label = gt_labels[:,self.st_label_index].to(torch.int64)
        ri_label = gt_labels[:,self.ri_label_index].to(torch.int64)
        if self.use_focal_loss:
            ta_weight = torch.zeros_like(ta_label)
            ta_weight[ta_label != -1] = 1
            ta_label[ta_label == -1] = 0
            lf_weight = torch.zeros_like(lf_label)
            lf_weight[lf_label != -1] = 1
            lf_label[lf_label == -1] = 0
            st_weight = torch.zeros_like(st_label)
            st_weight[st_label != -1] = 1
            st_label[st_label == -1] = 0
            ri_weight = torch.zeros_like(ri_label)
            ri_weight[ri_label != -1] = 1
            ri_label[ri_label == -1] = 0

        ### conver model pred reformat ###
        bc_pred_list = []
        ta_pred_list = []
        lf_pred_list = []
        st_pred_list = []
        ri_pred_list = []
        for index, model_pred_list in enumerate(model_pred_lists):
            bc_pred, ta_pred, lf_pred, st_pred, ri_pred   = model_pred_list
            bc_pred_list.append(bc_pred)
            ta_pred_list.append(ta_pred)
            lf_pred_list.append(lf_pred)
            st_pred_list.append(st_pred)
            ri_pred_list.append(ri_pred)
        
        loss_indexs = []
        loss_indexs.append(self.loss_compute_index[0])
        frame_num = len(bc_pred_list)

        if random.uniform(0, 1) < self.loss_compute_index[2]:
            for loss_index in range(self.loss_compute_index[0]+self.loss_compute_index[1], frame_num+1, self.loss_compute_index[1]):
                loss_indexs.append(loss_index)
            bc_loss = sum([self.loss_cls_bc(bc_pred_value, bc_label) for index, bc_pred_value in enumerate(bc_pred_list) if index+1 in loss_indexs])
            ta_loss = sum([self.loss_cls_ta(ta_pred_value, ta_label, ta_weight) for index, ta_pred_value in enumerate(ta_pred_list) if index+1 in loss_indexs])
            lf_loss = sum([self.loss_cls_lf(lf_pred_value, lf_label, lf_weight) for index, lf_pred_value in enumerate(lf_pred_list) if index+1 in loss_indexs])
            st_loss = sum([self.loss_cls_st(st_pred_value, st_label, st_weight) for index, st_pred_value in enumerate(st_pred_list) if index+1 in loss_indexs])
            ri_loss = sum([self.loss_cls_ri(ri_pred_value, ri_label, ri_weight) for index, ri_pred_value in enumerate(ri_pred_list) if index+1 in loss_indexs])
            loss_dict = dict()
            loss_dict.update(bc_loss = bc_loss, ta_loss = ta_loss, lf_loss = lf_loss, st_loss = st_loss, ri_loss = ri_loss)
        else:
            random_bools = np.random.randint(2, size=frame_num, dtype=bool).astype(int)
            indices_of_ones = np.where(random_bools[self.loss_compute_index[0]:] == 1)[0] + self.loss_compute_index[0] + 1
            loss_indexs.extend(indices_of_ones)
            bc_loss = sum([self.loss_cls_bc(bc_pred_value, bc_label) for index, bc_pred_value in enumerate(bc_pred_list) if index+1 in loss_indexs])
            ta_loss = sum([self.loss_cls_ta(ta_pred_value, ta_label, ta_weight) for index, ta_pred_value in enumerate(ta_pred_list) if index+1 in loss_indexs])
            lf_loss = sum([self.loss_cls_lf(lf_pred_value, lf_label, lf_weight) for index, lf_pred_value in enumerate(lf_pred_list) if index+1 in loss_indexs])
            st_loss = sum([self.loss_cls_st(st_pred_value, st_label, st_weight) for index, st_pred_value in enumerate(st_pred_list) if index+1 in loss_indexs])
            ri_loss = sum([self.loss_cls_ri(ri_pred_value, ri_label, ri_weight) for index, ri_pred_value in enumerate(ri_pred_list) if index+1 in loss_indexs])
            loss_dict = dict()
            loss_dict.update(bc_loss = bc_loss, ta_loss = ta_loss, lf_loss = lf_loss, st_loss = st_loss, ri_loss = ri_loss)
           
        ### loss 2d compute ###
        (loss_dict_2d_base, scattered_priors, sampling_results, pos_masks, num_total_samples) = self._get_loss_bboxes(cls_scores,
                    bbox_preds, objectnesses, gt_bboxes, gt_labels_2d, gt_flags, img_metas)
        
        ### todo color shape loss ###
        
        ### collect all loss ###
        for loss_key, loss_value in loss_dict_2d_base.items():
            loss_dict[loss_key] = loss_value
        return loss_dict
        
    def _get_loss_bboxes(self, cls_scores, bbox_preds, objectnesses, gt_bboxes, gt_labels, gt_flags, img_metas):
        num_imgs = cls_scores[0].shape[0]
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes, cls_scores[0].device, with_stride=True)

        flatten_cls_preds = [
            cls_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                 self.num_classes_2d)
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

        flatten_gt_bboexs = []
        flatten_gt_label = []
        flatten_gt_flags = []
        for index in range(len(img_metas)):
            flatten_gt_bboexs.extend(gt_bboxes[index])
            flatten_gt_label.extend(gt_labels[index])
            flatten_gt_flags.extend(gt_flags[index])
        
        # Acquire gt&priors assignment
        (assign_results, sampling_results) = multi_apply(
            self._get_assign_single, flatten_cls_preds.detach(),
            flatten_objectness.detach(),
            scattered_priors,
            flatten_bboxes.detach(), flatten_gt_bboexs, flatten_gt_label)

        # Bbox related loss
        (pos_masks, cls_targets, obj_targets, bbox_targets, l1_targets,
         num_fg_imgs) = multi_apply(
             self._get_bbox_target_single, flatten_cls_preds.detach(),
             flatten_objectness,
             scattered_priors,
             assign_results, sampling_results)
        
        ### delete no valid data start ### 
        gt_flags_targets = torch.cat(flatten_gt_flags, 0)
        valid_index = gt_flags_targets.nonzero(as_tuple=False)
        flatten_bboxes = flatten_bboxes[gt_flags_targets==1]
        flatten_objectness = flatten_objectness[gt_flags_targets==1]
        flatten_cls_preds = flatten_cls_preds[gt_flags_targets==1]                
        pos_masks = [pos_masks[i] for i in valid_index]
        cls_targets = [cls_targets[i] for i in valid_index]
        obj_targets = [obj_targets[i] for i in valid_index]
        bbox_targets = [bbox_targets[i] for i in valid_index]
        ### delete no valid data end ### 
        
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
            flatten_cls_preds.view(-1, self.num_classes_2d)[pos_masks],
            cls_targets) / num_total_samples

        loss_dict = dict(
            e2etlr_loss_cls = loss_cls,  e2etlr_loss_bbox = loss_bbox,  e2etlr_loss_obj = loss_obj)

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
            cls_target = cls_preds.new_zeros((0, self.num_classes_2d))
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
                               self.num_classes_2d) * pos_ious.unsqueeze(-1)
        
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
    
    def _get_tlr2d_attrs_target_single(self, priors, gt_shapes, gt_colors, gt_sub_flags, sampling_results):
        num_priors = priors.size(0)
        shape_target = priors.new_zeros((num_priors, self.lamp_dim*self.shape_dim))
        color_target = priors.new_zeros((num_priors, self.lamp_dim*self.color_dim))
        shape_flags_exists_target = priors.new_zeros((num_priors, self.lamp_dim*self.shape_dim))
        color_flags_exists_target = priors.new_zeros((num_priors, self.lamp_dim*self.color_dim))

        if sampling_results is None:
            return shape_target, color_target, shape_flags_exists_target, color_flags_exists_target
        
        gt_shapes = gt_shapes.to(torch.int64)
        responsible_shapes = gt_shapes[sampling_results.pos_assigned_gt_inds]
        shape_target[sampling_results.pos_inds] = responsible_shapes

        gt_colors = gt_colors.to(torch.int64)
        responsible_colors = gt_colors[sampling_results.pos_assigned_gt_inds]
        color_target[sampling_results.pos_inds] = responsible_colors

        gt_sub_flags = gt_sub_flags.to(torch.int64)
        shape_flags_exists = torch.repeat_interleave(gt_sub_flags, repeats=self.shape_dim, dim=1)
        shape_flags_exists_target[sampling_results.pos_inds] = shape_flags_exists[sampling_results.pos_assigned_gt_inds]
        color_flags_exists = torch.repeat_interleave(gt_sub_flags, repeats=self.color_dim, dim=1)
        color_flags_exists_target[sampling_results.pos_inds] = color_flags_exists[sampling_results.pos_assigned_gt_inds]

        return shape_target, color_target, shape_flags_exists_target, color_flags_exists_target

    def _get_tlr2d_attrs(self, shape_preds, color_preds, gt_shapes, gt_colors, gt_sub_flags, scattered_priors, sampling_results, pos_masks, num_total_samples):
        num_imgs = shape_preds[0].size(0)
        shape_target, color_target, shape_flags_exists_target, color_flags_exists_target = multi_apply(
            self._get_tlr2d_attrs_target_single, scattered_priors, gt_shapes, gt_colors, gt_sub_flags, sampling_results)
        flatten_shape_preds = [shape_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.lamp_dim*self.shape_dim) 
                                    for shape_pred in shape_preds]
        flatten_color_preds = [color_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.lamp_dim*self.color_dim) 
                                    for color_pred in color_preds]

        flatten_shape_preds = torch.cat(flatten_shape_preds, dim=1).view(-1, self.lamp_dim*self.shape_dim)
        flatten_color_preds = torch.cat(flatten_color_preds, dim=1).view(-1, self.lamp_dim*self.color_dim)
        shape_flags_exists_target = torch.cat(shape_flags_exists_target, 0).view(-1, self.lamp_dim*self.shape_dim)
        color_flags_exists_target = torch.cat(color_flags_exists_target, 0).view(-1, self.lamp_dim*self.color_dim)

        shape_target = torch.cat(shape_target, 0)
        color_target = torch.cat(color_target, 0)
        shape_num_total_flags = max(torch.sum(shape_flags_exists_target), 1)
        color_num_total_flags = max(torch.sum(color_flags_exists_target), 1)

        loss_shape = self.loss_shape(
            flatten_shape_preds, shape_target, weight=shape_flags_exists_target) / shape_num_total_flags
        loss_color = self.loss_color(
            flatten_color_preds, color_target, weight=color_flags_exists_target) / color_num_total_flags
        loss_dict = dict(loss_shape = loss_shape, loss_color = loss_color)
        return loss_dict
    

    def get_decode(self,
                  bc_pred, 
                  ta_pred, 
                  lf_pred, 
                  st_pred, 
                  ri_pred,
                    **kwargs):
        bc_pred = torch.softmax(bc_pred, dim=1) 
        ta_pred = torch.softmax(ta_pred, dim=1)
        lf_pred = torch.softmax(lf_pred, dim=1) 
        st_pred = torch.softmax(st_pred, dim=1) 
        ri_pred = torch.sigmoid(ri_pred)
        return [bc_pred, ta_pred, lf_pred, st_pred, ri_pred]
    
    def get_bboxes(self,
                   cls_scores,
                   bbox_preds,
                   objectnesses,
                   shape_preds=None,
                   color_preds=None,
                   img_metas=None,
                   cfg=None,
                   rescale=False,
                   crop_offset=False,
                   ):
        assert len(cls_scores) == len(bbox_preds) == len(objectnesses)
        cfg = self.test_cfg if cfg is None else cfg

        num_imgs = cls_scores[0].shape[0]
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes, cls_scores[0].device, with_stride=True)
        
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                  self.num_classes_2d)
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
            # scale_factors = [img_meta['scale_factor'] for img_meta in img_metas]
            scale_factors = [value[0] for value in img_metas['scale_factor']]
            flatten_bboxes[..., :4] /= flatten_bboxes.new_tensor(
                scale_factors).unsqueeze(1)
        
        if crop_offset:
            # bbox_offset = [img_meta['bbox_offset'] for img_meta in img_metas]
            bbox_offset = [value[0] for value in img_metas['bbox_offset']]
            flatten_bboxes  += flatten_bboxes.new_tensor(bbox_offset).unsqueeze(1)
    
        # flatten_shape_preds  = [
        #     shape_pred.permute(0, 2, 3, 1).reshape(
        #         num_imgs, -1,  self.lamp_dim * self.shape_dim)
        #     for shape_pred in shape_preds]

        # flatten_color_preds = [
        #     color_pred.permute(0, 2, 3, 1).reshape(
        #         num_imgs, -1,  self.lamp_dim * self.color_dim)
        #     for color_pred in color_preds]      

        # flatten_shape_preds = torch.cat(flatten_shape_preds, dim=1).sigmoid()
        # flatten_color_preds = torch.cat(flatten_color_preds, dim=1).sigmoid()

        result_list = []
        for img_id in range(num_imgs):
            ### 获取每个图像的预测结果 ###
            single_cls_scores = flatten_cls_scores[img_id]
            single_score_factor = flatten_objectness[img_id]
            single_bboxes = flatten_bboxes[img_id]
            # single_shape_preds = flatten_shape_preds[img_id]
            # single_color_preds = flatten_color_preds[img_id]

            ### 获取正样本点 ###
            single_cls_scores_max, single_cls_scores_label = torch.max(single_cls_scores, 1)
            valid_mask = (single_score_factor * single_cls_scores_max) >= cfg.score_tlr_thr

            ### 通过正样本点获取对应预测值 ###
            bboxes = single_bboxes[valid_mask]
            scores = single_cls_scores_max[valid_mask] * single_score_factor[valid_mask]
            labels = single_cls_scores_label[valid_mask]
            # shape_preds = single_shape_preds[valid_mask]
            # color_preds = single_color_preds[valid_mask]
            
            ### nms处理获取预测值 ###
            result = []
            if labels.numel() == 0:
                result.append(bboxes)
                result.append(scores)
                # result.append(shape_preds)
                # result.append(color_preds)
                result = torch.cat(result, dim=-1)
                result_list.append([result, labels])
            else:
                dets, keep = batched_nms(bboxes, scores, labels, cfg.nms)
                # decode shape #
                # shape_saves = shape_preds[keep]
                # shape_object_list = []
                # for shape_save in shape_saves:
                #     # 分割 shape_save 成多个块
                #     grouped_shapes = shape_save.split(self.shape_dim, dim=0)
                #     shape_labels = []
                #     shape_scores = []
                #     for shape_value in grouped_shapes:
                #         shape_scores_max, shape_label = torch.max(shape_value, dim=0)
                #         # 检查 shape_scores_max 是否小于 score_tlr_thr，如果是则将其设置为 -1
                #         shape_label = torch.where(shape_scores_max < cfg.score_tlr_thr, torch.tensor(-1.0, device=shape_scores_max.device), shape_label.float())
                #         shape_labels.append(shape_label)
                #         shape_scores.append(shape_scores_max)
                #     # 将所有的 shape_label 和 shape_scores_max 拼接在一起
                #     shape_labels = torch.stack(shape_labels)
                #     shape_scores = torch.stack(shape_scores)
                #     # 将 shape_labels 和 shape_scores 合并成一个 Tensor，并展平
                #     combined_tensor = torch.stack([shape_labels, shape_scores], dim=1).view(-1)
                #     shape_object_list.append(combined_tensor)
                # # 将所有的 shape_list 拼接成最终的结果
                # shape_object_list = torch.stack(shape_object_list, dim=0)

                # # decode color #
                # color_object_list = []
                # color_saves = color_preds[keep]
                # for color_save in color_saves:
                #     # 分割 color_saves 成多个块
                #     grouped_colors = color_save.split(self.color_dim, dim=0)
                #     color_labels = []
                #     color_scores = []
                #     for color_value in grouped_colors:
                #         color_scores_max, color_label = torch.max(color_value, dim=0)
                #         # 检查 color_scores_max 是否小于 score_tlr_thr，如果是则将其设置为 -1
                #         color_label = torch.where(color_scores_max < cfg.score_tlr_thr, torch.tensor(-1.0, device=color_scores_max.device), color_label.float())
                #         color_labels.append(color_label)
                #         color_scores.append(color_scores_max)
                #     # 将所有的 color_labels 和 color_scores_max 拼接在一起
                #     color_labels = torch.stack(color_labels)
                #     color_scores = torch.stack(color_scores)
                #     # 将 shape_labels 和 shape_scores 合并成一个 Tensor，并展平
                #     combined_tensor = torch.stack([color_labels, color_scores], dim=1).view(-1)
                #     color_object_list.append(combined_tensor)
                # 将所有的 shape_list 拼接成最终的结果
                # color_object_list = torch.stack(color_object_list, dim=0)
                result.append(dets)
                # result.append(shape_object_list)
                # result.append(color_object_list)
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
                   shape_preds,
                   color_preds,
                    ):
        num_imgs = cls_scores[0].shape[0]
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]

        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes, cls_scores[0].device, with_stride=True)
        
        # flatten cls_scores, bbox_preds and objectness
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(-1, featmap_sizes[i][0]*featmap_sizes[i][1],
                                                self.num_classes_2d)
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

        flatten_shape_preds  = [
            shape_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1,  self.lamp_dim * self.shape_dim)
            for shape_pred in shape_preds]

        flatten_color_preds = [
            color_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1,  self.lamp_dim * self.color_dim)
            for color_pred in color_preds]      

        flatten_shape_preds = torch.cat(flatten_shape_preds, dim=1).sigmoid()
        flatten_color_preds = torch.cat(flatten_color_preds, dim=1).sigmoid()

        return [flatten_cls_scores, flatten_bboxes, flatten_objectness, flatten_shape_preds, flatten_color_preds]
        
