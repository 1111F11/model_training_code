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
class Hozontlrheade2erandom(HozonBaseDenseHead, BBoxTestMixin):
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
                 loss_compute_index = False
                     ):
        super(Hozontlrheade2erandom, self).__init__()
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
    
    def forward_train(self,
                      x,
                      img_metas,
                      gt_labels=None,
                      sizeinfo=None,
                      **kwargs):
        outs = self(x, sizeinfo)
        # loss_inputs = outs + (gt_labels, img_metas)
        losses = self.loss(outs, gt_labels, img_metas, **kwargs)
        return losses

    def label_smoothing(self, label):
        if self.label_smoothing_value == False:
            return label
        else:
            label[label == 1] = 1 - self.label_smoothing_value
            label[label == 0] =  self.label_smoothing_value / (len(label) - 1)
        return label
    
    def forward(self, x_feature, sizeinfo):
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
        return model_pred_lists
    

    def loss(self,
             model_pred_lists,
             gt_labels,
             img_metas,
             **kwargs):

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
        
        ### loss compute ###
        loss_indexs = []
        loss_indexs.append(self.loss_compute_index[0])
        frame_num = len(bc_pred_list)

        if random.uniform(0, 1) < self.loss_compute_index[2]:
            for loss_index in range(self.loss_compute_index[0]+self.loss_compute_index[1], frame_num+1, self.loss_compute_index[1]):
                loss_indexs.append(loss_index)
            bc_loss = sum([self.loss_cls_bc(bc_pred_value, bc_label) for index, bc_pred_value in enumerate(bc_pred_list) if index+1 in loss_indexs])
            bc_loss = sum([self.loss_cls_bc(bc_pred_value, bc_label) for index, bc_pred_value in enumerate(bc_pred_list) if index+1 in loss_indexs])
            ta_loss = sum([self.loss_cls_ta(ta_pred_value, ta_label, ta_weight) for index, ta_pred_value in enumerate(ta_pred_list) if index+1 in loss_indexs])
            lf_loss = sum([self.loss_cls_lf(lf_pred_value, lf_label, lf_weight) for index, lf_pred_value in enumerate(lf_pred_list) if index+1 in loss_indexs])
            st_loss = sum([self.loss_cls_st(st_pred_value, st_label, st_weight) for index, st_pred_value in enumerate(st_pred_list) if index+1 in loss_indexs])
            ri_loss = sum([self.loss_cls_ri(ri_pred_value, ri_label, ri_weight) for index, ri_pred_value in enumerate(ri_pred_list) if index+1 in loss_indexs])
            loss_dict = dict()
            loss_dict.update(bc_loss = bc_loss, ta_loss = ta_loss, lf_loss = lf_loss, st_loss = st_loss, ri_loss = ri_loss)
            return loss_dict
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
    
    def get_bboxes(self,**kwargs):
        pass

    
        