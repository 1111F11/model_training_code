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


@HEADS.register_module()
class E2ELightFormerHeadv3(HozonBaseDenseHead, BBoxTestMixin):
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
                 loss_interframe = dict(type='L1Loss',loss_weight=1.0),
                 label_smoothing_value = False,
                #  loss_cls_ri=dict(
                #     type='CrossEntropyLoss',
                #     use_sigmoid=False,
                #     reduction='mean',
                #     loss_weight=1.0),                 
                 task_name = 'e2etlr',
                     ):
        super(E2ELightFormerHeadv3, self).__init__()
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
                nn.Conv2d(self.down_conv_channles[0], self.down_conv_channles[0]*2, 3, 1 , 1), 
                nn.BatchNorm2d(self.down_conv_channles[0]*2),
                nn.ReLU(),
                nn.Conv2d(self.down_conv_channles[0]*2,self.down_conv_channles[1], 3, 1, 1 ),
                nn.BatchNorm2d(self.down_conv_channles[1])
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
        # self.ri_head = nn.Sequential(
        #     nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1]),
        #     nn.ReLU(),
        #     nn.Linear(self.decoder_mlp_channles[1], self.decoder_mlp_channles[1])
        # )
        # self.ri_head_class = nn.Sequential(
        #     nn.Linear(self.decoder_mlp_channles[1], self.num_classes[4]),
        # )
        self.loss_cls_bc = build_loss(loss_cls_bc)        
        self.loss_cls_ta = build_loss(loss_cls_ta)        
        self.loss_cls_lf = build_loss(loss_cls_lf)        
        self.loss_cls_st = build_loss(loss_cls_st)
        self.loss_interframe = build_loss(loss_interframe)
        self.loss_inter_frame_name = ['loss_interframe_1', 'loss_interframe_2', 'loss_interframe_3', 'loss_interframe_4']

        # self.loss_cls_ri = build_loss(loss_cls_ri)        
        self.label_smoothing_value = label_smoothing_value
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
            bc_pred = self.bc_head_class(bc_output)
            ta_pred = self.ta_head_class(ta_output)
            lf_pred = self.lf_head_class(lf_output)
            st_pred = self.st_head_class(st_output)
            model_pred_lists.append([bc_pred, ta_pred, lf_pred, st_pred])
        return model_pred_lists

        
    
    @force_fp32(apply_to=('model_pred_lists'))
    def loss(self,
             model_pred_lists,
             gt_labels,
             img_metas,
             **kwargs):
        # last frame pred compute loss
        gt_labels = torch.stack(gt_labels, dim=0)
        bc_pred, ta_pred, lf_pred, st_pred =  model_pred_lists[-1]
        bc_label = gt_labels[:,self.bc_label_index].to(torch.int64)
        bc_loss = self.loss_cls_bc(bc_pred, bc_label)
        ta_label = gt_labels[:,self.ta_label_index].to(torch.int64)
        ta_weight = torch.zeros_like(ta_label)
        ta_weight[ta_label != -1] = 1
        ta_label[ta_label == -1] = 0
        ta_one_hot_label = F.one_hot(ta_label, num_classes=self.ta_num_classes).float()
        ta_smooth_label = self.label_smoothing(ta_one_hot_label.clone())
        ta_loss = self.loss_cls_ta(ta_pred, ta_smooth_label, ta_weight)
        lf_label = gt_labels[:,self.lf_label_index].to(torch.int64)
        lf_weight = torch.zeros_like(lf_label)
        lf_weight[lf_label != -1] = 1
        lf_label[lf_label == -1] = 0
        lf_one_hot_label = F.one_hot(lf_label, num_classes=self.lf_num_classes).float()
        lf_smooth_label = self.label_smoothing(lf_one_hot_label.clone())
        lf_loss = self.loss_cls_lf(lf_pred, lf_smooth_label, lf_weight)
        st_label = gt_labels[:,self.st_label_index].to(torch.int64)
        st_weight = torch.zeros_like(st_label)
        st_weight[st_label != -1] = 1
        st_label[st_label == -1] = 0
        st_one_hot_label = F.one_hot(st_label, num_classes=self.st_num_classes).float()
        st_smooth_label = self.label_smoothing(st_one_hot_label.clone())
        st_loss = self.loss_cls_st(st_pred, st_smooth_label, st_weight)
        loss_dict = dict()
        loss_dict.update(bc_loss = bc_loss, ta_loss = ta_loss, lf_loss = lf_loss, st_loss = st_loss)
        for pred_index, model_pred in enumerate(model_pred_lists[:-1]):
            bc_pred_currnet, ta_pred_currnet, lf_pred_currnet, st_pred_currnet = model_pred
            bc_pred_latter, ta_pred_latter, lf_pred_latter, st_pred_latter = model_pred_lists[pred_index+1]
            interframe_bc_loss = self.loss_interframe(F.softmax(bc_pred_currnet, dim=1), F.softmax(bc_pred_latter, dim=1))  
            interframe_ta_loss = self.loss_interframe(F.softmax(ta_pred_currnet, dim=1), F.softmax(ta_pred_latter, dim=1))  
            interframe_lf_loss = self.loss_interframe(F.softmax(lf_pred_currnet, dim=1), F.softmax(lf_pred_latter, dim=1))  
            interframe_st_loss = self.loss_interframe(F.softmax(st_pred_currnet, dim=1), F.softmax(st_pred_latter, dim=1))
            loss_interframe = (interframe_bc_loss + interframe_ta_loss + interframe_lf_loss + interframe_st_loss)
            loss_dict[self.loss_inter_frame_name[pred_index]] = loss_interframe
        return loss_dict

    def get_decode(self,
                  model_pred_lists,
                    **kwargs):
        model_pred_list = model_pred_lists[-1]
        bc_pred, ta_pred, lf_pred, st_pred = model_pred_list
        bc_pred = F.softmax(bc_pred, dim=1) 
        ta_pred = F.softmax(ta_pred, dim=1)
        lf_pred = F.softmax(lf_pred, dim=1) 
        st_pred = F.softmax(st_pred, dim=1) 
        # ri_pred = F.softmax(ri_pred, dim=1) 
        
        return [bc_pred, ta_pred, lf_pred, st_pred]

    
    def get_bboxes(self,**kwargs):
        pass

    
        