from typing import Any, Dict, List, Optional, Tuple, Union
import json
import os
import torch
from torch import nn
from torch.nn import functional as F
from mmcv.cnn import ConvModule
import mmdet
import numpy as np
import glob
import datetime
import cv2

from mmdet3d.registry import MODELS
from tools.data_utils.hozon_data_script.utils import tos_utils

from .coordinate_transform import coarse_to_fine_coordinates, coarse_to_fine_coordinates_flat

from .focal_loss import FocalLoss
from .dice_loss import DiceLoss
from .lovasz_loss import LovaszLoss

BINARY_MODE = "binary"
MULTICLASS_MODE = "multiclass"
MULTILABEL_MODE = "multilabel"

occ_map_color = {
    -1: (0, 0, 0),
    0: (128, 128, 128),   # 未知
    1: (240, 252, 255),   # 路面  雪白
    2: (255, 33, 33),     # 交通栅栏 红色
    3: (240, 194, 57),    # 路沿(Roadside), 浅黄色
    4: (0, 229, 0),       # 自然(Nature), 绿色
    5: (80, 97, 109),     # 影响行驶其他凸起物, 墨色
    6: (158, 217,   0),   # 人行道(Sidewalk)，葱绿
    7: (255, 164, 0),     # vehicle, 橙黄
    8: (141, 75, 187),    # pedestrian, 紫色
    9: (115, 151, 171),   # bicyclist, 苍青
    10: (149, 85, 57)}    # trafficbarrier, 赭色
        
@MODELS.register_module()
class BevSegHeadCTFHeightRoadSide(nn.Module):
    def __init__(
        self,
        in_channels=None,
        up_strides=None,
        nclasses=None,
        height_norm=[0.0, 8.0],
        loss_height=None,
        loss_class=None,
        loss_class_roadside=None,
        loss_weight=[1.0, 1.0, 1.0],
        loss_gamma=2.0,
        loss_weight_roadside=None,
        final_occ_size=[512, 1440, 8],
        save_img=False,
        use_dilation=False,
        output_path=None,
        pc_range=None,
        voxel_size=None
    ) -> None:
        super(BevSegHeadCTFHeightRoadSide, self).__init__()
        self.tos_data_handler = tos_utils.TosDataHandler()
        self.in_channels = in_channels
        self.nclasses = nclasses
        self.height_norm = height_norm
        self.loss_weight = loss_weight
        self.loss_weight_roadside = loss_weight_roadside
        self.save_img = save_img
        self.up_strides = up_strides
        self.empty_idx = 0
        self.final_occ_size = final_occ_size
        self.output_path = output_path
        self.pc_range=pc_range
        self.voxel_size = voxel_size
        if self.output_path is not None:
            if os.path.exists(self.output_path):
                os.system(f"rm -rf {self.output_path}")
            os.makedirs(self.output_path, exist_ok=True)
        
        dilation = 2 if use_dilation else 1
        padding = 2 if use_dilation else 1
        deblocks = []
        classifiers = []
        roadside_classifiers =[]
        out_channels = in_channels
        for i, stride in enumerate(up_strides):
            in_channels = out_channels
            if i > 0:
                break

            out_channels = in_channels // 2
            conv_layer = nn.Sequential(
                ConvModule(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                    conv_cfg=(dict(type='Conv2d')),
                    ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type="ReLU")),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    dilation=dilation,
                    padding=padding,
                    conv_cfg=(dict(type='Conv2d')),
                    ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type="ReLU")),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                    conv_cfg=(dict(type='Conv2d')),
                    ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type="ReLU"))
            )

            conv_classifier = nn.Sequential(
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                    conv_cfg=(dict(type='Conv2d')),
                    ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type="ReLU")),
                nn.Conv2d(
                    out_channels,
                    nclasses,
                    kernel_size=1,
                    padding=0))
            
            conv_classifier_roadside = nn.Sequential(
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                    conv_cfg=(dict(type='Conv2d')),
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type="ReLU")),
                nn.Conv2d(
                    out_channels,
                    2,
                    kernel_size=1,
                    padding=0))
            
            deblocks.append(conv_layer)
            classifiers.append(conv_classifier)
            roadside_classifiers.append(conv_classifier_roadside)
            
        self.deblocks = nn.ModuleList(deblocks)
        self.classifiers = nn.ModuleList(classifiers)
        self.roadside_classifiers  = nn.ModuleList(roadside_classifiers)  # 路沿识别, 粗粒度

        upsample_blocks = [nn.Sequential(
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=up_strides[-1],
                stride=up_strides[-1],
                padding=0,
                bias=False,
                conv_cfg=(dict(type='ConvTranspose2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                dilation=dilation,
                padding=padding,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
        )]
        self.upsamples = nn.ModuleList(upsample_blocks)

        fine_classifier = [nn.Sequential(
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            nn.Conv2d(
                out_channels,
                nclasses,
                kernel_size=1,
                padding=0)
        )]
        
        fine_classifier_roadside = [nn.Sequential(
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            nn.Conv2d(
                out_channels,
                2,
                kernel_size=1,
                padding=0))]
        self.classifiers_fine = nn.ModuleList(fine_classifier)
        self.fine_classifier_roadside = nn.ModuleList(fine_classifier_roadside)  # 路沿识别, 细粒度

        fine_height = [nn.Sequential(
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            nn.Conv2d(
                out_channels,
                1,
                kernel_size=1,
                padding=0)
        )]
                
        fine_height_roadside = [nn.Sequential(
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            nn.Conv2d(
                out_channels,
                1,
                kernel_size=1,
                padding=0))]
        
        self.height_fine = nn.ModuleList(fine_height)
        self.roadside_height_fine = nn.ModuleList(fine_height_roadside)

        if loss_height.type == "bceloss":
            self.loss_func_height_fine = nn.BCELoss(reduce='none')
            self.loss_func_height_fine_roadside = nn.BCELoss(reduce='none')
        else:
            self.loss_func_height_fine = MODELS.build(loss_height)
            self.loss_func_height_fine_roadside = MODELS.build(loss_height)
        
        # 多分类
        assert loss_class is not None
        if isinstance(loss_class.type, list):
            self.loss_class_types = loss_class.type
        else:
            self.loss_class_types = [loss_class.type]
        if isinstance(loss_class.type, list):
            self.loss_class_weight = loss_class.loss_weight
        else:
            self.loss_class_weight = [loss_class.loss_weight]

        self.loss_instances = []
        self.loss_instances_fine = []
        for loss_class_type in self.loss_class_types:
            if loss_class_type == "FocalLoss":
                loss_func_class = FocalLoss(
                    weight=torch.tensor(loss_class['class_weight']).to('cuda').cuda(),
                    gamma=torch.tensor(loss_class['loss_gamma']).to('cuda').cuda(),
                    reduction='none')
                loss_func_class_fine = FocalLoss(
                    weight=torch.tensor(loss_class['class_weight']).to('cuda').cuda(),
                    gamma=torch.tensor(loss_class['loss_gamma']).to('cuda').cuda(),
                    reduction='none')
            elif loss_class_type == "CrossEntropyLoss":
                loss_func_class = nn.CrossEntropyLoss(
                    weight=torch.tensor(loss_class['class_weight']),
                    reduction='none')
                loss_func_class_fine = nn.CrossEntropyLoss(
                    weight=torch.tensor(loss_class['class_weight']),
                    reduction='none')
            elif loss_class_type == "DiceLoss":
                loss_func_class = DiceLoss(
                    weight=torch.tensor(loss_class['class_weight']).to('cuda').cuda(),
                    reduction='none')
                loss_func_class_fine = DiceLoss(
                    weight=torch.tensor(loss_class['class_weight']).to('cuda').cuda(),
                    reduction='none')
            elif loss_class_type == "LovaszLoss":
                loss_func_class = LovaszLoss(
                    MULTICLASS_MODE, 
                    weight=torch.tensor(loss_class['class_weight']).to('cuda').cuda(),
                    ignore_index=loss_class['ignore_index'],
                    per_image=True)
                loss_func_class_fine = LovaszLoss(
                    MULTICLASS_MODE, 
                    weight=torch.tensor(loss_class['class_weight']).to('cuda').cuda(),
                    ignore_index=loss_class['ignore_index'],
                    per_image=True)
            self.loss_instances.append(loss_func_class)
            self.loss_instances_fine.append(loss_func_class_fine)

        # 路沿二分类
        assert loss_class_roadside is not None
        if isinstance(loss_class_roadside.type, list):
            self.loss_class_roadside_types = loss_class_roadside.type
        else:
            self.loss_class_roadside_types = [loss_class_roadside.type]
        if isinstance(loss_class_roadside.type, list):
            self.loss_class_roadside_weight = loss_class_roadside.loss_weight
        else:
            self.loss_class_roadside_weight = [loss_class_roadside.loss_weight]

        self.loss_roadside_instances = []
        self.loss_roadside_instances_fine = []
        for loss_class_roadside_type in self.loss_class_roadside_types:
            if loss_class_roadside_type == "FocalLoss":
                loss_func_class = FocalLoss(
                    weight=torch.tensor(loss_class_roadside['class_weight']).to('cuda').cuda(),
                    gamma=torch.tensor(loss_class_roadside['loss_gamma']).to('cuda').cuda(),
                    reduction='none')
                loss_func_class_fine = FocalLoss(
                    weight=torch.tensor(loss_class_roadside['class_weight']).to('cuda').cuda(),
                    gamma=torch.tensor(loss_class_roadside['loss_gamma']).to('cuda').cuda(),
                    reduction='none')
            elif loss_class_roadside_type == "CrossEntropyLoss":
                loss_func_class = nn.CrossEntropyLoss(
                    weight=torch.tensor(loss_class_roadside['class_weight']),
                    reduction='none')
                loss_func_class_fine = nn.CrossEntropyLoss(
                    weight=torch.tensor(loss_class_roadside['class_weight']),
                    reduction='none')
            elif loss_class_roadside_type == "DiceLoss":
                loss_func_class = DiceLoss(
                    weight=torch.tensor(loss_class_roadside['class_weight']).to('cuda').cuda(),
                    reduction='none')
                loss_func_class_fine = DiceLoss(
                    weight=torch.tensor(loss_class_roadside['class_weight']).to('cuda').cuda(),
                    reduction='none')
            elif loss_class_roadside_type == "LovaszLoss":
                loss_func_class = LovaszLoss(
                    MULTICLASS_MODE, 
                    weight=torch.tensor(loss_class_roadside['class_weight']).to('cuda').cuda(),
                    # ignore_index=loss_class_roadside['ignore_index'],
                    per_image=True)
                loss_func_class_fine = LovaszLoss(
                    MULTICLASS_MODE, 
                    weight=torch.tensor(loss_class_roadside['class_weight']).to('cuda').cuda(),
                    # ignore_index=loss_class_roadside['ignore_index'],
                    per_image=True)
            self.loss_roadside_instances.append(loss_func_class)
            self.loss_roadside_instances_fine.append(loss_func_class_fine)
        
        self.use_dist_mask = True if loss_class.get('use_dist_mask') else False
        if self.use_dist_mask:
            W = 64
            H = 180
            downsample_ratio = 4
            self.dist_mask = self.gen_dist_mask(W * downsample_ratio, H * downsample_ratio)
            self.dist_mask = torch.from_numpy(self.dist_mask).cuda()
            self.dist_mask_downsample = self.gen_dist_mask(W, H)
            self.dist_mask_downsample = torch.from_numpy(self.dist_mask_downsample).cuda()

    def gen_dist_mask(self, rows_fine, cols_fine):
        # 生成一个按照距离的mask，车体中心点为0.5，最远处点为1
        center = np.array([rows_fine / 2, cols_fine * 64 / (64 + 152)])
        dist_mask = np.ones((rows_fine, cols_fine))
        max = 10
        min = 0.5
        max_dist = np.linalg.norm(np.array([rows_fine, cols_fine]) - center, ord=2)

        for row in range(rows_fine):
            for col in range(cols_fine):
                dist_mask[row, col] = np.linalg.norm(np.array([row, col]) - center, ord=2) * (max - min) / max_dist + min
        return dist_mask

    def get_raw_targets(self, batch_data_samples, pred):
        label_c = []
        label_h = []
        mask_weight = []
        N, C, H, W = pred.shape
        for data_sample in batch_data_samples:
            if 'gt_pts_seg' in data_sample and 'pts_semantic_mask' in data_sample.gt_pts_seg and data_sample.gt_pts_seg['pts_semantic_mask'].shape[-1] == 2:   
                label_c.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,0:1].permute(2, 1, 0))
                h_height = data_sample.gt_pts_seg['pts_semantic_mask'][:,:,1:2]
                label_h.append(h_height.permute(2, 1, 0))
                mask_weight.append(torch.tensor([1], dtype=torch.long).to('cuda').cuda())
            else:
                label_c.append(pred.new_full((1, H, W), 0, dtype=torch.long))  #[512, 1440, 8]
                label_h.append(pred.new_full((1, H, W), 0, dtype=torch.float32))
                mask_weight.append(torch.tensor([0], dtype=torch.long).to('cuda').cuda())

        label_c = torch.cat(label_c, dim=0).to(torch.long)
        label_c[label_c >= self.nclasses] = 0
        label_c[label_c < 0] = 0
        label_h = torch.cat(label_h, dim=0)
        
        label_h = label_h.clamp(min=self.height_norm[0], max=self.height_norm[1])
        label_h = (label_h - self.height_norm[0]) / (self.height_norm[1] - self.height_norm[0])
        
        mask_weight = torch.cat(mask_weight, dim=0).reshape((N, 1, 1))

        return label_c, label_h, mask_weight
    
    def get_raw_targets_roadside(self, batch_data_samples, pred):
        label_c = []
        label_h = []
        mask_weight = []
        N, C, H, W = pred.shape
        for data_sample in batch_data_samples:
            if 'gt_pts_seg' in data_sample and 'pts_semantic_mask' in data_sample.gt_pts_seg and data_sample.gt_pts_seg['pts_semantic_mask'].shape[-1] == 3:
                label_c.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,0:1].permute(2, 1, 0))
                h_height = data_sample.gt_pts_seg['pts_semantic_mask'][:,:,1:2]
                label_h.append(h_height.permute(2, 1, 0))
                mask_weight.append(torch.tensor([1], dtype=torch.long).to('cuda').cuda())
            else:
                label_c.append(pred.new_full((1, H, W), 0, dtype=torch.long))  #[512, 1440, 8]
                label_h.append(pred.new_full((1, H, W), 0, dtype=torch.float32))
                mask_weight.append(torch.tensor([0], dtype=torch.long).to('cuda').cuda())

        label_c = torch.cat(label_c, dim=0).to(torch.long)
        
        label_h = torch.cat(label_h, dim=0)
        label_h = label_h.clamp(min=self.height_norm[0], max=self.height_norm[1])
        label_h = (label_h - self.height_norm[0]) / (self.height_norm[1] - self.height_norm[0])
        
        label_h[label_c >= 2] = 0
        label_h[label_c < 0] = 0
        
        label_c[label_c >= 2] = 0
        label_c[label_c < 0] = 0
        
        mask_weight = torch.cat(mask_weight, dim=0).reshape((N, 1, 1))

        return label_c, label_h, mask_weight
    
    def get_raw_targets_from_npy(self, batch_data_samples):
        res_label_c, res_label_h = [], []
        for b in range(len(batch_data_samples)):
            data_sample = batch_data_samples[b]
            meta_info = data_sample.metainfo
            if 'pts_semantic_mask_path' in meta_info:
                pts_semantic_mask_path = meta_info['pts_semantic_mask_path']

                if ":" in pts_semantic_mask_path:
                    occ_label = torch.from_numpy(self.tos_data_handler.read_npy(pts_semantic_mask_path))
                else:
                    occ_label = torch.from_numpy(np.load(str(pts_semantic_mask_path)))
            elif 'gt_pts_seg' in data_sample and 'pts_semantic_mask' in data_sample.gt_pts_seg:
                data_sample.gt_pts_seg['pts_semantic_mask']
                occ_label = data_sample.gt_pts_seg['pts_semantic_mask'].cpu()
            else:
                return None, None
            
            label_c  = occ_label[:,:,0:1].permute(2, 1, 0).unsqueeze(dim=0).to(torch.long)
            label_h  = occ_label[:,:,1:2].permute(2, 1, 0).unsqueeze(dim=0)
            
            res_label_c.append(label_c)
            res_label_h.append(label_h)
        res_label_c = torch.cat(res_label_c, dim=0)
        res_label_h = torch.cat(res_label_h, dim=0)

        return res_label_c, res_label_h

    def forward(self, feats):
        #feats[0] = feats[0].unsqueeze(-1)    # TODO B C W H D dims defined in lifting

        # coarse grain
        x = self.deblocks[0](feats[0])
        coarse_occ = self.classifiers[0](x)
        coarse_roadside = self.roadside_classifiers[0](x)

        #if self.up_strides[-1] > 1:
        x_fine = self.upsamples[0](x)
        fine_occ = self.classifiers_fine[0](x_fine)
        fine_height = self.height_fine[0](x_fine)
        fine_height = fine_height.sigmoid()
        
        fine_roadside = self.fine_classifier_roadside[0](x_fine)
        fine_roadside_height = self.roadside_height_fine[0](x_fine)
        fine_roadside_height = fine_roadside_height.sigmoid()

        res = {
            'output_voxels': coarse_occ,
            'output_voxels_fine': fine_occ,
            'output_height_fine': fine_height,
            'output_roadside_coarse': coarse_roadside,
            'output_roadside_fine': fine_roadside,
            'output_roadside_height_fine': fine_roadside_height
        }

        return res
    
    def down_featuremap(self, input, ratio, B, C, W, H):
        out = input.reshape(B, W, ratio, H, ratio).permute(0, 1, 3, 2, 4).reshape(B, W, H, ratio**2)
        out = torch.mode(out, dim=-1)[0]
        
        return out
    
    def loss_occ(self, outs, batch_data_samples):
        output_voxels = outs['output_voxels']
        pred_c = output_voxels[:, 0:self.nclasses, :, :]
        B, C, W, H = pred_c.shape
        target_c, target_h, batch_weight = self.get_raw_targets(batch_data_samples, outs['output_voxels_fine'])

        downsample_ratio = target_c.shape[-2] // pred_c.shape[-2]
        if downsample_ratio > 1:
            label_c_coarse = self.down_featuremap(target_c, downsample_ratio, B, C, W, H)
            label_c_coarse = label_c_coarse.to(torch.long)
            # batch_weight_coarse = self.down_featuremap(batch_weight, downsample_ratio, B, C, W, H)

            loss_class = 0
            for idx, loss_func_class in enumerate(self.loss_instances):
                loss_class_tmp = loss_func_class(pred_c, label_c_coarse)
                if "DiceLoss" == self.loss_class_types[idx] or "LovaszLoss" == self.loss_class_types[idx]:
                    batch_weight_1d = batch_weight.reshape((B, ))
                    loss_class_tmp = (loss_class_tmp * batch_weight_1d).mean()
                else:
                    if self.use_dist_mask:
                        loss_class_tmp = (loss_class_tmp * batch_weight * self.dist_mask_downsample).mean()
                    else:
                        loss_class_tmp = (loss_class_tmp * batch_weight).mean()
                loss_class += loss_class_tmp * self.loss_class_weight[idx]


        output_voxels = outs['output_voxels_fine']
        pred_c_fine = output_voxels[:, 0:self.nclasses, :, :]

        label_c_fine = target_c.to(torch.long)
        label_h_fine = target_h

        loss_class_fine = 0
        for idx, loss_func_class_fine in enumerate(self.loss_instances_fine):
            loss_class_fine_tmp = loss_func_class_fine(pred_c_fine, label_c_fine)
            if "DiceLoss" == self.loss_class_types[idx] or "LovaszLoss" == self.loss_class_types[idx]:
                batch_weight_1d = batch_weight.reshape((B, ))
                loss_class_fine_tmp = (loss_class_fine_tmp * batch_weight_1d).mean()
            else:
                if self.use_dist_mask:
                    loss_class_fine_tmp = (loss_class_fine_tmp * batch_weight * self.dist_mask).mean()
                else:
                    loss_class_fine_tmp = (loss_class_fine_tmp * batch_weight).mean()
            loss_class_fine += loss_class_fine_tmp * self.loss_class_weight[idx]
        
        # height
        pred_h_fine = outs['output_height_fine']
        label_h_fine = label_h_fine.unsqueeze(dim=1)
        loss_height_fine = self.loss_func_height_fine(pred_h_fine, label_h_fine)
        batch_weight_height = batch_weight.reshape((B, 1, 1, 1))
        loss_height_fine = (loss_height_fine * batch_weight_height).mean()
        
        return {"occ_coarse_class_loss": self.loss_weight[0] * loss_class,
                "occ_fine_class_loss"  : self.loss_weight[1] * loss_class_fine,
                "occ_fine_height_loss" : self.loss_weight[2] * loss_height_fine}
    
    def loss_roadside(self, outs, batch_data_samples):
        pred_c = outs['output_roadside_coarse']
        pred_c_fine = outs['output_roadside_fine']
        B, C, W, H = pred_c.shape
        target_c, target_h, batch_weight = self.get_raw_targets_roadside(batch_data_samples, pred_c_fine)

        downsample_ratio = target_c.shape[-2] // pred_c.shape[-2]
        if downsample_ratio > 1:
            label_c_coarse = self.down_featuremap(target_c, downsample_ratio, B, C, W, H)
            label_c_coarse = label_c_coarse.to(torch.long)
            # batch_weight_coarse = self.down_featuremap(batch_weight, downsample_ratio, B, C, W, H)

            loss_class = 0
            for idx, loss_func_class in enumerate(self.loss_roadside_instances):
                loss_class_tmp = loss_func_class(pred_c, label_c_coarse)
                if "DiceLoss" == self.loss_class_types[idx] or "LovaszLoss" == self.loss_class_types[idx]:
                    batch_weight_1d = batch_weight.reshape((B, ))
                    loss_class_tmp = (loss_class_tmp * batch_weight_1d).mean()
                else:
                    if self.use_dist_mask:
                        loss_class_tmp = (loss_class_tmp * batch_weight * self.dist_mask_downsample).mean()
                    else:
                        loss_class_tmp = (loss_class_tmp * batch_weight).mean()
                loss_class += loss_class_tmp * self.loss_class_roadside_weight[idx]

        label_c_fine = target_c.to(torch.long)
        label_h_fine = target_h

        loss_class_fine = 0
        for idx, loss_func_class_fine in enumerate(self.loss_roadside_instances_fine):
            loss_class_fine_tmp = loss_func_class_fine(pred_c_fine, label_c_fine)
            if "DiceLoss" == self.loss_class_roadside_types[idx] or "LovaszLoss" == self.loss_class_roadside_types[idx]:
                batch_weight_1d = batch_weight.reshape((B, ))
                loss_class_fine_tmp = (loss_class_fine_tmp * batch_weight_1d).mean()
            else:
                if self.use_dist_mask:
                    loss_class_fine_tmp = (loss_class_fine_tmp * batch_weight * self.dist_mask).mean()
                else:
                    loss_class_fine_tmp = (loss_class_fine_tmp * batch_weight).mean()
            loss_class_fine += loss_class_fine_tmp * self.loss_class_roadside_weight[idx]
        
        # height
        pred_h_fine = outs['output_roadside_height_fine']
        label_h_fine = label_h_fine.unsqueeze(dim=1)
        loss_height_fine = self.loss_func_height_fine_roadside(pred_h_fine, label_h_fine)
        batch_weight = batch_weight.reshape((B, 1, 1, 1))
        loss_height_fine = (loss_height_fine * batch_weight).mean()
        
        return {"occ_coarse_roadside_loss": self.loss_weight_roadside[0] * loss_class,
                "occ_fine_roadside_loss"  : self.loss_weight_roadside[1] * loss_class_fine,
                "occ_fine_roadside_height_loss" : self.loss_weight_roadside[2] * loss_height_fine}
        
    def loss(self, feats, batch_data_samples):
        outs = self.forward(feats)
        res_loss = {}
        res_loss.update(self.loss_occ(outs, batch_data_samples))
        res_loss.update(self.loss_roadside(outs, batch_data_samples))
        
        if self.save_img:
            pred_c_fine = outs['output_voxels_fine']
            pred_h_fine = outs['output_height_fine']
            
            pred_c_roadside_fine = outs['output_roadside_fine']
            pred_h_roadside_fine = outs['output_roadside_height_fine']
            target_c, target_h = self.get_raw_targets_from_npy(batch_data_samples)
            
            self.save_to_img(pred_c_fine, target_c, pred_h_fine, target_h, pred_c_roadside_fine, pred_h_roadside_fine, batch_data_samples)
        

        return res_loss
        
    
    def predict(self,
                feats,
                batch_data_samples,
                **kwargs):
        outs = self.forward(feats)
        pred_c_coarse = outs['output_voxels']
        pred_c_fine   = outs['output_voxels_fine']
        pred_h_fine   = outs['output_height_fine']
        pred_h_fine = pred_h_fine * (self.height_norm[1] - self.height_norm[0]) + self.height_norm[0]
        pred_c_roadside = outs['output_roadside_coarse']
        pred_c_roadside_fine = outs['output_roadside_fine']
        pred_h_roadside_fine = outs['output_roadside_height_fine']
        pred_h_roadside_fine = pred_h_roadside_fine * (self.height_norm[1] - self.height_norm[0]) + self.height_norm[0]
        
        B, C, W, H = pred_c_fine.shape
        target_c, target_h = self.get_raw_targets_from_npy(batch_data_samples)
        
        if target_c is not None:
            if self.save_img:
                self.save_to_img(pred_c_fine, target_c, pred_h_fine, target_h, pred_c_roadside_fine, pred_h_roadside_fine, batch_data_samples)
            if self.output_path is not None:
                self.save_results(pred_c_fine, target_c, pred_h_fine, target_h, pred_c_roadside_fine, pred_h_roadside_fine, batch_data_samples)
        
        res = []
        for i in range(len(batch_data_samples)):
            pred = {
                "output": pred_c_coarse[i].softmax(dim=0).detach().cpu().numpy(),
                "output_fine": pred_c_fine[i].softmax(dim=0).detach().cpu().numpy(),
                "output_height_fine": pred_h_fine[i].detach().cpu().numpy(),
                "output_roadside": pred_c_roadside[i].softmax(dim=0).detach().cpu().numpy(),
                "output_roadside_fine": pred_c_roadside_fine[i].softmax(dim=0).detach().cpu().numpy(),
                "output_roadside_height_fine": pred_h_roadside_fine[i].detach().cpu().numpy()
            }
            res.append(pred)
        
        return res
    
    def pcd_to_img(self, pcd_path):
        pc_range = self.pc_range
        voxel_size = self.voxel_size
        occ_shape = [
            int((pc_range[3] - pc_range[0]) / voxel_size[0]),
            int((pc_range[4] - pc_range[1]) / voxel_size[1])
        ]
        st_pcd = np.fromfile(pcd_path, dtype=np.float32).reshape(-1, 4)
        mask = (st_pcd[:, 0] > pc_range[0]) & (st_pcd[:, 0] < (pc_range[3]) - 1) & \
               (st_pcd[:, 1] > pc_range[1]) & (st_pcd[:, 1] < (pc_range[4]) - 1) & \
               (st_pcd[:, 2] > pc_range[2]) & (st_pcd[:, 2] < (pc_range[5]) - 1)
        st_pcd = st_pcd[mask]
        st_pcd[:, 0] = (st_pcd[:, 0] - pc_range[0]) / voxel_size[0]
        st_pcd[:, 1] = (st_pcd[:, 1] - pc_range[1]) / voxel_size[1]
        st_pcd = np.floor(st_pcd).astype(np.int32)
        st_pcd_2d = np.zeros(occ_shape)
        st_pcd_2d[st_pcd[:,0], st_pcd[:,1]] = 1
        st_pcd_2d = (st_pcd_2d) * 255
        st_pcd_2d_cv = np.repeat(st_pcd_2d[:,:,np.newaxis], repeats=3, axis=2).astype(np.uint8)
        
        return st_pcd_2d_cv
    
    
    def save_to_img(self, pred_c, target_c, pred_h, target_h, pred_c_roadside, pred_h_roadside, batch_data_samples, time=None):
        if not os.path.exists("tmp"):
            os.makedirs("tmp", exist_ok=True)

        for b in range(len(batch_data_samples)):
            _, _, height, width = target_c.shape
            filename = batch_data_samples[b].metainfo['img_path'][0].stem
            filename = "{}-{}-{}".format(filename, height, width)
            label = target_c[b].permute(2, 1, 0).cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = label[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img_gt = img[::-1,::-1,::-1]
            # cv2.imwrite("tmp/{}_gt.jpg".format(filename), img)
            
            max_values, max_indices = pred_c[b].softmax(dim=0).max(dim=0)
            indices = max_indices.unsqueeze(dim=0).permute(2, 1, 0).cpu().numpy()
            scores = max_values.unsqueeze(dim=0).permute(2, 1, 0).detach().cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    score = scores[i, j, 0]
                    # lb = -1 if score < 0.1 else indices[i, j, 0]
                    lb = indices[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img_dt = img[::-1,::-1,::-1]
            
            # img_height_gt
            gt_h_fine = target_h[b:b+1, :, :, :].squeeze(dim=0).permute(2,1,0)
            gt_h_fine = 255 * (gt_h_fine - gt_h_fine.min()) / (gt_h_fine.max() - gt_h_fine.min())
            gt_h_img = gt_h_fine.to(torch.uint8).repeat(1, 1, 3).cpu().numpy()
            gt_h_img = gt_h_img[::-1,::-1,::-1]
            
            # img_height_dt
            pred_h_fine = pred_h[b:b+1, :, :, :].squeeze(dim=0).permute(2,1,0)
            pred_h_fine = 255 * (pred_h_fine - pred_h_fine.min()) / (pred_h_fine.max() - pred_h_fine.min())
            pred_h_img = pred_h_fine.to(torch.uint8).repeat(1, 1, 3).cpu().numpy()
            pred_h_img = pred_h_img[::-1,::-1,::-1]
            
            max_values, max_indices = pred_c_roadside[b].softmax(dim=0).max(dim=0)
            indices = max_indices.unsqueeze(dim=0).permute(2, 1, 0).cpu().numpy()
            scores = max_values.unsqueeze(dim=0).permute(2, 1, 0).detach().cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    score = scores[i, j, 0]
                    # lb = -1 if score < 0.1 else indices[i, j, 0]
                    lb = indices[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img_dt_roadside = img[::-1,::-1,::-1]
            
            # img_height_dt
            pred_h_fine = pred_h_roadside[b:b+1, :, :, :].squeeze(dim=0).permute(2,1,0)
            pred_h_fine = 255 * (pred_h_fine - pred_h_fine.min()) / (pred_h_fine.max() - pred_h_fine.min())
            pred_h_roadside_img = pred_h_fine.to(torch.uint8).repeat(1, 1, 3).cpu().numpy()
            pred_h_roadside_img = pred_h_roadside_img[::-1,::-1,::-1]
            
            # pcd_img = np.zeros((width, height, 3), dtype=np.uint8)
            # pcd_path = f"tmp/{filename}_pcd.jpg"
            # if os.path.exists(pcd_path):
            #     pcd_img = cv2.imread(pcd_path)
            #     os.system(f"rm {pcd_path}")
            
            hesai_lidar_path = batch_data_samples[b].metainfo['lidar_path']
            st_lidar_path = glob.glob("{}/st-*.bin".format(os.path.split(str(hesai_lidar_path))[0]))[0]
            hesai_lidar_img = self.pcd_to_img(hesai_lidar_path)
            st_lidar_img = self.pcd_to_img(st_lidar_path)
            hesai_lidar_img = hesai_lidar_img[::-1,::-1,::-1]
            st_lidar_img = st_lidar_img[::-1,::-1,::-1]
            
            # camera 71 73
            # camera_73_path = str(batch_data_samples[b].metainfo['img_path'][0])
            # img_73 = cv2.imread(camera_73_path)
            # camera_71_path = str(batch_data_samples[b].metainfo['img_path'][1])
            # img_71 = cv2.imread(camera_71_path)
            # camera_83_path = str(batch_data_samples[b].metainfo['img_path'][4])
            # img_83 = cv2.imread(camera_83_path)

            # img_73_71 = np.concatenate([img_73, img_71, img_83], axis=0)
            # resize_ratio = min(img_gt.shape[0] / img_73_71.shape[0], img_gt.shape[1] / img_73_71.shape[1])
            # resize_w, reseize_h = int(resize_ratio * img_73_71.shape[0]), int(resize_ratio * img_73_71.shape[1])
            # img_73_71 = cv2.resize(img_73_71, (reseize_h, resize_w))
            # img_73_71 = cv2.copyMakeBorder(img_73_71, 0, img_gt.shape[0] - img_73_71.shape[0], 0, img_gt.shape[1] - img_73_71.shape[1], 0)
            # cv2.imwrite("tmp/{}_dt.jpg".format(filename), img)
            img_all = np.concatenate([img_gt, img_dt, img_dt_roadside, gt_h_img, pred_h_img, pred_h_roadside_img, hesai_lidar_img, st_lidar_img], axis=1)
            
            current_time = datetime.datetime.now()
            current_time_str = current_time.strftime("%Y-%m-%d-%H-%M-%S")
            save_jpg_file = "tmp/{}_gtdt_{}.jpg".format(filename, current_time_str)
            
            cv2.imwrite(save_jpg_file, img_all)
            
            x = np.arange(pred_h_fine.shape[1])
            y = np.arange(pred_h_fine.shape[0])
            X, Y = np.meshgrid(x, y)
            point_x = X[:, :, np.newaxis].astype(np.float32)
            point_y = Y[:, :, np.newaxis].astype(np.float32)
            point_z = pred_h_fine.squeeze().cpu().detach().numpy()[:, :, np.newaxis]
            point_i = indices.astype(np.float32)
            points = np.concatenate([point_x, point_y, point_z, point_i], axis=-1).reshape(-1, 4)
            points = points[points[:,2] > -2.5]
            points[:, 0] = points[:, 0] * self.voxel_size[0]
            points[:, 1] = points[:, 1] * self.voxel_size[1]
            points.reshape(-1).tofile(save_jpg_file.replace(".jpg", ".bin"))
            
    def save_results(self, pred_c, target_c, pred_h, target_h, pred_c_roadside, pred_h_roadside, batch_data_samples):
        for b in range(len(batch_data_samples)):
            _, _, height, width = target_c.shape
            pts_semantic_mask_path = str(batch_data_samples[b].metainfo['pts_semantic_mask_path'])
            filename = "_".join(pts_semantic_mask_path.split("/", 4)[-1].split("/")).replace("_25d.npy", "")
            occ_label = np.load(str(pts_semantic_mask_path))
            if occ_label.shape[-1] == 2:
                save_occ_path = self.output_path + "/occ/" + filename
                os.makedirs(save_occ_path, exist_ok=True)
                
                label = target_c[b].cpu().numpy()[0]
                pred = pred_c[b].softmax(dim=0).cpu().numpy().astype(np.float32)
                pred = pred.argmax(axis=0)
                height = target_h[b].cpu().numpy().astype(np.float32)[0]
                pred_height = pred_h[b].cpu().numpy().astype(np.float32)[0]
                
                np.save(f"{save_occ_path}/label_gt.npy", label)
                np.save(f"{save_occ_path}/label_pred.npy", pred)
                np.save(f"{save_occ_path}/height_gt.npy", height)
                np.save(f"{save_occ_path}/height_pred.npy", pred_height)
            
            else:
                save_occ_path = self.output_path + "/roadside/" + filename
                os.makedirs(save_occ_path, exist_ok=True)
                
                label = target_c[b].cpu().numpy()[0]
                pred = pred_c_roadside[b].softmax(dim=0).cpu().numpy().astype(np.float32)
                pred = pred.argmax(axis=0)
                height = target_h[b].cpu().numpy().astype(np.float32)[0]
                pred_height = pred_h_roadside[b].cpu().numpy().astype(np.float32)[0]
                
                np.save(f"{save_occ_path}/label_gt.npy", label)
                np.save(f"{save_occ_path}/label_pred.npy", pred)
                np.save(f"{save_occ_path}/height_gt.npy", height)
                np.save(f"{save_occ_path}/height_pred.npy", pred_height)