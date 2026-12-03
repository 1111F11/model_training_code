# Copyright (c) OpenMMLab. All rights reserved.
import warnings
from mmcv.runner import ModuleList
import torch
from mmdet.models.builder import DETECTORS, build_backbone, build_head, build_neck
from mmdet.models.detectors.base import BaseDetector
import numpy as np
import cv2
import os
import torch.functional as nn
from mmcv.runner import auto_fp16

@DETECTORS.register_module()
class E2ELightFormerv1(BaseDetector):
    def __init__(self,
                 backbone,
                 neck=None,
                 task_heads=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None,
                 pretrained_model_path=None,
                 ):
        super(E2ELightFormerv1, self).__init__()
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            backbone.pretrained = pretrained
        self.backbone = build_backbone(backbone)
        if neck is not None:
            self.neck = build_neck(neck)

        # build task head
        self.task_heads = ModuleList()
        for task_head in task_heads:
            self.task_heads.append(build_head(task_head))
        self.load_pretrained_model(pretrained_model_path)

    def load_pretrained_model(self, pretrained_model_path):
        if pretrained_model_path != None:
            print("加载红绿灯预训练模型:", pretrained_model_path)
            pretrained_model = torch.load(pretrained_model_path)
            state_dict = pretrained_model['state_dict']
            keep_state_dict = {}
            for weight_key, weight_value in state_dict.items():
                if 'backbone' in weight_key:
                    new_weight_key = weight_key.replace("backbone." ,"")
                    keep_state_dict[new_weight_key] = weight_value
            self.backbone.load_state_dict(keep_state_dict)
        
    def val_step(self, data, optimizer=None):
        losses = self(**data)
        loss, log_vars = self._parse_losses(losses)

        outputs = dict(
            loss=loss, log_vars=log_vars, num_samples=len(data['img_metas']))

        return outputs

    def train_step(self, data, optimizer):
        losses = self(**data)
        loss, log_vars = self._parse_losses(losses)
        outputs = dict(
            loss=loss, log_vars=log_vars, num_samples=len(data['img_metas']))
        return outputs
    
    def forward(self, imgs, img_metas, return_loss=True, **kwargs):
        if torch.onnx.is_in_onnx_export():
            assert len(img_metas) == 1
            return self.onnx_export(imgs[0], img_metas[0])

        if return_loss:
            return self.forward_train(imgs, img_metas, **kwargs)
        else:
            return self.forward_test(imgs, img_metas, **kwargs)

    def extract_feat(self, img):
        """Directly extract features from the backbone+neck."""
        x = self.backbone(img)
        if self.with_neck:
            x = self.neck(x)
        return x

    def forward_train(self,
                      imgs,
                      img_metas,
                      gt_labels,
                      **kwargs,
                      ):

        B = imgs.size(0)
        if imgs is not None:
            if imgs.dim() == 6: # seq time mode
                B, T, N, C, H, W = imgs.size()
                imgs = imgs.view(B * T * N, C, H, W)
            else:
                assert  "imgs size error"
        backbone_feature = self.extract_feat(imgs)
        x_feature = backbone_feature[-1]
        sizeinfo = [B, T, N]
        losses = dict()
        for task_idx in range(len(self.task_heads)):
            task_losses = self.task_heads[task_idx].forward_train(x_feature, img_metas, gt_labels, sizeinfo, **kwargs)
            task_loss_dict = dict()
            for loss_key, loss_value in task_losses.items():
                task_loss_dict[f'{self.task_heads[task_idx].task_name}_{loss_key}'] = loss_value
            losses.update(task_loss_dict)    
        return losses

    def forward_test(self, imgs, img_metas, **kwargs):
        num_augs = len(imgs)
        if num_augs == 1:
            return self.simple_test(imgs, img_metas[0], **kwargs)
       
    def simple_test(self, imgs, img_metas, rescale=False, model_bin=False, **kwargs):
        B = imgs.size(0)
        if imgs is not None:
            if imgs.dim() == 6: # seq time mode
                B, T, N, C, H, W = imgs.size()
                imgs = imgs.view(B * T * N, C, H, W)
            else:
                assert  "imgs size error"
        
        backbone_feature = self.extract_feat(imgs)
        x_feature = backbone_feature[-1]
        sizeinfo = [B, T, N]
        outs = []
        results = dict()
        for task_idx in range(len(self.task_heads)):
            task_out = self.task_heads[task_idx](x_feature, sizeinfo)
            outs.append(task_out)
            task_results_list = self.task_heads[task_idx].get_decode(task_out)
            if self.task_heads[task_idx].task_name == 'e2etlr':
                results[self.task_heads[task_idx].task_name] = task_results_list
            else:
                continue

        return [results,]   


    def aug_test(self, imgs, img_metas, rescale=False):
        pass