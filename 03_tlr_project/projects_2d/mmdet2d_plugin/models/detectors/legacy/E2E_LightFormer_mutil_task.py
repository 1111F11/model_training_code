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
class E2ELightFormerMutilTask(BaseDetector):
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
        super(E2ELightFormerMutilTask, self).__init__()
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            backbone.pretrained = pretrained
        self.backbone = build_backbone(backbone)
        if neck is not None:
            self.neck = build_neck(neck)

        # build task head
        self.task_heads = ModuleList()
        for task_index ,task_head in enumerate(task_heads):
            if task_head.task_name == "tlr2d":
                task_head.update(train_cfg=train_cfg)
                task_head.update(test_cfg=test_cfg)
                self.task_heads.append(build_head(task_head))
            if task_head.task_name == "e2etlr":
                self.task_heads.append(build_head(task_head))
        if pretrained_model_path:
            self.load_pretrained_model(pretrained_model_path)

    def load_pretrained_model(self, pretrained_model_path):
        pretrained_model = torch.load(pretrained_model_path)
        print("加载红绿灯预训练模型:", pretrained_model_path)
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
        losses = dict()
        if imgs.dim() == 4:
            for index, task_head in enumerate(self.task_heads):
                if task_head.task_name == "tlr2d":
                    imgs_feature = self.extract_feat(imgs)
                    task_losses = self.task_heads[index].forward_train(imgs_feature, img_metas, gt_labels, **kwargs)
                    task_loss_dict = dict()
                    for loss_key, loss_value in task_losses.items():
                        task_loss_dict[f'{self.task_heads[index].task_name}_{loss_key}'] = loss_value
                    losses.update(task_loss_dict)
            
                
        if imgs.dim() == 6:
            for index, task_head in enumerate(self.task_heads):
                if task_head.task_name == "e2etlr":
                    B, T, N, C, H, W = imgs.size()
                    imgs = imgs.view(B * T * N, C, H, W)
                    imgs_feature = self.extract_feat(imgs)
                    img_last_feature = imgs_feature[-1]
                    sizeinfo = [B, T, N]
                    task_losses = self.task_heads[index].forward_train(img_last_feature, img_metas, gt_labels, sizeinfo, **kwargs)
                    task_loss_dict = dict()
                    for loss_key, loss_value in task_losses.items():
                        task_loss_dict[f'{self.task_heads[index].task_name}_{loss_key}'] = loss_value
                    losses.update(task_loss_dict)
        
        # 补全loss
        # loss_names = ['e2etlr_bc_loss', 'e2etlr_ta_loss', 'e2etlr_lf_loss', 'e2etlr_st_loss', 'tlr2d_loss_cls', 'tlr2d_loss_bbox', \
        #               'tlr2d_loss_obj', 'tlr2d_loss_shape', 'tlr2d_loss_color', 'tlr2d_loss_l1']

        # device = imgs.device
        # for loss_name in loss_names:
        #     if loss_name not in losses:
        #         losses[loss_name] = torch.zeros(1, device=device)

        return losses


    def forward_test(self, imgs, img_metas, **kwargs):
        num_augs = len(imgs)
        if num_augs == 1:
            return self.simple_test(imgs, img_metas[0], **kwargs)
    
    def bbox2result_Tlr2d(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            return [np.zeros((0, 9), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]

    def simple_test(self, imgs, img_metas, rescale=False, model_bin=False, **kwargs):
        results = dict()
        if  isinstance(imgs, list):
            imgs = imgs[0]

        if imgs.dim() == 4:
            for index, task_head in enumerate(self.task_heads):
                if task_head.task_name == "tlr2d":
                    imgs_feature = self.extract_feat(imgs)
                    task_out = self.task_heads[index](imgs_feature)
                    task_results_list = self.task_heads[index].get_bboxes(*task_out, img_metas, rescale=True, crop_offset=True)
                    if self.task_heads[index].task_name == 'tlr2d':
                        task_results = [
                            self.bbox2result_Tlr2d(det_bboxes, det_labels, self.task_heads[0].num_classes)
                            for det_bboxes, det_labels in task_results_list
                            ]
                        results[self.task_heads[index].task_name] = task_results
        if imgs.dim() == 6:
            for index, task_head in enumerate(self.task_heads):
                if task_head.task_name == "e2etlr":
                    B, T, N, C, H, W = imgs.size()
                    imgs = imgs.view(B * T * N, C, H, W)
                    imgs_feature = self.extract_feat(imgs)
                    sizeinfo = [B, T, N]
                    img_last_feature = imgs_feature[-1]
                    task_out = self.task_heads[index](img_last_feature, sizeinfo)
                    task_results_list = self.task_heads[index].get_decode(*task_out)
                    if self.task_heads[index].task_name == 'e2etlr':
                        results[self.task_heads[index].task_name] = task_results_list
        return [results,]  

    def aug_test(self, imgs, img_metas, rescale=False):
        pass
    