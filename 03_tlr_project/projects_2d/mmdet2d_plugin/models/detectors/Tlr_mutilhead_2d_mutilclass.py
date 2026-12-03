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
from collections import OrderedDict
import torch.distributed as dist


@DETECTORS.register_module()
class TlrMutilHead2dMutilclass(BaseDetector):
    def __init__(self,
                 backbone,
                 neck=None,
                 task_heads=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None,
                 pretrained_model_path=None,
                 pretrained_model_type=None
                 ):
        super(TlrMutilHead2dMutilclass, self).__init__()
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
            if task_index == 0:
                task_head.update(train_cfg=train_cfg)
                task_head.update(test_cfg=test_cfg)
                self.task_heads.append(build_head(task_head))
            elif task_index == 1:
                self.task_heads.append(build_head(task_head))
        self.pretrained_model_path = pretrained_model_path
        self.pretrained_model_type = pretrained_model_type

    def init_weights(self):
        '''
        执行顺序： 
        train:
            train_2d model.init_weights()
            无重写init_weights, 进入到隐式定义的super(ElementBasePAFPN, self).__init__(init_cfg) FPN 
                                            super(E2ELightFormerHead2D, self).__init__(init_cfg) head
            显示定义init_weights, 进入到显式定义区域:head 头区域
                def init_weights(self):
                    super(E2ELightFormerHead2D, self).init_weights()
                    # Use prior in model initialization to improve stability
                    bias_init = bias_init_with_prob(0.01)
                    for conv_cls, conv_obj in zip(self.multi_level_conv_cls,self.multi_level_conv_obj):
                        conv_cls.bias.data.fill_(bias_init)
                        conv_obj.bias.data.fill_(bias_init)
            显示定义init_weights, 进入到显式定义区域:下方
            最后进入resume_from
        test:
            只有一个checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu'),无model.init_weights()

        '''
        super(TlrMutilHead2dMutilclass, self).init_weights()
        if self.pretrained_model_path:
            self.load_pretrained_model(self.pretrained_model_path)

    def load_pretrained_model(self, pretrained_model_path):
        pretrained_model = torch.load(pretrained_model_path)
        print("加载红绿灯预训练模型:", pretrained_model_path)
        state_dict = pretrained_model['state_dict']
        keep_state_dict = {}
        keep_neck_state_dict = {}
        keep_head_task_0_state_dict = {}
        for weight_key, weight_value in state_dict.items():
            if 'backbone' in weight_key and 'backbone' in self.pretrained_model_type:
                new_weight_key = weight_key.replace("backbone." ,"")
                keep_state_dict[new_weight_key] = weight_value
            if 'neck' in weight_key and 'neck' in self.pretrained_model_type:
                new_weight_key = weight_key.replace("neck." ,"")
                keep_neck_state_dict[new_weight_key] = weight_value
            if 'task_heads.0' in weight_key and 'task_heads.0' in self.pretrained_model_type:
                new_weight_key = weight_key.replace("task_heads.0." ,"")
                keep_head_task_0_state_dict[new_weight_key] = weight_value
        if 'backbone' in self.pretrained_model_type:
            self.backbone.load_state_dict(keep_state_dict)
        if 'neck' in self.pretrained_model_type:
            self.neck.load_state_dict(keep_neck_state_dict)
        if 'task_heads.0' in self.pretrained_model_type:
            self.task_heads[0].load_state_dict(keep_head_task_0_state_dict)
   
    
    def _parse_losses(self, losses):
        log_vars = OrderedDict()
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars[loss_name] = loss_value.mean()
            elif isinstance(loss_value, list):
                log_vars[loss_name] = sum(_loss.mean() for _loss in loss_value)
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')

        loss = sum(_value for _key, _value in log_vars.items()
                   if 'loss' in _key)

        # If the loss_vars has different length, GPUs will wait infinitely
        if dist.is_available() and dist.is_initialized():
            log_var_length = torch.tensor(len(log_vars), device=loss.device)
            dist.all_reduce(log_var_length)
            message = (f'rank {dist.get_rank()}' +
                       f' len(log_vars): {len(log_vars)}' + ' keys: ' +
                       ','.join(log_vars.keys()))
            assert log_var_length == len(log_vars) * dist.get_world_size(), \
                'loss log variables are different across GPUs!\n' + message

        log_vars['loss'] = loss
        for loss_name, loss_value in log_vars.items():
            # reduce loss when distributed training
            if dist.is_available() and dist.is_initialized():
                loss_value = loss_value.data.clone()
                dist.all_reduce(loss_value.div_(dist.get_world_size()))
            log_vars[loss_name] = loss_value.item()

        return loss, log_vars ,losses
        
    def val_step(self, data, optimizer=None):
        losses = self(**data)
        loss, log_vars,losses  = self._parse_losses(losses)

        outputs = dict(
            loss=loss, log_vars=log_vars, num_samples=len(data['img_metas']))

        return outputs

    def train_step(self, data, optimizer):
        losses = self(**data)
        loss, log_vars, losses = self._parse_losses(losses)
        outputs = dict(
            loss=loss, log_vars=log_vars, mutil_losses = losses, num_samples=len(data['img_metas']))
        return outputs
    
    def forward(self, img, img_metas, return_loss=True, **kwargs):        
        if return_loss:
            return self.forward_train(img, img_metas, **kwargs)
        else:
            return self.forward_test(img, img_metas, **kwargs)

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
        return losses

    def forward_test(self, imgs, img_metas, **kwargs):
        num_augs = len(imgs)
        if num_augs == 1:
            return self.simple_test(imgs, img_metas[0], **kwargs)
    
    def bbox2result_Tlr2d(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), shape(3*2), shape(3*2)
            return [np.zeros((0, 17), dtype=np.float32) for i in range(num_classes)]  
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
        return [results,]  

    def aug_test(self, imgs, img_metas, rescale=False):
        pass
    