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
import torch.utils.checkpoint as cp
from itertools import chain
import random

@DETECTORS.register_module()
class TlrMutilHeadSequenceRandomMutilClassv2(BaseDetector):
    def __init__(self,
                 backbone,
                 neck=None,
                 task_heads=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None,
                 pretrained_model_path=None,
                 pretrained_model_type=None,
                 share_weight_flag=None,
                 utils_checkpoint=False,
                 eval_index=False,
                 single_frame_eval=False,
                 shape_color_flag = True
                 ):
        super(TlrMutilHeadSequenceRandomMutilClassv2, self).__init__()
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
                task_head.update(train_cfg=train_cfg)
                task_head.update(test_cfg=test_cfg)
                self.task_heads.append(build_head(task_head))
        self.pretrained_model_path = pretrained_model_path
        self.pretrained_model_type = pretrained_model_type
        self.share_weight_flag = share_weight_flag
        self.utils_checkpoint = utils_checkpoint
        self.eval_index = eval_index
        self.single_frame_eval = single_frame_eval
        self.shape_color_flag = shape_color_flag
        if self.share_weight_flag:
            self.mutil_loss_weights = torch.nn.Parameter(torch.ones(len(task_heads)).float())
    
    def get_last_shared_layer(self):
        shared_layers = [
            self.neck.out_convs[0].conv,
            self.neck.out_convs[0].bn,
            self.neck.out_convs[1].conv,
            self.neck.out_convs[1].bn,
        ]
        return shared_layers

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
        super(TlrMutilHeadSequenceRandomMutilClassv2, self).init_weights()
        if self.pretrained_model_path:
            self.load_pretrained_model(self.pretrained_model_path)

    def load_pretrained_model(self, pretrained_model_path):
        pretrained_model = torch.load(pretrained_model_path)
        print("加载红绿灯预训练模型:", pretrained_model_path)
        state_dict = pretrained_model['state_dict']
        keep_state_dict = {}
        keep_neck_state_dict = {}
        keep_head_task_0_state_dict = {}
        keep_head_task_1_state_dict = {}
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
            if 'task_heads.1' in weight_key and 'task_heads.1' in self.pretrained_model_type:
                new_weight_key = weight_key.replace("task_heads.1." ,"")
                keep_head_task_1_state_dict[new_weight_key] = weight_value
        if 'backbone' in self.pretrained_model_type:
            self.backbone.load_state_dict(keep_state_dict)
        if 'neck' in self.pretrained_model_type:
            self.neck.load_state_dict(keep_neck_state_dict)
        if 'task_heads.0' in self.pretrained_model_type:
            self.task_heads[0].load_state_dict(keep_head_task_0_state_dict)
        
        for keep_weight_key, keep_weight_value in keep_head_task_0_state_dict.items():
            if keep_weight_key.split('.')[1] == '1':
                if self.shape_color_flag:
                    keep_head_task_1_state_dict[keep_weight_key.replace('.1.', '.0.')] = keep_weight_value
                else:
                    if keep_weight_key.split('.')[0].split('_')[2] in ['shape', 'color']:
                        continue
                    else:
                        keep_head_task_1_state_dict[keep_weight_key.replace('.1.', '.0.')] = keep_weight_value
        if 'task_heads.1' in self.pretrained_model_type:
            self.task_heads[1].load_state_dict(keep_head_task_1_state_dict)

    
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
        
            try:
                assert log_var_length == len(log_vars) * dist.get_world_size(), \
                    'loss log variables are different across GPUs!\n' + message
            except:
                print("log_var_length is ", log_var_length)
                print("log_vars is ", log_vars)
                print("dist.get_world_size() is ", dist.get_world_size())


        log_vars['loss'] = loss
        for loss_name, loss_value in log_vars.items():
            # reduce loss when distributed training
            if dist.is_available() and dist.is_initialized():
                loss_value = loss_value.data.clone()
                dist.all_reduce(loss_value.div_(dist.get_world_size()))
            log_vars[loss_name] = loss_value.item()

        return loss, log_vars ,losses
        
    def val_step(self, data, optimizer=None):
        losses = self(data)
        loss, log_vars,losses  = self._parse_losses(losses)

        outputs = dict(
            loss=loss, log_vars=log_vars, num_samples=len(data['img_metas']))

        return outputs

    def train_step(self, data, optimizer):
        num_samples = len(data['e2etlr']['img_metas'])
        losses = self(data, True)
        loss, log_vars, losses = self._parse_losses(losses)
        outputs = dict(
            loss=loss, log_vars=log_vars, mutil_losses = losses, num_samples=num_samples)
        return outputs
    
    def forward(self, data=None, return_loss=True, img = None, img_metas =None, **kwargs):
        if return_loss:
            task_tlr2d_data = data['tlr2d']
            task_e2etlr_data = data['e2etlr']
            return self.forward_train(task_tlr2d_data, task_e2etlr_data)
        else:
            return self.forward_test(img, img_metas, **kwargs)

    def extract_feat(self, img):
        """Directly extract features from the backbone+neck."""
        x = self.backbone(img)
        if self.with_neck:
            x = self.neck(x)
        return x

    def forward_train(self,
                      task_tlr2d_data,
                      task_e2etlr_data,
                      ):
        losses = dict()
        tlr2d_imgs = task_tlr2d_data['img']
        tlr2d_img_metas = task_tlr2d_data['img_metas']
        tlr2d_gt_labels = task_tlr2d_data['gt_labels']
        task_tlr2d_data.pop('img')
        task_tlr2d_data.pop('img_metas')
        task_tlr2d_data.pop('gt_labels')
        e2etlr_imgs = task_e2etlr_data['img']
        e2etlr_img_metas = task_e2etlr_data['img_metas']
        e2etlr_gt_labels = task_e2etlr_data['gt_labels']
        
        # e2e2d
        # 'gt_bboxes', 'gt_labels_2d', 'gt_colors', 'gt_shapes', 'gt_sub_flags'
        e2etlr_gt_bboxes = task_e2etlr_data['gt_bboxes']
        e2etlr_gt_labels_2d = task_e2etlr_data['gt_labels_2d']
        e2etlr_gt_colors = task_e2etlr_data['gt_colors']
        e2etlr_gt_shapes = task_e2etlr_data['gt_shapes']
        e2etlr_gt_sub_flags = task_e2etlr_data['gt_sub_flags']
        e2etlr_gt_flags = task_e2etlr_data['gt_flags']

        if tlr2d_imgs.dim() == 5:
            for index, task_head in enumerate(self.task_heads):
                if task_head.task_name == "tlr2d":
                    B, N, C, H, W = tlr2d_imgs.size()
                    tlr2d_imgs = tlr2d_imgs.view(B * N, C, H, W)
                    if self.utils_checkpoint:
                        imgs_feature = cp.checkpoint(self.extract_feat,tlr2d_imgs)
                    else:
                        imgs_feature = self.extract_feat(tlr2d_imgs)   # backbone neck 
                    tlr2d_gt_labels = list(chain(*tlr2d_gt_labels))
                    task_tlr2d_data['gt_bboxes'] =  list(chain(*task_tlr2d_data['gt_bboxes']))
                    task_tlr2d_data['gt_colors'] = list(chain(*task_tlr2d_data['gt_colors']))
                    task_tlr2d_data['gt_shapes'] = list(chain(*task_tlr2d_data['gt_shapes']))
                    task_tlr2d_data['gt_sub_flags'] = list(chain(*task_tlr2d_data['gt_sub_flags']))
                    task_losses = self.task_heads[index].forward_train(imgs_feature, img_metas = tlr2d_img_metas, gt_labels = tlr2d_gt_labels, **task_tlr2d_data)
                    task_loss_dict = dict()
                    for loss_key, loss_value in task_losses.items():
                        task_loss_dict[f'{self.task_heads[index].task_name}_{loss_key}'] = loss_value
                    losses.update(task_loss_dict)
                    tlr2d_loss = sum(_value for _key, _value in losses.items()
                        if task_head.task_name in _key)

        if e2etlr_imgs.dim() == 6:
            for index, task_head in enumerate(self.task_heads):
                if task_head.task_name == "e2etlr":
                    B, T, N, C, H, W = e2etlr_imgs.size()
                    e2etlr_imgs = e2etlr_imgs.view(B * T * N, C, H, W)
                    if self.utils_checkpoint:
                        imgs_feature = cp.checkpoint(self.extract_feat, e2etlr_imgs)
                    else:
                        imgs_feature = self.extract_feat(e2etlr_imgs)
                    img_last_feature = imgs_feature[-1]
                    sizeinfo = [B, T, N]
                    
                    # e2e2d
                    task_losses = self.task_heads[index].forward_train(img_last_feature, img_metas= e2etlr_img_metas, sizeinfo= sizeinfo, gt_labels = e2etlr_gt_labels, 
                                    gt_bboxes = e2etlr_gt_bboxes, gt_labels_2d = e2etlr_gt_labels_2d, gt_colors = e2etlr_gt_colors, gt_shapes = e2etlr_gt_shapes, \
                                    gt_sub_flags = e2etlr_gt_sub_flags, gt_flags = e2etlr_gt_flags, kwargs = None)

                    task_loss_dict = dict()
                    for loss_key, loss_value in task_losses.items():
                        task_loss_dict[f'{self.task_heads[index].task_name}_{loss_key}'] = loss_value
                    losses.update(task_loss_dict)
                    e2etlr_loss = sum(_value for _key, _value in losses.items()
                                    if task_head.task_name in _key)
                    
        if self.share_weight_flag:
            temp_weights = torch.ones_like(self.mutil_loss_weights)
            for index, weights in enumerate(self.mutil_loss_weights):
                temp_weights[index] = torch.clip(self.mutil_loss_weights[index], min=1.0)
            task_losses = torch.stack([tlr2d_loss, e2etlr_loss]).squeeze()
            mutil_task_weighted_losses = torch.mul(temp_weights, task_losses)
            total_loss = torch.sum(mutil_task_weighted_losses)
            losses.update(total_loss= total_loss)
            losses.update(task_losses= task_losses)

        return losses

    def forward_test(self, img, img_metas, **kwargs):
        num_augs = len(img)
        if num_augs == 1:
            return self.simple_test(img, img_metas[0], **kwargs)
    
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
        if imgs.dim() == 6:
            for index, task_head in enumerate(self.task_heads):
                if task_head.task_name == "e2etlr":
                    B, T, N, C, H, W = imgs.size()
                    imgs = imgs.view(B * T * N, C, H, W)
                    imgs_feature = self.extract_feat(imgs)
                    sizeinfo = [B, T, N]
                    img_last_feature = imgs_feature[-1]

                    if random.uniform(0, 1) < self.eval_index[2]:
                        random_value = self.eval_index[0]-1
                    else:
                        random_value = random.randint(self.eval_index[0]-1, T-1)
                    
                    task_results_list = []
                    if self.single_frame_eval:
                        task_out_single = self.task_heads[index](img_last_feature, sizeinfo)[random_value]
                        task_results_list_single = self.task_heads[index].get_decode(*task_out_single)
                        task_results_list.append(task_results_list_single)
                        if self.task_heads[index].task_name == 'e2etlr':
                            results[self.task_heads[index].task_name] = task_results_list
                    else:
                        task_out = self.task_heads[index](img_last_feature, sizeinfo)
                        e2e_passinfo_task_out, e2e_cls_scores_task_out, e2e_bbox_preds_task_out, e2e_objectnesses_task_out, e2e_shape_preds_task_out, e2e_color_preds_task_out = task_out
                        # task_out = self.task_heads[index](img_last_feature, sizeinfo)
                        for e2e_passinfo_task_out_single in e2e_passinfo_task_out:
                            task_results_list_single = self.task_heads[index].get_decode(*e2e_passinfo_task_out_single)
                            task_results_list.append(task_results_list_single)
                        
                        trl2d_decode_result = self.task_heads[index].get_bboxes(e2e_cls_scores_task_out, e2e_bbox_preds_task_out, e2e_objectnesses_task_out, \
                            e2e_shape_preds_task_out, e2e_color_preds_task_out, img_metas, cfg=None, rescale=True, crop_offset=True)
                            
                        if self.task_heads[index].task_name == 'e2etlr':
                            results[self.task_heads[index].task_name] = task_results_list
        return [results,]  

    def aug_test(self, imgs, img_metas, rescale=False):
        pass
    