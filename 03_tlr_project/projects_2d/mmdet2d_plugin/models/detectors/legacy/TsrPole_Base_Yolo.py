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

@DETECTORS.register_module()
class TsrPoleBaseYolo(BaseDetector):
    """Base class for single-stage detectors.

    Single-stage detectors directly and densely predict bounding boxes on the
    output features of the backbone+neck.
    """

    def __init__(self,
                 backbone,
                 neck=None,
                 task_heads=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None,
                 ):
        super(TsrPoleBaseYolo, self).__init__()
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
            task_head.update(train_cfg=train_cfg)
            task_head.update(test_cfg=test_cfg)
            self.task_heads.append(build_head(task_head))

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        # self.freeze_model_name = freeze_model_name
        # self.freeze_model()
        
    def freeze_model(self):
        if 'backbone' in self.freeze_model_name:
            for name, module in self.backbone.named_children():
                module.eval()  # 冻结 BatchNorm 层的统计参数
                for children_name,param in module.named_parameters():
                    param.requires_grad = False          
        if 'Neck' in self.freeze_model_name:
            for name, module in self.neck.named_children():
                module.eval()  # 冻结 BatchNorm 层的统计参数
                for children_name,param in module.named_parameters():
                    param.requires_grad = False       
        if 'Tsr_head' in  self.freeze_model_name:
            for name, module in self.task_heads[0].named_children():
                module.eval()  # 冻结 BatchNorm 层的统计参数
                for children_name,param in module.named_parameters():
                    param.requires_grad = False          
        if 'Ihbc_head' in self.freeze_model_name:
            for name, module in self.task_heads[1].named_children():
                module.eval()  # 冻结 BatchNorm 层的统计参数
                for children_name,param in module.named_parameters():
                    param.requires_grad = False   

    def extract_feat(self, img):
        """Directly extract features from the backbone+neck."""
        x = self.backbone(img)
        if self.with_neck:
            x = self.neck(x)
        return x

    def _corner_decode(self, priors, corner_cords_preds):
        x_cords = corner_cords_preds[..., 0::2]
        y_cords = corner_cords_preds[..., 1::2]
        decoded_cords = corner_cords_preds.new_zeros(corner_cords_preds.size())
        decoded_cords[..., 0::2] = x_cords * priors[..., 2:3] + priors[..., 0:1]
        decoded_cords[..., 1::2] = y_cords * priors[..., 3:] + priors[..., 1:2]
        return decoded_cords

    # new version onnx
    def forward_dummy(self, img):
        """Used for computing network flops.

        See `mmdetection/tools/analysis_tools/get_flops.py`
        """        
        x = self.extract_feat(img)
        outs = []
        for task_idx in range(len(self.task_heads)):
            task_out = self.task_heads[task_idx](x)
            task_results_list = self.task_heads[task_idx].get_onnx_decode_bboxes(*task_out)
            if self.task_heads[task_idx].task_name == 'Tsr':
                Tsr_cls, Tsr_bboxes, Tsr_objectness, Tsr_proh_directions, Tsr_proh_objects,Tsr_limit_speeds = task_results_list
                outs.append(torch.cat([Tsr_cls, Tsr_bboxes, Tsr_objectness.unsqueeze(-1),Tsr_proh_directions,Tsr_proh_objects, Tsr_limit_speeds], dim=-1))
            if self.task_heads[task_idx].task_name == 'Pole':
                Pole_cls, Pole_bboxes, Pole_objectness, Pole_corner_cords = task_results_list  
                outs.append(torch.cat([Pole_cls, Pole_bboxes, Pole_objectness.unsqueeze(-1),Pole_corner_cords], dim=-1))
        return outs
         
    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes,
                      gt_labels,
                      **kwargs,
                      ):
        """
        Args:
            img (Tensor): Input images of shape (N, C, H, W).
                Typically these should be mean centered and std scaled.
            img_metas (list[dict]): A List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                :class:`mmdet.datasets.pipelines.Collect`.
            gt_bboxes (list[Tensor]): Each item are the truth boxes for each
                image in [tl_x, tl_y, br_x, br_y] format.
            gt_labels (list[Tensor]): Class indices corresponding to each box
            gt_bboxes_ignore (None | list[Tensor]): Specify which bounding
                boxes can be ignored when computing the loss.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        super(TsrPoleBaseYolo, self).forward_train(img, img_metas)
        x = self.extract_feat(img)
        losses = dict()
        for task_idx in range(len(self.task_heads)):
            task_losses = self.task_heads[task_idx].forward_train(x,img_metas, gt_bboxes, gt_labels, **kwargs)
            task_loss_dict = dict()
            # add task_name prefix
            for loss_key, loss_value in task_losses.items():
                task_loss_dict[f'{self.task_heads[task_idx].task_name}_{loss_key}'] = loss_value
            losses.update(task_loss_dict)        
        # print(losses)
        return losses
        
    def bbox2result_Pole(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), flatten_corner_flags(2, pole corner nums), flatten_corner_flags*2 = 11
            return [np.zeros((0, 11), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]
    
    def bbox2result_Ihbc(self, bboxes, labels, sence_dets, num_classes):
        if bboxes.shape[0] == 0:
            return [np.zeros((0, 5), dtype=np.float32) for i in range(num_classes)], sence_dets
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)], sence_dets
    
    def bbox2result_Tsr(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), cls_attrs(6)
            return [np.zeros((0, 11), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]
        
    def bbox2result_Tsrv1(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), cls_attrs(5)
            return [np.zeros((0, 10), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]

    def bbox2result_Tsrv3(self, bboxes, labels, speed, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), cls_attrs(6)
            return [np.zeros((0, 10), dtype=np.float32) for i in range(num_classes)],  [np.zeros((0, 1), dtype=np.float32) for i in range(num_classes)]
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            A = [bboxes[labels == i, :] for i in range(num_classes)]
            B = [np.array(speed)[labels == i] for i in range(num_classes)]
            return A, B 

    def simple_test(self, img, img_metas, rescale=False, crop_offset=True, model_bin=False):
        """Test function without test-time augmentation.

        Args:
            img (torch.Tensor): Images with shape (N, C, H, W).
            img_metas (list[dict]): List of image information.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.

        Returns:
            list[list[np.ndarray]]: BBox results of each image and classes.
                The outer list corresponds to each image. The inner list
                corresponds to each class.
        """
        x = self.extract_feat(img)
        if model_bin:
            outs =[]
            for task_idx in range(len(self.task_heads)):
                task_out = self.task_heads[task_idx](x)
                task_results_list = self.task_heads[task_idx].get_onnx_decode_bboxes(*task_out)
                if self.task_heads[task_idx].task_name == 'Tsr':
                    Tsr_cls, Tsr_bboxes, Tsr_objectness, Tsr_proh_directions, Tsr_proh_objects,Tsr_limit_speeds = task_results_list
                    outs.append(torch.cat([Tsr_cls, Tsr_bboxes, Tsr_objectness.unsqueeze(-1),Tsr_proh_directions,
                        Tsr_proh_objects, Tsr_limit_speeds], dim=-1))
                if self.task_heads[task_idx].task_name == 'Pole':
                    Pole_cls, Pole_bboxes, Pole_objectness, Pole_corner_cords = task_results_list  
                    outs.append(torch.cat([Pole_cls, Pole_bboxes, Pole_objectness.unsqueeze(-1),Pole_corner_cords], dim=-1))
            return outs
        else:
            outs = []
            results = dict()
            for task_idx in range(len(self.task_heads)):
                task_out = self.task_heads[task_idx](x)
                outs.append(task_out)
                task_results_list = self.task_heads[task_idx].get_bboxes(*task_out, img_metas, rescale=rescale, crop_offset = crop_offset)
                if self.task_heads[task_idx].task_name == 'Tsr':
                    task_results = [
                        self.bbox2result_Tsr(det_bboxes, det_labels, self.task_heads[task_idx].num_classes)
                        for det_bboxes, det_labels in task_results_list
                    ]
                    results[self.task_heads[task_idx].task_name] = task_results
                elif self.task_heads[task_idx].task_name == 'Tsrv1':
                    task_results = [
                        self.bbox2result_Tsrv1(det_bboxes, det_labels, self.task_heads[task_idx].num_classes)
                        for det_bboxes, det_labels in task_results_list
                    ]
                    results[self.task_heads[task_idx].task_name] = task_results
                elif self.task_heads[task_idx].task_name == 'Tsrv3':
                    task_results = [
                        self.bbox2result_Tsrv3(det_bboxes, det_labels, det_speeds, self.task_heads[task_idx].num_classes)
                        for det_bboxes, det_labels,det_speeds in task_results_list
                    ]
                    results[self.task_heads[task_idx].task_name] = task_results
                elif self.task_heads[task_idx].task_name == 'Pole':
                    task_results = [
                        self.bbox2result_Pole(det_bboxes, det_labels, self.task_heads[task_idx].num_classes)
                        for det_bboxes, det_labels in task_results_list
                    ]
                    results[self.task_heads[task_idx].task_name] = task_results
                elif self.task_heads[task_idx].task_name == 'Ihbc':
                    task_results = [
                        self.bbox2result_Ihbc(det_bboxes, det_labels, sence_dets, self.task_heads[task_idx].num_classes)
                        for det_bboxes, det_labels, sence_dets in task_results_list
                    ]
                    results[self.task_heads[task_idx].task_name] = task_results
                else:
                    continue
            return [results,]

    def aug_test(self, imgs, img_metas, rescale=False):
        """Test function with test time augmentation.

        Args:
            imgs (list[Tensor]): the outer list indicates test-time
                augmentations and inner Tensor should have a shape NxCxHxW,
                which contains all images in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch. each dict has image information.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.

        Returns:
            list[list[np.ndarray]]: BBox results of each image and classes.
                The outer list corresponds to each image. The inner list
                corresponds to each class.
        """
        assert hasattr(self.bbox_head, 'aug_test'), \
            f'{self.bbox_head.__class__.__name__}' \
            ' does not support test-time augmentation'

        feats = self.extract_feats(imgs)
        results_list = self.bbox_head.aug_test(
            feats, img_metas, rescale=rescale)
        bbox_results = [
            self.bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in results_list
        ]
        return bbox_results

    def onnx_export(self, img, img_metas, with_nms=True):
        """Test function without test time augmentation.

        Args:
            img (torch.Tensor): input images.
            img_metas (list[dict]): List of image information.

        Returns:
            tuple[Tensor, Tensor]: dets of shape [N, num_det, 5]
                and class labels of shape [N, num_det].
        """
        x = self.extract_feat(img)
        outs = self.bbox_head(x)
        # get origin input shape to support onnx dynamic shape

        # get shape as tensor
        img_shape = torch._shape_as_tensor(img)[2:]
        img_metas[0]['img_shape_for_onnx'] = img_shape
        # get pad input shape to support onnx dynamic shape for exporting
        # `CornerNet` and `CentripetalNet`, which 'pad_shape' is used
        # for inference
        img_metas[0]['pad_shape_for_onnx'] = img_shape

        if len(outs) == 2:
            # add dummy score_factor
            outs = (*outs, None)
        # TODO Can we change to `get_bboxes` when `onnx_export` fail
        det_bboxes, det_labels = self.bbox_head.onnx_export(
            *outs, img_metas, with_nms=with_nms)

        return det_bboxes, det_labels
