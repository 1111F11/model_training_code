# Copyright (c) OpenMMLab. All rights reserved.
import warnings
from mmcv.runner import ModuleList
import torch
from mmdet.models.builder import DETECTORS, build_backbone, build_head, build_neck
from mmdet.models.detectors.base import BaseDetector
import numpy as np
import cv2
import os



@DETECTORS.register_module()
class ElementBaseYolo(BaseDetector):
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
                 init_cfg=None):
        super(ElementBaseYolo, self).__init__()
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


    # 对齐yolov5 onnx
    # def forward_dummy(self, img):
    #     """Used for computing network flops.

    #     See `mmdetection/tools/analysis_tools/get_flops.py`
    #     """        
    #     bs,c,h,w= img.shape
    #     x = self.extract_feat(img)
    #     for task_idx in range(len(self.task_heads)):
    #         task_out = self.task_heads[task_idx](x)
    #         task_results_list = self.task_heads[task_idx].get_onnx_decode_bboxes(*task_out)
    #         if self.task_heads[task_idx].task_name == 'Ctrb':
    #             Ctrb_cls, Ctrb_bboxes, Ctrb_objectness, Ctrb_corner_cords = task_results_list
    #         if self.task_heads[task_idx].task_name == 'Arrow':
    #             Arrow_cls, Arrow_bboxes, Arrow_objectness, Arrow_corner_cords = task_results_list  
    #     device = Arrow_cls.device
    #     bs,hw,_ = Ctrb_cls.shape
    #     bumper_landm = torch.cat([Ctrb_corner_cords[..., 2:4], Ctrb_corner_cords[..., 8:10]],dim=-1)
    #     circle_landm = Ctrb_corner_cords[..., 0:2]
    #     triangle_landm = torch.cat([Ctrb_corner_cords[..., 2:4], Ctrb_corner_cords[..., 10:12],Ctrb_corner_cords[..., 12:14]],dim=-1)
    #     rectangle_landm = torch.cat([Ctrb_corner_cords[..., 4:6], Ctrb_corner_cords[..., 6:8], Ctrb_corner_cords[..., 10:12], Ctrb_corner_cords[..., 12:14]],dim=-1)
    #     Ctrb_result = torch.cat([Ctrb_bboxes, Ctrb_objectness.unsqueeze(-1), bumper_landm, circle_landm, triangle_landm, rectangle_landm,\
    #                 torch.zeros([bs,hw,42],device=device), Ctrb_cls, torch.zeros([bs,hw,12],device=device)], dim=-1)
    #     Arrow_result = torch.cat([Arrow_bboxes, Arrow_objectness.unsqueeze(-1), torch.zeros([bs,hw,20],device=device), Arrow_corner_cords,
    #                 torch.zeros([bs,hw,4],device=device), Arrow_cls,], dim=-1)
    #     return torch.cat([Ctrb_result, Arrow_result], dim=1).view(bs,-1,83)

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
            if self.task_heads[task_idx].task_name == 'Ctrb':
                Ctrb_cls, Ctrb_bboxes, Ctrb_objectness, Ctrb_corner_cords = task_results_list
            if self.task_heads[task_idx].task_name == 'Arrow':
                Arrow_cls, Arrow_bboxes, Arrow_objectness, Arrow_corner_cords = task_results_list  
        
        outs.append(torch.cat([Ctrb_cls, Ctrb_bboxes, Ctrb_objectness.unsqueeze(-1),Ctrb_corner_cords], dim=-1))
        outs.append(torch.cat([Arrow_cls, Arrow_bboxes, Arrow_objectness.unsqueeze(-1),Arrow_corner_cords], dim=-1))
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
        super(ElementBaseYolo, self).forward_train(img, img_metas)
        x = self.extract_feat(img)
        losses = dict()
        for task_idx in range(len(self.task_heads)):
            task_losses = self.task_heads[task_idx].forward_train(x,img_metas, gt_bboxes, gt_labels, **kwargs)
            task_loss_dict = dict()
            # add task_name prefix
            for loss_key, loss_value in task_losses.items():
                task_loss_dict[f'{self.task_heads[task_idx].task_name}_{loss_key}'] = loss_value
            losses.update(task_loss_dict)        
        return losses
    
    
    def bbox2result(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), flatten_corner_flags(7,circle triangle rectangle corner nums), flatten_corner_flags*2
            return [np.zeros((0, 26), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]

    def bbox2result_Arrow(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), flatten_corner_flags(7,circle triangle rectangle corner nums), flatten_corner_flags*2 = 26
            return [np.zeros((0, 26), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]

    def bbox2result_Ctrb(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), flatten_corner_flags(14,circle triangle rectangle corner nums), flatten_corner_flags*2 = 47
            return [np.zeros((0, 47), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]
    
    def bbox2result_Pole(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            # bboxes(4), label_scores(1), flatten_corner_flags(2, pole corner nums), flatten_corner_flags*2 = 11
            return [np.zeros((0, 11), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]

    def simple_test(self, img, img_metas, rescale=False, model_bin=False):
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
                if self.task_heads[task_idx].task_name == 'Ctrb':
                    Ctrb_cls, Ctrb_bboxes, Ctrb_objectness, Ctrb_corner_cords = task_results_list
                if self.task_heads[task_idx].task_name == 'Arrow':
                    Arrow_cls, Arrow_bboxes, Arrow_objectness, Arrow_corner_cords = task_results_list  
            outs.append(torch.cat([Ctrb_cls, Ctrb_bboxes, Ctrb_objectness.unsqueeze(-1),Ctrb_corner_cords], dim=-1))
            outs.append(torch.cat([Arrow_cls, Arrow_bboxes, Arrow_objectness.unsqueeze(-1),Arrow_corner_cords], dim=-1))
            return outs
        else:
            outs = []
            results = dict()
            for task_idx in range(len(self.task_heads)):
                task_out = self.task_heads[task_idx](x)
                outs.append(task_out)
                task_results_list = self.task_heads[task_idx].get_bboxes(*task_out, img_metas, rescale=rescale)
                if self.task_heads[task_idx].task_name == 'Ctrb':
                    task_results = [
                        self.bbox2result_Ctrb(det_bboxes, det_labels, self.task_heads[task_idx].num_classes)
                        for det_bboxes, det_labels in task_results_list
                    ]
                    results[self.task_heads[task_idx].task_name] = task_results
                elif self.task_heads[task_idx].task_name == 'Arrow':
                    task_results = [
                        self.bbox2result_Arrow(det_bboxes, det_labels, self.task_heads[task_idx].num_classes)
                        for det_bboxes, det_labels in task_results_list
                    ]
                    results[self.task_heads[task_idx].task_name] = task_results
                elif self.task_heads[task_idx].task_name == 'Pole':
                    task_results = [
                        self.bbox2result_Pole(det_bboxes, det_labels, self.task_heads[task_idx].num_classes)
                        for det_bboxes, det_labels in task_results_list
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
