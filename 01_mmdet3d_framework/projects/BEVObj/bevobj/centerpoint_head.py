# Copyright (c) OpenMMLab. All rights reserved.
import copy
from typing import Dict, List, Optional, Tuple, Union

import torch
from mmcv.cnn import ConvModule, build_conv_layer
from mmdet.models.utils import multi_apply
from mmengine.model import BaseModule
from mmengine.structures import InstanceData
from torch import Tensor, nn

from mmdet3d.models.layers import circle_nms, nms_bev
from mmdet3d.models.utils import (clip_sigmoid, draw_heatmap_gaussian,
                                  gaussian_radius)
from mmdet3d.registry import MODELS, TASK_UTILS
from mmdet3d.structures import Det3DDataSample, xywhr2xyxyr

import numpy as np
import math
def to_numpy_float32(tensor):
    return tensor.detach().cpu().numpy().astype(np.float32) if tensor.requires_grad else tensor.cpu().numpy().astype(np.float32)

def dump(save_name, save_feature):
    np.save(save_name+'.npy', save_feature)
    save_feature.tofile(save_name+'.bin')
# Constants
PI = np.pi
MET_PI = np.pi

@MODELS.register_module()
class CenterHeadRes8(BaseModule):
    """CenterHead for CenterPoint.

    Args:
        in_channels (list[int] | int, optional): Channels of the input
            feature map. Default: [128].
        tasks (list[dict], optional): Task information including class number
            and class names. Default: None.
        bbox_coder (dict, optional): Bbox coder configs. Default: None.
        common_heads (dict, optional): Conv information for common heads.
            Default: dict().
        loss_cls (dict, optional): Config of classification loss function.
            Default: dict(type='GaussianFocalLoss', reduction='mean').
        loss_bbox (dict, optional): Config of regression loss function.
            Default: dict(type='L1Loss', reduction='none').
        separate_head (dict, optional): Config of separate head. Default: dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3)
        share_conv_channel (int, optional): Output channels for share_conv
            layer. Default: 64.
        num_heatmap_convs (int, optional): Number of conv layers for heatmap
            conv layer. Default: 2.
        conv_cfg (dict, optional): Config of conv layer.
            Default: dict(type='Conv2d')
        norm_cfg (dict, optional): Config of norm layer.
            Default: dict(type='BN2d').
        bias (str): Type of bias. Default: 'auto'.
        norm_bbox (bool): Whether normalize the bbox predictions.
            Defaults to True.
        train_cfg (dict, optional): Train-time configs. Default: None.
        test_cfg (dict, optional): Test-time configs. Default: None.
        init_cfg (dict, optional): Config for initialization.
    """

    def __init__(self,
                 in_channels: Union[List[int], int] = [128],
                 tasks: Optional[List[dict]] = None,
                 bbox_coder: Optional[dict] = None,
                 common_heads: dict = dict(),
                 loss_cls: dict = dict(
                     type='mmdet.GaussianFocalLoss', reduction='mean'),
                 loss_bbox: dict = dict(
                     type='mmdet.L1Loss', reduction='none', loss_weight=0.25),
                 loss_rot_cls: dict = dict(
                     type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=50.0),
                 loss_rot_offset: dict = dict(
                     type='mmdet.SmoothL1Loss', beta=1.0 / 9.0, loss_weight=1.0),
                 separate_head: dict = dict(
                     type='mmdet.SeparateHead',
                     init_bias=-2.19,
                     final_kernel=3),
                 share_conv_channel: int = 64,
                 num_heatmap_convs: int = 2,
                 conv_cfg: dict = dict(type='Conv2d'),
                 norm_cfg: dict = dict(type='BN2d'),
                 bias: str = 'auto',
                 norm_bbox: bool = True,
                 num_alpha_bins: int = 8,
                 train_cfg: Optional[dict] = None,
                 test_cfg: Optional[dict] = None,
                 init_cfg: Optional[dict] = None,
                 **kwargs):
        assert init_cfg is None, 'To prevent abnormal initialization ' \
            'behavior, init_cfg is not allowed to be set'
        super(CenterHeadRes8, self).__init__(init_cfg=init_cfg, **kwargs)

        # TODO we should rename this variable,
        # for example num_classes_per_task ?
        # {'num_class': 2, 'class_names': ['pedestrian', 'traffic_cone']}]
        # TODO seems num_classes is useless
        num_classes = [len(t['class_names']) for t in tasks]
        self.class_names = [t['class_names'] for t in tasks]
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.norm_bbox = norm_bbox

        self.loss_cls = MODELS.build(loss_cls)
        self.loss_bbox = MODELS.build(loss_bbox)
        self.loss_rot_cls_list = []
        for i in range(num_alpha_bins):
            loss_rot_cls_ = MODELS.build(loss_rot_cls)
            self.loss_rot_cls_list.append(loss_rot_cls_)
        self.loss_rot_offset = MODELS.build(loss_rot_offset)
        self.bbox_coder = TASK_UTILS.build(bbox_coder)
        self.num_anchor_per_locs = [n for n in num_classes]
        self.anchors = [0, -1 * PI / 4.0, -2 * PI / 4.0, -3 * PI / 4.0,
                - PI, 3 * PI / 4.0, 2 * PI / 4.0, 1 * PI / 4.0]
        self.num_alpha_bins = num_alpha_bins

        # a shared convolution
        self.shared_conv = ConvModule(
            in_channels,
            share_conv_channel,
            kernel_size=3,
            padding=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            bias=bias)

        self.task_heads = nn.ModuleList()

        for num_cls in num_classes:
            heads = copy.deepcopy(common_heads)
            heads.update(dict(heatmap=(num_cls, num_heatmap_convs)))
            separate_head.update(
                in_channels=share_conv_channel, heads=heads, num_cls=num_cls)
            self.task_heads.append(MODELS.build(separate_head))

    def forward_single(self, x: Tensor) -> dict:
        """Forward function for CenterPoint.

        Args:
            x (torch.Tensor): Input feature map with the shape of
                [B, 512, 128, 128].

        Returns:
            list[dict]: Output results for tasks.
        """
        ret_dicts = []

        x = self.shared_conv(x)

        for task in self.task_heads:
            ret_dicts.append(task(x))

        return ret_dicts

    def forward(self, feats: List[Tensor]) -> Tuple[List[Tensor]]:
        """Forward pass.

        Args:
            feats (list[torch.Tensor]): Multi-level features, e.g.,
                features produced by FPN.

        Returns:
            tuple(list[dict]): Output results for tasks.
        """
        return multi_apply(self.forward_single, feats)

    def _gather_feat(self, feat, ind, mask=None):
        """Gather feature map.

        Given feature map and index, return indexed feature map.

        Args:
            feat (torch.tensor): Feature map with the shape of [B, H*W, 10].
            ind (torch.Tensor): Index of the ground truth boxes with the
                shape of [B, max_obj].
            mask (torch.Tensor, optional): Mask of the feature map with the
                shape of [B, max_obj]. Default: None.

        Returns:
            torch.Tensor: Feature map after gathering with the shape
                of [B, max_obj, 10].
        """
        dim = feat.size(2)
        ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
        feat = feat.gather(1, ind)
        if mask is not None:
            mask = mask.unsqueeze(2).expand_as(feat)
            feat = feat[mask]
            feat = feat.view(-1, dim)
        return feat

    def get_targets(
        self,
        batch_gt_instances_3d: List[InstanceData],
    ) -> Tuple[List[Tensor]]:
        """Generate targets.

        How each output is transformed:

            Each nested list is transposed so that all same-index elements in
            each sub-list (1, ..., N) become the new sub-lists.
                [ [a0, a1, a2, ... ], [b0, b1, b2, ... ], ... ]
                ==> [ [a0, b0, ... ], [a1, b1, ... ], [a2, b2, ... ] ]

            The new transposed nested list is converted into a list of N
            tensors generated by concatenating tensors in the new sub-lists.
                [ tensor0, tensor1, tensor2, ... ]

        Args:
            batch_gt_instances_3d (list[:obj:`InstanceData`]): Batch of
                gt_instances. It usually includes ``bboxes_3d`` and\
                ``labels_3d`` attributes.

        Returns:
            Returns:
                tuple[list[torch.Tensor]]: Tuple of target including
                    the following results in order.

                - list[torch.Tensor]: Heatmap scores.
                - list[torch.Tensor]: Ground truth boxes.
                - list[torch.Tensor]: Indexes indicating the
                    position of the valid boxes.
                - list[torch.Tensor]: Masks indicating which
                    boxes are valid.
        """
        heatmaps, anno_boxes, inds, masks, weights, rot_labels, rot_regs = multi_apply(
            self.get_targets_single, batch_gt_instances_3d)
        # Transpose heatmaps
        heatmaps = list(map(list, zip(*heatmaps)))
        heatmaps = [torch.stack(hms_) for hms_ in heatmaps]
        # Transpose anno_boxes
        anno_boxes = list(map(list, zip(*anno_boxes)))
        anno_boxes = [torch.stack(anno_boxes_) for anno_boxes_ in anno_boxes]
        # Transpose inds
        inds = list(map(list, zip(*inds)))
        inds = [torch.stack(inds_) for inds_ in inds]
        # Transpose inds
        masks = list(map(list, zip(*masks)))
        masks = [torch.stack(masks_) for masks_ in masks]
        # Transpose heatmap weight
        weights = list(map(list, zip(*weights)))
        weights = [torch.stack(hms_) for hms_ in weights]

        # Transpose rot_labels
        rot_labels = list(map(list, zip(*rot_labels)))
        rot_labels = [torch.stack(rot_labels_) for rot_labels_ in rot_labels]
        # Transpose rot_reses
        rot_regs = list(map(list, zip(*rot_regs)))
        rot_regs = [torch.stack(rot_regs_) for rot_regs_ in rot_regs]
        return heatmaps, anno_boxes, inds, masks, weights, rot_labels, rot_regs

    def get_targets_single(self,
                           gt_instances_3d: InstanceData) -> Tuple[Tensor]:
        """Generate training targets for a single sample.

        Args:
            gt_instances_3d (:obj:`InstanceData`): Gt_instances of
                single data sample. It usually includes
                ``bboxes_3d`` and ``labels_3d`` attributes.

        Returns:
            tuple[list[torch.Tensor]]: Tuple of target including
                the following results in order.

                - list[torch.Tensor]: Heatmap scores.
                - list[torch.Tensor]: Ground truth boxes.
                - list[torch.Tensor]: Indexes indicating the position
                    of the valid boxes.
                - list[torch.Tensor]: Masks indicating which boxes
                    are valid.
        """
        if len(gt_instances_3d) == 0:
            if 'bboxes_3d' in gt_instances_3d:
                device = gt_instances_3d.bboxes_3d.device
            elif 'labels_3d' in gt_instances_3d:
                device = gt_instances_3d.labels_3d.device
            gt_bboxes_3d = torch.tensor(0, device=device)
            # weight = gt_bboxes_3d.new_zeros((1), dtype=torch.float32)
            weights = []
            heatmaps, anno_boxes, inds, masks, rot_labels, rot_regs = [], [], [], [], [], []
            device = gt_bboxes_3d.device
            grid_size = torch.tensor(self.train_cfg['grid_size']).to(device)
            feature_map_size = grid_size[:2] // self.train_cfg['out_size_factor']
            max_objs = self.train_cfg['max_objs'] * self.train_cfg['dense_reg']
            # 
            # pc_range = torch.tensor(self.train_cfg['point_cloud_range'])
            # voxel_size = torch.tensor(self.train_cfg['voxel_size'])

            for idx, task_head in enumerate(self.task_heads):
                heatmap = gt_bboxes_3d.new_zeros(
                    (len(self.class_names[idx]), feature_map_size[1],
                    feature_map_size[0]))

                weight = gt_bboxes_3d.new_zeros(
                    (len(self.class_names[idx]), feature_map_size[1],
                    feature_map_size[0]))

                anno_box = gt_bboxes_3d.new_zeros((max_objs, 8),
                                                dtype=torch.float32)

                ind = gt_bboxes_3d.new_zeros((max_objs), dtype=torch.int64)
                mask = gt_bboxes_3d.new_zeros((max_objs), dtype=torch.uint8)

                rot_label = gt_bboxes_3d.new_zeros((max_objs, 8), dtype=torch.int64)
                rot_res = gt_bboxes_3d.new_zeros((max_objs, 8), dtype=torch.float32)
                rot_reg = torch.stack((rot_res.sin().view(-1,1), rot_res.cos().view(-1,1)), dim=1).view(-1,self.num_alpha_bins*2)
                
                heatmaps.append(heatmap)
                anno_boxes.append(anno_box)
                masks.append(mask)
                inds.append(ind)
                weights.append(weight)
                rot_labels.append(rot_label)
                rot_regs.append(rot_reg)
            return heatmaps, anno_boxes, inds, masks, weights, rot_labels, rot_regs

        gt_labels_3d = gt_instances_3d.labels_3d
        gt_bboxes_3d = gt_instances_3d.bboxes_3d
        device = gt_labels_3d.device
        gt_bboxes_3d = torch.cat(
            (gt_bboxes_3d.gravity_center, gt_bboxes_3d.tensor[:, 3:]),
            dim=1).to(device)
        max_objs = self.train_cfg['max_objs'] * self.train_cfg['dense_reg']
        grid_size = torch.tensor(self.train_cfg['grid_size']).to(device)
        pc_range = torch.tensor(self.train_cfg['point_cloud_range'])
        voxel_size = torch.tensor(self.train_cfg['voxel_size'])

        feature_map_size = grid_size[:2] // self.train_cfg['out_size_factor']

        # reorganize the gt_dict by tasks
        task_masks = []
        flag = 0
        for class_name in self.class_names:
            task_masks.append([
                torch.where(gt_labels_3d == class_name.index(i) + flag)
                for i in class_name
            ])
            flag += len(class_name)

        task_boxes = []
        task_classes = []
        flag2 = 0
        for idx, mask in enumerate(task_masks):
            task_box = []
            task_class = []
            for m in mask:
                task_box.append(gt_bboxes_3d[m])
                # 0 is background for each task, so we need to add 1 here.
                task_class.append(gt_labels_3d[m] + 1 - flag2)
            task_boxes.append(torch.cat(task_box, axis=0).to(device))
            task_classes.append(torch.cat(task_class).long().to(device))
            flag2 += len(mask)
        draw_gaussian = draw_heatmap_gaussian
        heatmaps, anno_boxes, inds, masks, rot_labels, rot_regs = [], [], [], [], [], []
        weights = []
        for idx, task_head in enumerate(self.task_heads):
            heatmap = gt_bboxes_3d.new_zeros(
                (len(self.class_names[idx]), feature_map_size[1],
                 feature_map_size[0]))

            weight = gt_bboxes_3d.new_ones(
                    (len(self.class_names[idx]), feature_map_size[1],
                    feature_map_size[0]))

            anno_box = gt_bboxes_3d.new_zeros((max_objs, 8), #x y z l w h vx vy
                                              dtype=torch.float32)
            anno_yaw = gt_bboxes_3d.new_zeros((max_objs),
                                              dtype=torch.float32)

            ind = gt_labels_3d.new_zeros((max_objs), dtype=torch.int64)
            mask = gt_bboxes_3d.new_zeros((max_objs), dtype=torch.uint8)

            num_objs = min(task_boxes[idx].shape[0], max_objs)

            for k in range(num_objs):
                cls_id = task_classes[idx][k] - 1

                length = task_boxes[idx][k][3]
                width = task_boxes[idx][k][4]
                length = length / voxel_size[0] / self.train_cfg[
                    'out_size_factor']
                width = width / voxel_size[1] / self.train_cfg[
                    'out_size_factor']

                # if (gt_bboxes_3d[:,0]>0).all() > 0:
                #     weight = self.mask_weight(weight, cls_id, pc_range, voxel_size)

                if width > 0 and length > 0:
                    radius = gaussian_radius(
                        (width, length),
                        min_overlap=self.train_cfg['gaussian_overlap'])
                    radius = max(self.train_cfg['min_radius'], int(radius))

                    # be really careful for the coordinate system of
                    # your box annotation.
                    x, y, z = task_boxes[idx][k][0], task_boxes[idx][k][
                        1], task_boxes[idx][k][2]

                    coor_x = (
                        x - pc_range[0]
                    ) / voxel_size[0] / self.train_cfg['out_size_factor']
                    coor_y = (
                        y - pc_range[1]
                    ) / voxel_size[1] / self.train_cfg['out_size_factor']

                    center = torch.tensor([coor_x, coor_y],
                                          dtype=torch.float32,
                                          device=device)
                    center_int = center.to(torch.int32)

                    # throw out not in range objects to avoid out of array
                    # area when creating the heatmap
                    if not (0 <= center_int[0] < feature_map_size[0]
                            and 0 <= center_int[1] < feature_map_size[1]):
                        continue

                    draw_gaussian(heatmap[cls_id], center_int, radius)

                    new_idx = k
                    x, y = center_int[0], center_int[1]

                    assert (y * feature_map_size[0] + x <
                            feature_map_size[0] * feature_map_size[1])

                    ind[new_idx] = y * feature_map_size[0] + x
                    mask[new_idx] = 1
                    # TODO: support other outdoor dataset
                    vx, vy = task_boxes[idx][k][7:]


                    ###########['cone'],['crashbarrels']这2类heading拍死为0度                  
                    if idx==5 or idx==7:
                        rot = 0
                    else:
                        rot = task_boxes[idx][k][6]

                    box_dim = task_boxes[idx][k][3:6]

                    if self.norm_bbox:
                        box_dim = box_dim.log()
                    anno_box[new_idx] = torch.cat([
                        center - torch.tensor([x, y], device=device),
                        z.unsqueeze(0), box_dim,
                        vx.unsqueeze(0),
                        vy.unsqueeze(0)
                    ])
                    anno_yaw[new_idx] = rot

            # new rot function
            anchors_device = torch.Tensor(self.anchors).to(device)
            rot_label, rot_res = self.alpha_to_rot_res8(anno_yaw, anchors_device)
            rot_reg = torch.stack((rot_res.sin().view(-1,1), rot_res.cos().view(-1,1)), dim=1).view(-1,self.num_alpha_bins*2)
            heatmaps.append(heatmap)
            anno_boxes.append(anno_box)
            masks.append(mask)
            inds.append(ind)
            rot_labels.append(rot_label)
            rot_regs.append(rot_reg)
            weights.append(weight)
        return heatmaps, anno_boxes, inds, masks, weights, rot_labels, rot_regs

    def mask_weight(self, weight, idx, pc_range, voxel_size):
        x = pc_range[0]/2
        y = 0
        coor_x = (
                x - pc_range[0]
            ) / voxel_size[0] / self.train_cfg['out_size_factor']
        coor_y = (
            y - pc_range[1]
        ) / voxel_size[1] / self.train_cfg['out_size_factor']

        center_int = [coor_x, coor_y]
        radius = (0-pc_range[0], pc_range[4]-pc_range[1])
        weight[idx] = self.mask_back(weight[idx],center_int, int(radius[0]/2),int(radius[1]/2))
        return weight

    def mask_back(self, heatmap: Tensor,
                        center: List[int],
                        radius_x: int,
                        radius_y: int,
                        k: int = 1) -> Tensor:
        """mask heatmap.

        Args:
            heatmap (Tensor): Input heatmap, the gaussian kernel will cover on
                it and maintain the max value.
            center (List[int]): Coord of gaussian kernel's center.
            radius_x (int): X-axis radius of gaussian kernel.
            radius_y (int): Y-axis radius of gaussian kernel.
            k (int): Coefficient of gaussian kernel. Defaults to 1.

        Returns:
            out_heatmap (Tensor): Updated heatmap covered by gaussian kernel.
        """
        x, y = int(center[0]), int(center[1])
        height, width = heatmap.shape[0:2]

        left, right = min(x, radius_x), min(width - x, radius_x + 1)
        top, bottom = min(y, radius_y), min(height - y, radius_y + 1)

        heatmap[y - top:y + bottom, x - left:x + right] = 0

        return heatmap

    def loss(self, pts_feats: List[Tensor],
             batch_data_samples: List[Det3DDataSample], *args,
             **kwargs) -> Dict[str, Tensor]:
        """Forward function for point cloud branch.

        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`, .

        Returns:
            dict: Losses of each branch.
        """
        outs = self(pts_feats)
        batch_gt_instance_3d = []
        for data_sample in batch_data_samples:
            batch_gt_instance_3d.append(data_sample.gt_instances_3d)
        losses = self.loss_by_feat(outs, batch_gt_instance_3d)
        return losses

    def loss_by_feat(self, preds_dicts: Tuple[List[dict]],
                     batch_gt_instances_3d: List[InstanceData], *args,
                     **kwargs):
        """Loss function for CenterHead.

        Args:
            preds_dicts (tuple[list[dict]]): Prediction results of
                multiple tasks. The outer tuple indicate  different
                tasks head, and the internal list indicate different
                FPN level.
            batch_gt_instances_3d (list[:obj:`InstanceData`]): Batch of
                gt_instances. It usually includes ``bboxes_3d`` and\
                ``labels_3d`` attributes.

        Returns:
            dict[str,torch.Tensor]: Loss of heatmap and bbox of each task.
        """

        heatmaps, anno_boxes, inds, masks, weights, rot_labels, rot_regs = self.get_targets(
            batch_gt_instances_3d)
        loss_dict = dict()
        for task_id, preds_dict in enumerate(preds_dicts):
            # heatmap focal loss
            preds_dict[0]['heatmap'] = clip_sigmoid(preds_dict[0]['heatmap'])
            num_pos = heatmaps[task_id].eq(1).float().sum().item()
            loss_heatmap = self.loss_cls(
                preds_dict[0]['heatmap'],
                heatmaps[task_id],
                avg_factor=max(num_pos, 1),
                weight=weights[task_id])
            target_box = anno_boxes[task_id]
            # reconstruct the anno_box from multiple reg heads
            preds_dict[0]['anno_box'] = torch.cat(
                (preds_dict[0]['reg'], preds_dict[0]['height'],
                 preds_dict[0]['dim'], preds_dict[0]['vel']),
                dim=1)
            pred_rot_offset = preds_dict[0]['rot_off']
            pred_rot_label = preds_dict[0]['rot_lb']

            # Regression loss for dimension, offset, height, rotation
            ind = inds[task_id]
            num = masks[task_id].float().sum()
            pred = preds_dict[0]['anno_box'].permute(0, 2, 3, 1).contiguous()
            pred = pred.view(pred.size(0), -1, pred.size(3))
            pred = self._gather_feat(pred, ind)
            pred_rot_offset = pred_rot_offset.permute(0, 2, 3, 1).contiguous()
            pred_rot_offset = pred_rot_offset.view(pred_rot_offset.size(0), -1, pred_rot_offset.size(3))
            pred_rot_offset = self._gather_feat(pred_rot_offset, ind)
            pred_rot_label = pred_rot_label.permute(0, 2, 3, 1).contiguous()
            pred_rot_label = pred_rot_label.view(pred_rot_label.size(0), -1, pred_rot_label.size(3))
            pred_rot_label = self._gather_feat(pred_rot_label, ind)
            mask = masks[task_id].unsqueeze(2).expand_as(target_box).float()
            isnotnan = (~torch.isnan(target_box)).float()
            mask *= isnotnan

            code_weights = self.train_cfg.get('code_weights', None)
            bbox_weights = mask * mask.new_tensor(code_weights)
            rot_mask = torch.stack((mask.view(-1,1), mask.view(-1,1)), dim=2).view(pred.size(0), -1, self.num_alpha_bins*2)
            rot_offset_weight = rot_mask * rot_mask.new_tensor(1.)
            loss_bbox = self.loss_bbox(
                pred, target_box, bbox_weights, avg_factor=(num + 1e-4))
            loss_rot_reg = self.loss_rot_offset(
                pred_rot_offset, rot_regs[task_id], rot_offset_weight, avg_factor=(num + 1e-6))

            loss_rot_cls = 0
            for i in range(self.num_alpha_bins):
                rot_avg_factor = (rot_labels[task_id][..., i] != -1).sum()
                pred = pred_rot_label[..., i]
                label = rot_labels[task_id][..., i].float()
                weight = rot_offset_weight[..., i]
                loss_rot_cls_tmp = self.loss_rot_cls_list[i](pred, label, weight, ignore_index=-1)
                loss_rot_cls += loss_rot_cls_tmp
            loss_rot_cls = loss_rot_cls / self.num_alpha_bins

            loss_dict[f'task{task_id}.loss_heatmap'] = loss_heatmap
            loss_dict[f'task{task_id}.loss_bbox'] = loss_bbox
            loss_dict[f'task{task_id}.loss_rot_cls'] = torch.nan_to_num(loss_rot_cls)
            loss_dict[f'task{task_id}.loss_rot_reg'] = torch.nan_to_num(loss_rot_reg)
        return loss_dict

    def predict(self,
                pts_feats: Dict[str, torch.Tensor],
                batch_data_samples: List[Det3DDataSample],
                rescale=True,
                **kwargs) -> List[InstanceData]:
        """
        Args:
            pts_feats (dict): Point features..
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes meta information of data.
            rescale (bool): Whether rescale the resutls to
                the original scale.

        Returns:
            list[:obj:`InstanceData`]: List of processed predictions. Each
            InstanceData contains 3d Bounding boxes and corresponding
            scores and labels.
        """
        preds_dict = self(pts_feats)
        batch_size = len(batch_data_samples)
        batch_input_metas = []
        for batch_index in range(batch_size):
            metainfo = batch_data_samples[batch_index].metainfo
            batch_input_metas.append(metainfo)

        results_list = self.predict_by_feat(
            preds_dict, batch_input_metas, rescale=rescale, **kwargs)
        return results_list

    def predict_by_feat(self, preds_dicts: Tuple[List[dict]],
                        batch_input_metas: List[dict], *args,
                        **kwargs) -> List[InstanceData]:
        """Generate bboxes from bbox head predictions.

        Args:
            preds_dicts (tuple[list[dict]]): Prediction results of
                multiple tasks. The outer tuple indicate  different
                tasks head, and the internal list indicate different
                FPN level.
            batch_input_metas (list[dict]): Meta info of multiple
                inputs.

        Returns:
            list[:obj:`InstanceData`]: Instance prediction
            results of each sample after the post process.
            Each item usually contains following keys.

                - scores_3d (Tensor): Classification scores, has a shape
                  (num_instance, )
                - labels_3d (Tensor): Labels of bboxes, has a shape
                  (num_instances, ).
                - bboxes_3d (:obj:`LiDARInstance3DBoxes`): Prediction
                  of bboxes, contains a tensor with shape
                  (num_instances, 7) or (num_instances, 9), and
                  the last 2 dimensions of 9 is
                  velocity.
        """
        rets = []
        # reg_rst = []
        # height_rst = []
        # dim_rst = []
        # rot_cls_rst = []
        # rot_off_rst = []
        # vel_rst = []
        # heatmap_rst = []
        for task_id, preds_dict in enumerate(preds_dicts):
            # print(task_id)
            # heatmap_rst.append(preds_dict[0]['heatmap'])
            # reg_rst.append(preds_dict[0]['reg'])
            # height_rst.append(preds_dict[0]['height'])
            # dim_rst.append(preds_dict[0]['dim'])
            # rot_cls_rst.append(preds_dict[0]['rot_lb'])
            # rot_off_rst.append(preds_dict[0]['rot_off'])
            # vel_rst.append(preds_dict[0]['vel'])

            num_class_with_bg = self.num_classes[task_id]
            batch_size = preds_dict[0]['heatmap'].shape[0]
            batch_heatmap = preds_dict[0]['heatmap'].sigmoid()

            batch_reg = preds_dict[0]['reg']
            batch_hei = preds_dict[0]['height']

            if self.norm_bbox:
                batch_dim = torch.exp(preds_dict[0]['dim'])
            else:
                batch_dim = preds_dict[0]['dim']

            # parse yaw angle from classier
            anchors_device = torch.Tensor(self.anchors).to(batch_heatmap.device)
            batch_rot_cls_pred = preds_dict[0]['rot_lb']
            batch_rot_offset_pred = preds_dict[0]['rot_off']

            if 'vel' in preds_dict[0]:
                batch_vel = preds_dict[0]['vel']
            else:
                batch_vel = None
            temp = self.bbox_coder.decode(
                batch_heatmap,
                batch_rot_cls_pred,
                batch_rot_offset_pred,
                anchors_device,
                batch_hei,
                batch_dim,
                batch_vel,
                reg=batch_reg,
                task_id=task_id)
            
            #--------------------------------------------------- debug --------------------------------------------
            # import numpy as np
            # import mmengine
            # imglist_filename = batch_input_metas[0]['img_path']
            # namelist = str(imglist_filename[0]).split('/',3)[-1].rsplit('/',1)[0]
            # file_name = namelist.replace('/', '-')
            # tasks=[
            # dict(num_class=1, class_names=['smallvehicle']),
            # dict(num_class=1, class_names=['bigvehicle']),
            # dict(num_class=3, class_names=['bicyclist', 'tricyclist', 'bicycle']),
            # dict(num_class=1, class_names=['pedestrian']),
            # dict(num_class=1, class_names=['cone']),
            # dict(num_class=1, class_names=['waterhorse']),
            # dict(num_class=1, class_names=['crashbarrels']) # change1: split
            # ],
            # visual_dir = 'data/multimodal_data/pkl/pkl_test/pkl_obj/eval/lidar_centerhead_lanehead_release_v6_0101_step2_ped_up/head_heatmap'
            # mmengine.mkdir_or_exist(visual_dir)
            # if task_id == 3:
            #     np.save(f'{visual_dir}/{file_name}_{task_id}.npy', batch_heatmap.cpu().detach().numpy())
            #--------------------------------------------------- debug --------------------------------------------
            assert self.test_cfg['nms_type'] in ['circle', 'rotate']
            batch_reg_preds = [box['bboxes'] for box in temp]
            batch_cls_preds = [box['scores'] for box in temp]
            batch_cls_labels = [box['labels'] for box in temp]
            if self.test_cfg['nms_type'] == 'circle':
                ret_task = []
                for i in range(batch_size):
                    boxes3d = temp[i]['bboxes']
                    scores = temp[i]['scores']
                    labels = temp[i]['labels']
                    centers = boxes3d[:, [0, 1]]
                    boxes = torch.cat([centers, scores.view(-1, 1)], dim=1)
                    keep = torch.tensor(
                        circle_nms(
                            boxes.detach().cpu().numpy(),
                            self.test_cfg['min_radius'][task_id],
                            post_max_size=self.test_cfg['post_max_size']),
                        dtype=torch.long,
                        device=boxes.device)

                    boxes3d = boxes3d[keep]
                    scores = scores[keep]
                    labels = labels[keep]
                    ret = dict(bboxes=boxes3d, scores=scores, labels=labels)
                    ret_task.append(ret)
                rets.append(ret_task)
            else:
                rets.append(
                    self.get_task_detections(num_class_with_bg,
                                             batch_cls_preds, batch_reg_preds,
                                             batch_cls_labels,
                                             batch_input_metas))

        # Merge branches results
        num_samples = len(rets[0])

        ret_list = []
        for i in range(num_samples):
            temp_instances = InstanceData()
            for k in rets[0][i].keys():
                if k == 'bboxes':
                    bboxes = torch.cat([ret[i][k] for ret in rets])
                    bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
                    from mmdet3d.structures import  LiDARInstance3DBoxes
                    batch_input_metas[i].update({"box_type_3d":LiDARInstance3DBoxes})
                    bboxes = batch_input_metas[i]['box_type_3d'](
                        bboxes, self.bbox_coder.code_size)
                elif k == 'scores':
                    scores = torch.cat([ret[i][k] for ret in rets])
                elif k == 'labels':
                    flag = 0
                    for j, num_class in enumerate(self.num_classes):
                        rets[j][i][k] += flag
                        flag += num_class
                    labels = torch.cat([ret[i][k].int() for ret in rets])
            temp_instances.bboxes_3d = bboxes
            temp_instances.scores_3d = scores
            temp_instances.labels_3d = labels
            ret_list.append(temp_instances)

        # reg_rst = torch.cat(reg_rst, dim=1)
        # height_rst = torch.cat(height_rst, dim=1)
        # dim_rst = torch.exp(torch.cat(dim_rst, dim=1))
        # rot_cls_rst = torch.cat(rot_cls_rst, dim=1)
        # rot_off_rst = torch.cat(rot_off_rst, dim=1)
        # vel_rst = torch.cat(vel_rst, dim=1)
        # heatmap_rst = torch.cat(heatmap_rst, dim=1).sigmoid()
        # dump('work_dirs/test/duifen/obj_heatmap', to_numpy_float32(heatmap_rst))
        # dump('work_dirs/test/duifen/obj_reg', to_numpy_float32(reg_rst))
        # dump('work_dirs/test/duifen/obj_height', to_numpy_float32(height_rst))
        # dump('work_dirs/test/duifen/obj_dim', to_numpy_float32(dim_rst))
        # dump('work_dirs/test/duifen/obj_rot_cls', to_numpy_float32(rot_cls_rst))
        # dump('work_dirs/test/duifen/obj_rot_off', to_numpy_float32(rot_off_rst))
        # dump('work_dirs/test/duifen/obj_vel', to_numpy_float32(vel_rst))
        return ret_list

    def get_task_detections(self, num_class_with_bg, batch_cls_preds,
                            batch_reg_preds, batch_cls_labels, img_metas):
        """Rotate nms for each task.

        Args:
            num_class_with_bg (int): Number of classes for the current task.
            batch_cls_preds (list[torch.Tensor]): Prediction score with the
                shape of [N].
            batch_reg_preds (list[torch.Tensor]): Prediction bbox with the
                shape of [N, 9].
            batch_cls_labels (list[torch.Tensor]): Prediction label with the
                shape of [N].
            img_metas (list[dict]): Meta information of each sample.

        Returns:
            list[dict[str: torch.Tensor]]: contains the following keys:

                -bboxes (torch.Tensor): Prediction bboxes after nms with the
                    shape of [N, 9].
                -scores (torch.Tensor): Prediction scores after nms with the
                    shape of [N].
                -labels (torch.Tensor): Prediction labels after nms with the
                    shape of [N].
        """
        predictions_dicts = []
        post_center_range = self.test_cfg['post_center_limit_range']
        if len(post_center_range) > 0:
            post_center_range = torch.tensor(
                post_center_range,
                dtype=batch_reg_preds[0].dtype,
                device=batch_reg_preds[0].device)

        for i, (box_preds, cls_preds, cls_labels) in enumerate(
                zip(batch_reg_preds, batch_cls_preds, batch_cls_labels)):

            # Apply NMS in bird eye view

            # get the highest score per prediction, then apply nms
            # to remove overlapped box.
            if num_class_with_bg == 1:
                top_scores = cls_preds.squeeze(-1)
                top_labels = torch.zeros(
                    cls_preds.shape[0],
                    device=cls_preds.device,
                    dtype=torch.long)

            else:
                top_labels = cls_labels.long()
                top_scores = cls_preds.squeeze(-1)

            if self.test_cfg['score_threshold'] > 0.0:
                thresh = torch.tensor(
                    [self.test_cfg['score_threshold']],
                    device=cls_preds.device).type_as(cls_preds)
                top_scores_keep = top_scores >= thresh
                top_scores = top_scores.masked_select(top_scores_keep)

            if top_scores.shape[0] != 0:
                if self.test_cfg['score_threshold'] > 0.0:
                    box_preds = box_preds[top_scores_keep]
                    top_labels = top_labels[top_scores_keep]
                from mmdet3d.structures import  LiDARInstance3DBoxes
                img_metas[i].update({"box_type_3d":LiDARInstance3DBoxes})
                boxes_for_nms = xywhr2xyxyr(img_metas[i]['box_type_3d'](
                    box_preds[:, :], self.bbox_coder.code_size).bev)
                # the nms in 3d detection just remove overlap boxes.

                selected = nms_bev(
                    boxes_for_nms,
                    top_scores,
                    thresh=self.test_cfg['nms_thr'],
                    pre_max_size=self.test_cfg['pre_max_size'],
                    post_max_size=self.test_cfg['post_max_size'])
            else:
                selected = []

            # if selected is not None:
            selected_boxes = box_preds[selected]
            selected_labels = top_labels[selected]
            selected_scores = top_scores[selected]

            # finally generate predictions.
            if selected_boxes.shape[0] != 0:
                box_preds = selected_boxes
                scores = selected_scores
                label_preds = selected_labels
                final_box_preds = box_preds
                final_scores = scores
                final_labels = label_preds
                if post_center_range is not None:
                    mask = (final_box_preds[:, :3] >=
                            post_center_range[:3]).all(1)
                    mask &= (final_box_preds[:, :3] <=
                             post_center_range[3:]).all(1)
                    predictions_dict = dict(
                        bboxes=final_box_preds[mask],
                        scores=final_scores[mask],
                        labels=final_labels[mask])
                else:
                    predictions_dict = dict(
                        bboxes=final_box_preds,
                        scores=final_scores,
                        labels=final_labels)
            else:
                dtype = batch_reg_preds[0].dtype
                device = batch_reg_preds[0].device
                predictions_dict = dict(
                    bboxes=torch.zeros([0, self.bbox_coder.code_size],
                                       dtype=dtype,
                                       device=device),
                    scores=torch.zeros([0], dtype=dtype, device=device),
                    labels=torch.zeros([0],
                                       dtype=top_labels.dtype,
                                       device=device))

            predictions_dicts.append(predictions_dict)
        return predictions_dicts

    def degree_to_radian(self, degree):
        return degree * math.pi / 180.0

    def recitify(self, alpha):
        result = alpha
        result = torch.where(alpha>PI, alpha-2*PI, alpha)
        result = torch.where(result<-PI, alpha+2 * PI, result)
        return result

    def alpha_to_rot_res8(self, alpha, anchor):
        num_gt = len(alpha)
        ralpha = self.recitify(alpha)
        gap = self.degree_to_radian(10.0)

        rot_label = alpha.new_zeros((num_gt, 8), dtype=torch.int64)
        rot_res = alpha.new_zeros((num_gt, 8), dtype=torch.float32)

        anchor_lefts = [ 
            MET_PI / 8.0 + gap, -1 * MET_PI / 8.0 + gap, -3 * MET_PI / 8.0 + gap, -5 * MET_PI / 8.0 + gap, -7 * MET_PI / 8.0 + gap,
            7 * MET_PI / 8.0 + gap, 5 * MET_PI / 8.0 + gap, 3 * MET_PI / 8.0 + gap
        ]
        anchor_rights = [
            -MET_PI / 8.0 - gap, -3 * MET_PI / 8.0 - gap, -5 * MET_PI / 8.0 - gap, -7 * MET_PI / 8.0 - gap, 7 * MET_PI / 8.0 - gap, 
            5 * MET_PI / 8.0 - gap, 3 * MET_PI / 8.0 - gap, 1 * MET_PI / 8.0 - gap
        ]
        for anchor_index in range(self.num_alpha_bins):
            if anchor_index == 4:
                # index_0 = torch.where((ralpha > anchor_rights[anchor_index]) & (ralpha < PI))[0]
                # index_1 = torch.where((ralpha < anchor_lefts[anchor_index]) & (ralpha > -PI))[0]
                # if index_0.shape[0] != 0:
                #     index = index_0
                # else:
                #     index = index_1
                index = torch.where((ralpha > anchor_rights[anchor_index]) | (ralpha < anchor_lefts[anchor_index]))[0]
            else:
                index = torch.where((ralpha > anchor_rights[anchor_index]) & (ralpha < anchor_lefts[anchor_index]))[0]
            rot_label[index, anchor_index] = 1
            rot_res[index, anchor_index] = self.recitify(ralpha[index] - anchor[anchor_index])

        return rot_label, rot_res
