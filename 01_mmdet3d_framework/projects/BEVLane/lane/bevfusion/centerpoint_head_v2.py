# Copyright (c) OpenMMLab. All rights reserved.
import copy
from typing import Dict, List, Optional, Tuple, Union

import torch
from mmcv.cnn import ConvModule, build_conv_layer
from mmdet.models.utils import multi_apply
from mmengine.model import BaseModule
from mmengine.structures import InstanceData
from torch import Tensor, nn

from mmdet3d.models.utils import (clip_sigmoid, draw_heatmap_gaussian,get_ellip_gaussian_2D,
                                  gaussian_radius)
from mmdet3d.registry import MODELS, TASK_UTILS
from mmdet3d.structures import Det3DDataSample, xywhr2xyxyr
# from ..layers import circle_nms, nms_bev
from mmdet3d.models.dense_heads import CenterHead

@MODELS.register_module()
class CenterHeadV2(CenterHead):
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
                 train_cfg: Optional[dict] = None,
                 test_cfg: Optional[dict] = None,
                 init_cfg: Optional[dict] = None,
                 **kwargs):
        assert init_cfg is None, 'To prevent abnormal initialization ' \
            'behavior, init_cfg is not allowed to be set'
        super(CenterHeadV2, self).__init__( in_channels,
                                            tasks,
                                            bbox_coder,
                                            common_heads,
                                            loss_cls,
                                            loss_bbox,
                                            separate_head,
                                            share_conv_channel,
                                            num_heatmap_convs,
                                            conv_cfg,
                                            norm_cfg,
                                            bias,
                                            norm_bbox,
                                            train_cfg,
                                            test_cfg,
                                            init_cfg,
                                            **kwargs)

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
        heatmaps, anno_boxes, inds, masks, weights = multi_apply(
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
        return heatmaps, anno_boxes, inds, masks, weights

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
            heatmaps, anno_boxes, inds, masks = [], [], [], []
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

                anno_box = gt_bboxes_3d.new_zeros((max_objs, 10),
                                                dtype=torch.float32)

                ind = gt_bboxes_3d.new_zeros((max_objs), dtype=torch.int64)
                mask = gt_bboxes_3d.new_zeros((max_objs), dtype=torch.uint8)

                heatmaps.append(heatmap)
                anno_boxes.append(anno_box)
                masks.append(mask)
                inds.append(ind)
                weights.append(weight)
            return heatmaps, anno_boxes, inds, masks, weights

        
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
        heatmaps, anno_boxes, inds, masks = [], [], [], []

        weights = []
        for idx, task_head in enumerate(self.task_heads):
            heatmap = gt_bboxes_3d.new_zeros(
                (len(self.class_names[idx]), feature_map_size[1],
                 feature_map_size[0]))

            weight = gt_bboxes_3d.new_ones(
                    (len(self.class_names[idx]), feature_map_size[1],
                    feature_map_size[0]))

           
            anno_box = gt_bboxes_3d.new_zeros((max_objs, 10),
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

                # weight = self.mask_weight(gt_bboxes_3d, weight, idx, pc_range, voxel_size)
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
                    rot = task_boxes[idx][k][6]
                    box_dim = task_boxes[idx][k][3:6]
                    if self.norm_bbox:
                        box_dim = box_dim.log()
                    anno_box[new_idx] = torch.cat([
                        center - torch.tensor([x, y], device=device),
                        z.unsqueeze(0), box_dim,
                        torch.sin(rot).unsqueeze(0),
                        torch.cos(rot).unsqueeze(0),
                        vx.unsqueeze(0),
                        vy.unsqueeze(0)
                    ])

            heatmaps.append(heatmap)
            anno_boxes.append(anno_box)
            masks.append(mask)
            inds.append(ind)
            weights.append(weight)
        return heatmaps, anno_boxes, inds, masks,weights

    # def mask_weight(self, gt_bboxes_3d, weight, idx, pc_range, voxel_size):
    #      # check use forward lidar obstacle
    #     if (gt_bboxes_3d[:,0]>0).all() > 0:
    #         x = pc_range[0]/2
    #         y = 0
    #         coor_x = (
    #                 x - pc_range[0]
    #             ) / voxel_size[0] / self.train_cfg['out_size_factor']
    #         coor_y = (
    #             y - pc_range[1]
    #         ) / voxel_size[1] / self.train_cfg['out_size_factor']

    #         center_int = [coor_x, coor_y]
    #         radius = (0-pc_range[0], pc_range[4]-pc_range[1])
    #         get_ellip_gaussian_2D(weight[idx],center_int, int(radius[0]/2),int(radius[1]/2))
    #     return weight

    def draw_heatmap_gaussianv2(heatmap: Tensor,
                          center: Tensor,
                          radius: Tuple[int, int],
                          k: int = 1) -> Tensor:
        """Get gaussian masked heatmap.

        Args:
            heatmap (Tensor): Heatmap to be masked.
            center (Tensor): Center coord of the heatmap.
            radius (int): Radius of gaussian.
            k (int): Multiple of masked_gaussian. Defaults to 1.

        Returns:
            Tensor: Masked heatmap.
        """
        diameter = 2 * radius + 1
        gaussian = gaussian_2d(diameter, sigma=diameter / 6)

        x, y = int(center[0]), int(center[1])

        height, width = heatmap.shape[0:2]

        left, right = min(x, radius), min(width - x, radius + 1)
        top, bottom = min(y, radius), min(height - y, radius + 1)

        masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
        masked_gaussian = torch.from_numpy(
            gaussian[radius - top:radius + bottom,
                    radius - left:radius + right]).to(heatmap.device,
                                                    torch.float32)
        if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
            torch.max(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
        return heatmap

    # def check_forward_lidar(self, gt_bboxes_3d):
    #     if bboxes_3d[..., :3]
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

        heatmaps, anno_boxes, inds, masks, weights = self.get_targets(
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
                 preds_dict[0]['dim'], preds_dict[0]['rot'],
                 preds_dict[0]['vel']),
                dim=1)

            # Regression loss for dimension, offset, height, rotation
            ind = inds[task_id]
            num = masks[task_id].float().sum()
            pred = preds_dict[0]['anno_box'].permute(0, 2, 3, 1).contiguous()
            pred = pred.view(pred.size(0), -1, pred.size(3))
            pred = self._gather_feat(pred, ind)
            mask = masks[task_id].unsqueeze(2).expand_as(target_box).float()
            isnotnan = (~torch.isnan(target_box)).float()
            mask *= isnotnan

            code_weights = self.train_cfg.get('code_weights', None)
            bbox_weights = mask * mask.new_tensor(code_weights)
            loss_bbox = self.loss_bbox(
                pred, target_box, bbox_weights, avg_factor=(num + 1e-4))
            loss_dict[f'task{task_id}.loss_heatmap'] = loss_heatmap
            loss_dict[f'task{task_id}.loss_bbox'] = loss_bbox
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

    # def predict_by_feat(self, preds_dicts: Tuple[List[dict]],
    #                     batch_input_metas: List[dict], *args,
    #                     **kwargs) -> List[InstanceData]:
    #     """Generate bboxes from bbox head predictions.

    #     Args:
    #         preds_dicts (tuple[list[dict]]): Prediction results of
    #             multiple tasks. The outer tuple indicate  different
    #             tasks head, and the internal list indicate different
    #             FPN level.
    #         batch_input_metas (list[dict]): Meta info of multiple
    #             inputs.

    #     Returns:
    #         list[:obj:`InstanceData`]: Instance prediction
    #         results of each sample after the post process.
    #         Each item usually contains following keys.

    #             - scores_3d (Tensor): Classification scores, has a shape
    #               (num_instance, )
    #             - labels_3d (Tensor): Labels of bboxes, has a shape
    #               (num_instances, ).
    #             - bboxes_3d (:obj:`LiDARInstance3DBoxes`): Prediction
    #               of bboxes, contains a tensor with shape
    #               (num_instances, 7) or (num_instances, 9), and
    #               the last 2 dimensions of 9 is
    #               velocity.
    #     """
    #     rets = []
    #     for task_id, preds_dict in enumerate(preds_dicts):
    #         num_class_with_bg = self.num_classes[task_id]
    #         batch_size = preds_dict[0]['heatmap'].shape[0]
    #         batch_heatmap = preds_dict[0]['heatmap'].sigmoid()

    #         batch_reg = preds_dict[0]['reg']
    #         batch_hei = preds_dict[0]['height']

    #         if self.norm_bbox:
    #             batch_dim = torch.exp(preds_dict[0]['dim'])
    #         else:
    #             batch_dim = preds_dict[0]['dim']

    #         batch_rots = preds_dict[0]['rot'][:, 0].unsqueeze(1)
    #         batch_rotc = preds_dict[0]['rot'][:, 1].unsqueeze(1)

    #         if 'vel' in preds_dict[0]:
    #             batch_vel = preds_dict[0]['vel']
    #         else:
    #             batch_vel = None
    #         temp = self.bbox_coder.decode(
    #             batch_heatmap,
    #             batch_rots,
    #             batch_rotc,
    #             batch_hei,
    #             batch_dim,
    #             batch_vel,
    #             reg=batch_reg,
    #             task_id=task_id)
    #         assert self.test_cfg['nms_type'] in ['circle', 'rotate']
    #         batch_reg_preds = [box['bboxes'] for box in temp]
    #         batch_cls_preds = [box['scores'] for box in temp]
    #         batch_cls_labels = [box['labels'] for box in temp]
    #         if self.test_cfg['nms_type'] == 'circle':
    #             ret_task = []
    #             for i in range(batch_size):
    #                 boxes3d = temp[i]['bboxes']
    #                 scores = temp[i]['scores']
    #                 labels = temp[i]['labels']
    #                 centers = boxes3d[:, [0, 1]]
    #                 boxes = torch.cat([centers, scores.view(-1, 1)], dim=1)
    #                 keep = torch.tensor(
    #                     circle_nms(
    #                         boxes.detach().cpu().numpy(),
    #                         self.test_cfg['min_radius'][task_id],
    #                         post_max_size=self.test_cfg['post_max_size']),
    #                     dtype=torch.long,
    #                     device=boxes.device)

    #                 boxes3d = boxes3d[keep]
    #                 scores = scores[keep]
    #                 labels = labels[keep]
    #                 ret = dict(bboxes=boxes3d, scores=scores, labels=labels)
    #                 ret_task.append(ret)
    #             rets.append(ret_task)
    #         else:
    #             rets.append(
    #                 self.get_task_detections(num_class_with_bg,
    #                                          batch_cls_preds, batch_reg_preds,
    #                                          batch_cls_labels,
    #                                          batch_input_metas))

    #     # Merge branches results
    #     num_samples = len(rets[0])

    #     ret_list = []
    #     for i in range(num_samples):
    #         temp_instances = InstanceData()
    #         for k in rets[0][i].keys():
    #             if k == 'bboxes':
    #                 bboxes = torch.cat([ret[i][k] for ret in rets])
    #                 bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
    #                 bboxes = batch_input_metas[i]['box_type_3d'](
    #                     bboxes, self.bbox_coder.code_size)
    #             elif k == 'scores':
    #                 scores = torch.cat([ret[i][k] for ret in rets])
    #             elif k == 'labels':
    #                 flag = 0
    #                 for j, num_class in enumerate(self.num_classes):
    #                     rets[j][i][k] += flag
    #                     flag += num_class
    #                 labels = torch.cat([ret[i][k].int() for ret in rets])
    #         temp_instances.bboxes_3d = bboxes
    #         temp_instances.scores_3d = scores
    #         temp_instances.labels_3d = labels
    #         ret_list.append(temp_instances)
    #     return ret_list

    # def get_task_detections(self, num_class_with_bg, batch_cls_preds,
    #                         batch_reg_preds, batch_cls_labels, img_metas):
    #     """Rotate nms for each task.

    #     Args:
    #         num_class_with_bg (int): Number of classes for the current task.
    #         batch_cls_preds (list[torch.Tensor]): Prediction score with the
    #             shape of [N].
    #         batch_reg_preds (list[torch.Tensor]): Prediction bbox with the
    #             shape of [N, 9].
    #         batch_cls_labels (list[torch.Tensor]): Prediction label with the
    #             shape of [N].
    #         img_metas (list[dict]): Meta information of each sample.

    #     Returns:
    #         list[dict[str: torch.Tensor]]: contains the following keys:

    #             -bboxes (torch.Tensor): Prediction bboxes after nms with the
    #                 shape of [N, 9].
    #             -scores (torch.Tensor): Prediction scores after nms with the
    #                 shape of [N].
    #             -labels (torch.Tensor): Prediction labels after nms with the
    #                 shape of [N].
    #     """
    #     predictions_dicts = []
    #     post_center_range = self.test_cfg['post_center_limit_range']
    #     if len(post_center_range) > 0:
    #         post_center_range = torch.tensor(
    #             post_center_range,
    #             dtype=batch_reg_preds[0].dtype,
    #             device=batch_reg_preds[0].device)

    #     for i, (box_preds, cls_preds, cls_labels) in enumerate(
    #             zip(batch_reg_preds, batch_cls_preds, batch_cls_labels)):

    #         # Apply NMS in bird eye view

    #         # get the highest score per prediction, then apply nms
    #         # to remove overlapped box.
    #         if num_class_with_bg == 1:
    #             top_scores = cls_preds.squeeze(-1)
    #             top_labels = torch.zeros(
    #                 cls_preds.shape[0],
    #                 device=cls_preds.device,
    #                 dtype=torch.long)

    #         else:
    #             top_labels = cls_labels.long()
    #             top_scores = cls_preds.squeeze(-1)

    #         if self.test_cfg['score_threshold'] > 0.0:
    #             thresh = torch.tensor(
    #                 [self.test_cfg['score_threshold']],
    #                 device=cls_preds.device).type_as(cls_preds)
    #             top_scores_keep = top_scores >= thresh
    #             top_scores = top_scores.masked_select(top_scores_keep)

    #         if top_scores.shape[0] != 0:
    #             if self.test_cfg['score_threshold'] > 0.0:
    #                 box_preds = box_preds[top_scores_keep]
    #                 top_labels = top_labels[top_scores_keep]

    #             boxes_for_nms = xywhr2xyxyr(img_metas[i]['box_type_3d'](
    #                 box_preds[:, :], self.bbox_coder.code_size).bev)
    #             # the nms in 3d detection just remove overlap boxes.

    #             selected = nms_bev(
    #                 boxes_for_nms,
    #                 top_scores,
    #                 thresh=self.test_cfg['nms_thr'],
    #                 pre_max_size=self.test_cfg['pre_max_size'],
    #                 post_max_size=self.test_cfg['post_max_size'])
    #         else:
    #             selected = []

    #         # if selected is not None:
    #         selected_boxes = box_preds[selected]
    #         selected_labels = top_labels[selected]
    #         selected_scores = top_scores[selected]

    #         # finally generate predictions.
    #         if selected_boxes.shape[0] != 0:
    #             box_preds = selected_boxes
    #             scores = selected_scores
    #             label_preds = selected_labels
    #             final_box_preds = box_preds
    #             final_scores = scores
    #             final_labels = label_preds
    #             if post_center_range is not None:
    #                 mask = (final_box_preds[:, :3] >=
    #                         post_center_range[:3]).all(1)
    #                 mask &= (final_box_preds[:, :3] <=
    #                          post_center_range[3:]).all(1)
    #                 predictions_dict = dict(
    #                     bboxes=final_box_preds[mask],
    #                     scores=final_scores[mask],
    #                     labels=final_labels[mask])
    #             else:
    #                 predictions_dict = dict(
    #                     bboxes=final_box_preds,
    #                     scores=final_scores,
    #                     labels=final_labels)
    #         else:
    #             dtype = batch_reg_preds[0].dtype
    #             device = batch_reg_preds[0].device
    #             predictions_dict = dict(
    #                 bboxes=torch.zeros([0, self.bbox_coder.code_size],
    #                                    dtype=dtype,
    #                                    device=device),
    #                 scores=torch.zeros([0], dtype=dtype, device=device),
    #                 labels=torch.zeros([0],
    #                                    dtype=top_labels.dtype,
    #                                    device=device))

    #         predictions_dicts.append(predictions_dict)
    #     return predictions_dicts
