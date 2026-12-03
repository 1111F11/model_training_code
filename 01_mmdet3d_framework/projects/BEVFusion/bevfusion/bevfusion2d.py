# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from mmengine.structures import InstanceData
from torch import Tensor
from torch.nn import functional as F

from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample
from mmdet3d.utils import OptConfigType, OptMultiConfig, OptSampleList
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
def to_numpy_float32(tensor):
    return tensor.detach().cpu().numpy().astype(np.float32) if tensor.requires_grad else tensor.cpu().numpy().astype(np.float32)

def dump(save_name, save_feature):
    np.save(save_name+'.npy', save_feature)
    save_feature.tofile(save_name+'.bin')

@MODELS.register_module()
class BevFusion2D(MVXTwoStageDetector):
    """Base class of Multi-modality VoxelNet.

    Args:
        pts_voxel_encoder (dict, optional): Point voxelization
            encoder layer. Defaults to None.
        pts_middle_encoder (dict, optional): Middle encoder layer
            of points cloud modality. Defaults to None.
        pts_fusion_layer (dict, optional): Fusion layer.
            Defaults to None.
        img_backbone (dict, optional): Backbone of extracting
            images feature. Defaults to None.
        pts_backbone (dict, optional): Backbone of extracting
            points features. Defaults to None.
        img_neck (dict, optional): Neck of extracting
            image features. Defaults to None.
        pts_neck (dict, optional): Neck of extracting
            points features. Defaults to None.
        pts_bbox_head (dict, optional): Bboxes head of
            point cloud modality. Defaults to None.
        img_roi_head (dict, optional): RoI head of image
            modality. Defaults to None.
        img_rpn_head (dict, optional): RPN head of image
            modality. Defaults to None.
        train_cfg (dict, optional): Train config of model.
            Defaults to None.
        test_cfg (dict, optional): Train config of model.
            Defaults to None.
        init_cfg (dict, optional): Initialize config of
            model. Defaults to None.
        data_preprocessor (dict or ConfigDict, optional): The pre-process
            config of :class:`Det3DDataPreprocessor`. Defaults to None.
    """

    def __init__(self,
                 pts_voxel_encoder: Optional[dict] = None,
                 pts_middle_encoder: Optional[dict] = None,
                 pts_fusion_layer: Optional[dict] = None,
                 img_backbone: Optional[dict] = None,
                 pts_backbone: Optional[dict] = None,
                 img_neck: Optional[dict] = None,
                 pts_neck: Optional[dict] = None,
                 pts_bbox_head: Optional[dict] = None,
                 img_roi_head: Optional[dict] = None,
                 img_rpn_head: Optional[dict] = None,
                 view_transform: Optional[dict] = None,
                 fusion_backbone: Optional[dict] = None,
                 fusion_layer: Optional[dict] = None,
                 seg_head: Optional[dict] = None,
                 train_cfg: Optional[dict] = None,
                 test_cfg: Optional[dict] = None,
                 init_cfg: OptMultiConfig = None,
                 data_preprocessor: Optional[dict] = None,
                 train_backbone: bool = True,
                 lidar_padding_size: int = -1,
                 **kwargs):

        super(BevFusion2D,
              self).__init__(pts_voxel_encoder, pts_middle_encoder,
                             pts_fusion_layer, img_backbone, pts_backbone,
                             img_neck, pts_neck, pts_bbox_head, img_roi_head,
                             img_rpn_head, train_cfg, test_cfg, init_cfg,
                             data_preprocessor, **kwargs)
        self.view_transform = MODELS.build(view_transform) if view_transform is not None else None
        self.fusion_backbone = MODELS.build(fusion_backbone) if fusion_backbone is not None else None
        self.fusion_layer = MODELS.build(fusion_layer) if fusion_layer is not None else None
        self.seg_head = MODELS.build(seg_head) if seg_head is not None else None
        self.train_backbone = train_backbone
        self.lidar_padding_size = lidar_padding_size
        if img_backbone is None:
            self.img_backbone = None

    def frozen_backbone(self):
        # set eval for locking up BN and drop-out
        # set requires_grad=False for no grad
        # lidar backbone
        self.pts_voxel_encoder.eval()
        self.pts_voxel_encoder.requires_grad_(requires_grad=False)

        self.pts_middle_encoder.eval()
        self.pts_middle_encoder.requires_grad_(requires_grad=False)

        self.pts_backbone.eval()
        self.pts_backbone.requires_grad_(requires_grad=False)

        # img backbone
        self.img_backbone.eval()
        self.img_backbone.requires_grad_(requires_grad=False)

        self.img_neck.eval()
        self.img_neck.requires_grad_(requires_grad=False)

        self.view_transform.eval()
        self.view_transform.requires_grad_(requires_grad=False)

        # fusion backbone
        self.fusion_layer.eval()
        self.fusion_layer.requires_grad_(requires_grad=False)

        self.fusion_backbone.eval()
        self.fusion_backbone.requires_grad_(requires_grad=False)

        self.pts_neck.eval()
        self.pts_neck.requires_grad_(requires_grad=False)

    def init_weights(self) -> None:
        if self.img_backbone is not None:
            self.img_backbone.init_weights()

    def extract_img_feat(
        self,
        x,
        points,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        img_metas,
    ) -> torch.Tensor:
        B, N, C, H, W = x.size()
        x = x.view(B * N, C, H, W).contiguous()
        # dump('work_dirs/test/duifen/image_input', to_numpy_float32(x))
        x = self.img_backbone(x)
        x = self.img_neck(x)

        if not isinstance(x, torch.Tensor):
            x = x[0]

        BN, C, H, W = x.size()
        x = x.view(B, int(BN / B), C, H, W)

        with torch.autocast(device_type='cuda', dtype=torch.float32):
            x = self.view_transform(
                x,
                points,
                lidar2image,
                camera_intrinsics,
                camera2lidar,
                img_aug_matrix,
                lidar_aug_matrix,
                img_metas,
            )
        return x

    def extract_pts_feat(
            self,
            voxel_dict: Dict[str, Tensor],
            points: Optional[List[Tensor]] = None,
            img_feats: Optional[Sequence[Tensor]] = None,
            batch_input_metas: Optional[List[dict]] = None
    ) -> Sequence[Tensor]:
        """Extract features of points.

        Args:
            voxel_dict(Dict[str, Tensor]): Dict of voxelization infos.
            points (List[tensor], optional):  Point cloud of multiple inputs.
            img_feats (list[Tensor], tuple[tensor], optional): Features from
                image backbone.
            batch_input_metas (list[dict], optional): The meta information
                of multiple samples. Defaults to True.

        Returns:
            Sequence[tensor]: points features of multiple inputs
            from backbone or neck.
        """
        # if not self.with_pts_bbox:
        #     return None
        voxel_features = self.pts_voxel_encoder(voxel_dict['voxels'],
                                                voxel_dict['num_points'],
                                                voxel_dict['coors'], img_feats,
                                                batch_input_metas)
        batch_size = voxel_dict['coors'][-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, voxel_dict['coors'],
                                    batch_size)
        x = self.pts_backbone(x)
        if self.fusion_backbone is not None:
            return x[2]
        return x

    def extract_feat(self, batch_inputs_dict: dict,
                     batch_input_metas: List[dict]) -> tuple:
        """Extract features from images and points.

        Args:
            batch_inputs_dict (dict): Dict of batch inputs. It
                contains

                - points (List[tensor]):  Point cloud of multiple inputs.
                - imgs (tensor): Image tensor with shape (B, C, H, W).
            batch_input_metas (list[dict]): Meta information of multiple inputs
                in a batch.

        Returns:
             tuple: Two elements in tuple arrange as
             image features and point cloud features.
        """
        features = []
        voxel_dict = batch_inputs_dict.get('voxels', None)
        imgs = batch_inputs_dict.get('imgs', None)
        points = batch_inputs_dict.get('points', None)
        # dump('work_dirs/test/duifen/lidar_input', to_numpy_float32(points[0]))
        if imgs is not None:
            imgs = imgs.contiguous()
            lidar2image, camera_intrinsics, camera2lidar = [], [], []
            img_aug_matrix, lidar_aug_matrix = [], []
            for i, meta in enumerate(batch_input_metas):
                lidar2image.append(meta['lidar2img'])
                camera_intrinsics.append(meta['cam2img'])
                camera2lidar.append(meta['cam2lidar'])
                img_aug_matrix.append(meta.get('img_aug_matrix', np.eye(4)))
                lidar_aug_matrix.append(
                    meta.get('lidar_aug_matrix', np.eye(4)))

            lidar2image = imgs.new_tensor(np.asarray(lidar2image))
            camera_intrinsics = imgs.new_tensor(np.array(camera_intrinsics))
            camera2lidar = imgs.new_tensor(np.asarray(camera2lidar))
            img_aug_matrix = imgs.new_tensor(np.asarray(img_aug_matrix))
            lidar_aug_matrix = imgs.new_tensor(np.asarray(lidar_aug_matrix))
            img_feature = self.extract_img_feat(imgs, deepcopy(points),
                                                lidar2image, camera_intrinsics,
                                                camera2lidar, img_aug_matrix,
                                                lidar_aug_matrix,
                                                batch_input_metas)
            features.append(img_feature)
        else:
            img_feature = None
        pts_feats = self.extract_pts_feat(
            voxel_dict,
            points=points,
            img_feats=img_feature,
            batch_input_metas=batch_input_metas)

        if self.lidar_padding_size > 0:
            pts_feats = F.pad(pts_feats, (self.lidar_padding_size, 0, 0, 0), 'constant', 0.0)

        # dump('work_dirs/test/duifen/lidar_output_dzf', to_numpy_float32(pts_feats))
        features.append(pts_feats)
        return features

    def loss(self, batch_inputs_dict: Dict[List, torch.Tensor],
             batch_data_samples: List[Det3DDataSample],
             **kwargs) -> List[Det3DDataSample]:
        """
        Args:
            batch_inputs_dict (dict): The model input dict which include
                'points' and `imgs` keys.

                - points (list[torch.Tensor]): Point cloud of each sample.
                - imgs (torch.Tensor): Tensor of batch images, has shape
                  (B, C, H ,W)
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`, .

        Returns:
            dict[str, Tensor]: A dictionary of loss components.

        """
        if self.train_backbone == False:
            # frozen backbone if train_backbone is False
            self.frozen_backbone()

        batch_input_metas = [item.metainfo for item in batch_data_samples]
        features = self.extract_feat(batch_inputs_dict,
                                                 batch_input_metas)
        if self.fusion_layer is not None:
            pts_feats = self.fusion_layer(features)
        else:
            assert len(features) == 1, features
            pts_feats = features[0]

        if self.fusion_backbone is not None:
            pts_feats = self.fusion_backbone(pts_feats)

        if self.with_pts_neck:
            pts_feats = self.pts_neck(pts_feats)

        # dump('work_dirs/test/duifen/fusion_output.bin', to_numpy_float32(pts_feats[0]))  
        losses = dict()
        if hasattr(self, 'pts_bbox_head') and self.pts_bbox_head is not None:
            losses_pts = self.pts_bbox_head.loss(pts_feats, batch_data_samples, **kwargs)
            losses.update(losses_pts)

        if hasattr(self, 'seg_head') and self.seg_head is not None:
            seg_loss = self.seg_head.loss(pts_feats, batch_data_samples)
            losses.update(seg_loss)

        return losses

    def predict(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
                batch_data_samples: List[Det3DDataSample],
                **kwargs) -> List[Det3DDataSample]:
        """Forward of testing.

        Args:
            batch_inputs_dict (dict): The model input dict which include
                'points' keys.

                - points (list[torch.Tensor]): Point cloud of each sample.
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`.

        Returns:
            list[:obj:`Det3DDataSample`]: Detection results of the
            input sample. Each Det3DDataSample usually contain
            'pred_instances_3d'. And the ``pred_instances_3d`` usually
            contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
                (num_instances, )
            - labels_3d (Tensor): Labels of bboxes, has a shape
                (num_instances, ).
            - bbox_3d (:obj:`BaseInstance3DBoxes`): Prediction of bboxes,
                contains a tensor with shape (num_instances, 7).
        """
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        features = self.extract_feat(batch_inputs_dict,
                                                 batch_input_metas)

        if self.fusion_layer is not None:
            pts_feats = self.fusion_layer(features)
        else:
            assert len(features) == 1, features
            pts_feats = features[0]

        if self.fusion_backbone is not None:
            pts_feats = self.fusion_backbone(pts_feats)
    
        if self.with_pts_neck:
            pts_feats = self.pts_neck(pts_feats)
        
        # 3d障碍物
        if pts_feats and self.with_pts_bbox:
            results_list_3d = self.pts_bbox_head.predict(
                pts_feats, batch_data_samples, **kwargs)
            for i, data_sample in enumerate(batch_data_samples):
                data_sample.pred_instances_3d = results_list_3d[i]
        else:
            for i, data_sample in enumerate(batch_data_samples):
                data_sample.pred_instances_3d = InstanceData()

        # 分割结果
        if self.seg_head is not None:
            seg_output = self.seg_head.predict(
                pts_feats, batch_data_samples, **kwargs)
            for i, data_sample in enumerate(batch_data_samples):
                data_sample.pred_occ = seg_output[i]

        return batch_data_samples