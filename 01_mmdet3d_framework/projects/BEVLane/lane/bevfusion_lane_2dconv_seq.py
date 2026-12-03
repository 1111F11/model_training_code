from collections import OrderedDict
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from mmengine.utils import is_list_of
from torch import Tensor
from torch.nn import functional as F

from mmdet3d.models import Base3DDetector
from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample
from mmdet3d.utils import OptConfigType, OptMultiConfig, OptSampleList
from projects.BEVFusion.bevfusion.ops import Voxelization
from mmdet3d.structures.det3d_data_sample import (ForwardResults,
                                                  OptSampleList, SampleList)
from mmdet3d.utils.typing_utils import (OptConfigType, OptInstanceList,
                                        OptMultiConfig)
from mmengine.structures import InstanceData
from mmseg.structures import SegDataSample
from projects.BEVLane.lane.bevfusion_lane_2dconv import BEVFusionLane2DConv

@MODELS.register_module()
class BEVFusionLane2DConvSeq(BEVFusionLane2DConv):

    def __init__(
        self,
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
        lane_head: Optional[dict] = None,
        train_cfg: Optional[dict] = None,
        test_cfg: Optional[dict] = None,
        init_cfg: OptMultiConfig = None,
        data_preprocessor: Optional[dict] = None,
        train_backbone: bool = True,
        train_bbox_head: bool = True,
        train_lane_head: bool = True,
        train_seg_head: bool = True,
        lidar_padding_size: int = -1,
        with_depth=False,
        temp_backbone=None,
        bev_h=64,
        bev_w=180,
        **kwargs,
    ) -> None:
        
        super().__init__(pts_voxel_encoder, pts_middle_encoder,
                             pts_fusion_layer, img_backbone, pts_backbone,
                             img_neck, pts_neck, pts_bbox_head, img_roi_head,
                             img_rpn_head, view_transform,fusion_backbone, fusion_layer,
                             seg_head, lane_head, train_cfg,test_cfg, init_cfg, data_preprocessor, train_backbone, 
                             train_bbox_head, train_lane_head, train_seg_head, lidar_padding_size, with_depth, **kwargs)
    
        self.temp_backbone = MODELS.build(temp_backbone) if temp_backbone is not None else None
        self.grid = self.init_grid(bev_h, bev_w)

    def loss_org(self, batch_inputs_dict: Dict[List, torch.Tensor],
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
        self.frozen()
        n_sequence = batch_inputs_dict['imgs'].shape[0] # (T,B,N,C,H,W)
        bev_feat_queue = []
        ego2global = []
        batch_input_metas_seq = [item.metainfo for item in batch_data_samples]
        for i in range(n_sequence):
            batch_input_metas = []
            ego2global_batch = []
            for input_metas in batch_input_metas_seq:
                metas = {
                    'cam2img':input_metas['cam2img'][i],
                    'cam2lidar':input_metas['cam2lidar'][i],
                    'lidar2cam':input_metas['lidar2cam'][i],
                    'lidar2img':input_metas['lidar2img'][i],
                    'img_aug_matrix':input_metas['img_aug_matrix'][i],
                }
                batch_input_metas.append(metas)
                ego2global_batch.append(torch.tensor(input_metas['ego2global'][i], device=batch_inputs_dict['imgs'].device))
            ego2global.append(torch.stack(ego2global_batch, dim=0))
            voxel_dict = batch_inputs_dict.get('voxels', None)[i]
            imgs = batch_inputs_dict.get('imgs', None)[i]
            points = batch_inputs_dict.get('points', None)[i]
            features = self.extract_feat(imgs, voxel_dict, points, batch_input_metas)
            if self.fusion_layer is not None:
                pts_feats = self.fusion_layer(features)
            else:
                assert len(features) == 1, features
                pts_feats = features[0]

            if self.fusion_backbone is not None:
                pts_feats = self.fusion_backbone(pts_feats)
        
            if self.with_pts_neck:
                pts_feats = self.pts_neck(pts_feats)
            bev_feat_queue.append(pts_feats[0]) # add cur frame
        
        # fusion queue bev feat
        pts_feats = self.fusion_seq_feat(bev_feat_queue, ego2global)
        losses = dict()

        if self.with_pts_bbox:
            losses_pts = self.pts_bbox_head.loss(pts_feats, batch_data_samples,
                                                **kwargs)
            losses.update(losses_pts)
        
        if self.with_lane_head:
            lane_loss = self.lane_head.loss(pts_feats, batch_data_samples)
            losses.update(lane_loss)
            
        
        if self.with_seg_head:
            seg_loss = self.seg_head.loss(pts_feats, batch_data_samples)
            losses.update(seg_loss)

        if self.with_depth: 
            depth_loss = self.get_depth_loss(batch_data_samples)
            losses.update(depth_loss)

        return losses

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
        self.frozen()
        n_sequence = batch_inputs_dict['imgs'].shape[0] # (T,B,N,C,H,W)
        bev_feat_queue = []
        ego2global = []
        batch_input_metas_seq = [item.metainfo for item in batch_data_samples]
        for i in range(n_sequence):
            batch_input_metas = []
            ego2global_batch = []
            for input_metas in batch_input_metas_seq:
                metas = {
                    'cam2img':input_metas['cam2img'][i],
                    'cam2lidar':input_metas['cam2lidar'][i],
                    'lidar2cam':input_metas['lidar2cam'][i],
                    'lidar2img':input_metas['lidar2img'][i],
                    'img_aug_matrix':input_metas['img_aug_matrix'][i],
                }
                batch_input_metas.append(metas)
                ego2global_batch.append(torch.tensor(input_metas['ego2global'][i], device=batch_inputs_dict['imgs'].device))
            ego2global.append(torch.stack(ego2global_batch, dim=0))
            voxel_dict = batch_inputs_dict.get('voxels', None)[i]
            imgs = batch_inputs_dict.get('imgs', None)[i]
            points = batch_inputs_dict.get('points', None)[i]
            features = self.extract_feat(imgs, voxel_dict, points, batch_input_metas)
            if self.fusion_layer is not None:
                pts_feats = self.fusion_layer(features)
            else:
                assert len(features) == 1, features
                pts_feats = features[0]

            if self.fusion_backbone is not None:
                pts_feats = self.fusion_backbone(pts_feats)
        
            if self.with_pts_neck:
                pts_feats = self.pts_neck(pts_feats)
            bev_feat_queue.append(pts_feats[0]) # add cur frame
        
        # fusion queue bev feat
        pts_feats = self.fusion_seq_feat(bev_feat_queue, ego2global)
        losses = dict()

        if self.with_pts_bbox:
            losses_pts = self.pts_bbox_head.loss(pts_feats, batch_data_samples,
                                                **kwargs)
            losses.update(losses_pts)
        
        if self.with_lane_head:
            lane_loss = self.lane_head.loss(pts_feats, batch_data_samples)
            losses.update(lane_loss)
            
        
        if self.with_seg_head:
            seg_loss = self.seg_head.loss(pts_feats, batch_data_samples)
            losses.update(seg_loss)

        if self.with_depth: 
            depth_loss = self.get_depth_loss(batch_data_samples)
            losses.update(depth_loss)

        return losses

    def extract_feat(self, imgs, voxel_dict, points,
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
            self.lidar_padding_size = (img_feature.shape[-1] - pts_feats.shape[-1])
            pts_feats = F.pad(pts_feats, (self.lidar_padding_size, 0, 0, 0), 'constant', 0.0)

        features.append(pts_feats)
        return features

    def fusion_seq_feat(self, feat_queue, ego2globals):
        # test
        cur2prev_list = []
        b = ego2globals[0].shape[0]
        for i in range(len(ego2globals)-1):
            # global2prev = feat_queue[-1].new_zeros(b,3,4)
            # global2prev[:,:3,:3] = torch.inverse(ego2globals[i][:,:3,:3])
            # global2prev[:,:3,3] = -global2prev[:,:3,:3].matmul(ego2globals[i][:,:3,3].unsqueeze(2)).squeeze(2)
            global2prev = torch.linalg.inv(ego2globals[i])

            cur2prev = global2prev.matmul(ego2globals[0])
            cur2prev_list.append(cur2prev)

        align_bev_feat_list = []
        for prev_feat, cur2prev in zip(feat_queue[:-1], cur2prev_list):
            prev_grid = self.get_prev_grid(cur2prev)
            align_bev_feat_list.append(self.align_bev_feat(prev_feat, prev_grid))

        align_bev_feat_list.append(feat_queue[-1])
        feat_bev_seq = torch.cat(align_bev_feat_list, dim=1)

        # down dimension
        feat_bev = self.temp_backbone(feat_bev_seq)
        return feat_bev

    def init_grid(self, h, w):
        grid_y, grid_x = torch.meshgrid(torch.arange(0, h), torch.arange(0, w))
        grid = torch.stack((grid_x, grid_y), 2) # (h, w, 2)
        grid.requires_grad = False
        return grid

    def get_prev_grid(self, transform_matrix):
        '''
        Args:
            transform_matrix (B,3,4):
        Return:
            shift feature , (H,W)
        '''
        h, w = self.grid.shape[:2]
        points = self.grid.reshape(-1,2).to(transform_matrix.device)
        points = torch.cat((points, points.new_ones(points.shape[0],1, dtype=torch.float)),1)
        points = transform_matrix[:,:3,:3].matmul(points.T)
        points += transform_matrix[:,:3,3].reshape(-1,3,1)
        points = points.reshape(-1,3,h,w).permute((0,2,3,1))[...,:2]
        return points

    def align_bev_feat(self, bev_feat, grid):
        output = F.grid_sample(bev_feat,grid,align_corners=True)
        return output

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
        n_sequence = batch_inputs_dict['imgs'].shape[0] # (T,B,N,C,H,W)
        bev_feat_queue = []
        ego2global = []
        batch_input_metas_seq = [item.metainfo for item in batch_data_samples]
        for i in range(n_sequence):
            batch_input_metas = []
            ego2global_batch = []
            for input_metas in batch_input_metas_seq:
                metas = {
                    'cam2img':input_metas['cam2img'][i],
                    'cam2lidar':input_metas['cam2lidar'][i],
                    'lidar2cam':input_metas['lidar2cam'][i],
                    'lidar2img':input_metas['lidar2img'][i],
                    'img_aug_matrix':input_metas['img_aug_matrix'][i],
                }
                batch_input_metas.append(metas)
                ego2global_batch.append(torch.tensor(input_metas['ego2global'][i], device=batch_inputs_dict['imgs'].device))
            ego2global.append(torch.stack(ego2global_batch, dim=0))
            voxel_dict = batch_inputs_dict.get('voxels', None)[i]
            imgs = batch_inputs_dict.get('imgs', None)[i]
            points = batch_inputs_dict.get('points', None)[i]
            features_0 = self.extract_feat(imgs, voxel_dict, points, batch_input_metas)
            if self.fusion_layer is not None:
                pts_feats_fusion = self.fusion_layer(features_0)
            else:
                assert len(features_0) == 1, features_0
                pts_feats_fusion = features_0[0]

            if self.fusion_backbone is not None:
                pts_feats_backbone = self.fusion_backbone(pts_feats_fusion)
        
            if self.with_pts_neck:
                pts_feats_neck = self.pts_neck(pts_feats_backbone)
            bev_feat_queue.append(pts_feats_neck[0]) # add cur frame
        
        # fusion queue bev feat
        pts_feats = self.fusion_seq_feat(bev_feat_queue, ego2global)
        
        if pts_feats and self.with_pts_bbox:
            results_list_3d = self.pts_bbox_head.predict(
                pts_feats, batch_data_samples, **kwargs)
            results_list_2d = None

            res = self.add_pred_to_datasample(batch_data_samples,
                                                 results_list_3d,
                                                 results_list_2d)
        else:
            res = batch_data_samples
            
        if self.with_lane_head:
            outputs_lane = self.lane_head.predict(pts_feats, batch_input_metas)
            res = self.add_pred_to_datasample_lane(res, outputs_lane)
        
        if self.with_seg_head:
            outputs_seg = self.seg_head.predict(pts_feats, batch_input_metas)
            res = self.add_pred_to_datasample_seg(res, outputs_seg)
        

        return res


