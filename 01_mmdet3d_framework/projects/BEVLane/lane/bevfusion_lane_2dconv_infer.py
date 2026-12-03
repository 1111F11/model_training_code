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
from projects.BEVFusion.bevfusion.bevfusion2d import BevFusion2D
@MODELS.register_module()
class BEVFusionLane2DConvInfer(BevFusion2D):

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
        **kwargs,
    ) -> None:
        super().__init__(pts_voxel_encoder, pts_middle_encoder,
                             pts_fusion_layer, img_backbone, pts_backbone,
                             img_neck, pts_neck, pts_bbox_head, img_roi_head,
                             img_rpn_head, view_transform,fusion_backbone, fusion_layer,
                             seg_head, train_cfg,test_cfg, init_cfg, data_preprocessor, train_backbone, lidar_padding_size, **kwargs)

        self.lane_head = MODELS.build(lane_head) if lane_head is not None else None
        self.init_weights()
        self.train_bbox_head = train_bbox_head
        self.train_lane_head = train_lane_head
        self.train_seg_head = train_seg_head
        self.with_depth = with_depth

    def frozen(self):
        if not self.train_backbone:
            super().frozen_backbone()
        if not self.train_bbox_head and self.pts_bbox_head is not None:
            self.pts_bbox_head.eval()
            self.pts_bbox_head.requires_grad_(requires_grad=False)
        if not self.train_lane_head and self.lane_head is not None:
            self.lane_head.eval()
            self.lane_head.requires_grad_(requires_grad=False)
        if not self.train_seg_head  and self.seg_head is not None:
            self.seg_head.eval()
            self.seg_head.requires_grad_(requires_grad=False)

    def parse_losses(
        self, losses: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Parses the raw outputs (losses) of the network.

        Args:
            losses (dict): Raw output of the network, which usually contain
                losses and other necessary information.

        Returns:
            tuple[Tensor, dict]: There are two elements. The first is the
            loss tensor passed to optim_wrapper which may be a weighted sum
            of all losses, and the second is log_vars which will be sent to
            the logger.
        """
        log_vars = []
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars.append([loss_name, loss_value.mean()])
            elif is_list_of(loss_value, torch.Tensor):
                log_vars.append(
                    [loss_name,
                     sum(_loss.mean() for _loss in loss_value)])
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')

        loss = sum(value for key, value in log_vars if 'loss' in key)
        log_vars.insert(0, ['loss', loss])
        log_vars = OrderedDict(log_vars)  # type: ignore

        for loss_name, loss_value in log_vars.items():
            # reduce loss when distributed training
            if dist.is_available() and dist.is_initialized():
                loss_value = loss_value.data.clone()
                dist.all_reduce(loss_value.div_(dist.get_world_size()))
            log_vars[loss_name] = loss_value.item()

        return loss, log_vars  # type: ignore

    def init_weights(self) -> None:
        if self.img_backbone is not None:
            self.img_backbone.init_weights()
        if self.img_neck is not None:
            self.img_neck.init_weights()
        if self.with_pts_bbox:
            self.pts_bbox_head.init_weights()
        if self.with_lane_head:
            self.lane_head.init_weights()
    

    @property
    def with_bbox_head(self):
        """bool: Whether the detector has a box head."""
        return hasattr(self, 'pts_bbox_head') and self.pts_bbox_head is not None

    @property
    def with_seg_head(self):
        """bool: Whether the detector has a segmentation head.
        """
        return hasattr(self, 'seg_head') and self.seg_head is not None
    @property
    def with_lane_head(self):
        """bool: Whether the detector has a box head."""
        return hasattr(self, 'lane_head') and self.lane_head is not None
    
    def get_depth_loss(self, batch_data_samples):
        gt_depth = torch.cat([data.gt_depth.depth for data in batch_data_samples], dim=0) #(B,N,H,W)
        pred_depth = self.view_transform.get_pred_depth()
        loss = self.view_transform.get_depth_loss(gt_depth, pred_depth)
        return loss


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
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        features = self.extract_feat(batch_inputs_dict, batch_input_metas)
        if self.fusion_layer is not None:
            pts_feats = self.fusion_layer(features)
        else:
            assert len(features) == 1, features
            pts_feats = features[0]

        if self.fusion_backbone is not None:
            pts_feats = self.fusion_backbone(pts_feats)
    
        if self.with_pts_neck:
            pts_feats = self.pts_neck(pts_feats)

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

    def check_batch_sample(self, batch_data_sample, check_type='lane'):
        flag = False
        if check_type == 'lane':
            for data_sample in batch_data_sample:
                if len(data_sample.gt_instances_lane) != 0:
                    flag = True
                    return flag
        if check_type == 'obj':
            for data_sample in batch_data_sample:
                if len(data_sample.gt_instances_3d) != 0:
                    flag = True
                    return flag
        if check_type == 'seg':
            for data_sample in batch_data_sample:
                if len(data_sample.gt_pts_seg) != 0:
                    flag = True
                    return flag
        return flag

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
        #--------------------------------------------------- debug --------------------------------------------
        pred_depth = self.view_transform.get_pred_depth()
        import numpy as np
        import mmengine
        exp= 'lidar_centerhead_lanehead_release_v7_1222_depth'
        imglist_filename = batch_data_samples[0].img_path
        namelist = str(imglist_filename[0]).split('/',3)[-1].rsplit('/',1)[0]
        file_name = namelist.replace('/', '-')
        visual_dir = f'data/multimodal_data/pkl/pkl_test/pkl_obj/eval/{exp}/depth'
        mmengine.mkdir_or_exist(visual_dir)
        np.save(f'{visual_dir}/{file_name}.npy', pred_depth.cpu().detach().numpy())

        visual_dir = f'data/multimodal_data/pkl/pkl_test/pkl_obj/eval/{exp}/cam_bev'
        mmengine.mkdir_or_exist(visual_dir)
        np.save(f'{visual_dir}/{file_name}.npy', features[0].cpu().detach().numpy())

        visual_dir = f'data/multimodal_data/pkl/pkl_test/pkl_obj/eval/{exp}/lidar_bev'
        mmengine.mkdir_or_exist(visual_dir)
        np.save(f'{visual_dir}/{file_name}.npy', features[1].cpu().detach().numpy())

        #--------------------------------------------------- debug --------------------------------------------
        if self.fusion_layer is not None:
            pts_feats = self.fusion_layer(features)
        else:
            assert len(features) == 1, features
            pts_feats = features[0]

        #--------------------------------------------------- debug --------------------------------------------
        
        visual_dir = f'data/multimodal_data/pkl/pkl_test/pkl_obj/eval/{exp}/pts_feats_fusion'
        mmengine.mkdir_or_exist(visual_dir)
        np.save(f'{visual_dir}/{file_name}.npy', pts_feats.cpu().detach().numpy())

        if self.fusion_backbone is not None:
            pts_feats = self.fusion_backbone(pts_feats)

        visual_dir = f'data/multimodal_data/pkl/pkl_test/pkl_obj/eval/{exp}/pts_feats_backbone'
        mmengine.mkdir_or_exist(visual_dir)
        np.save(f'{visual_dir}/{file_name}.npy', pts_feats[0].cpu().detach().numpy())

        if self.with_pts_neck:
            pts_feats = self.pts_neck(pts_feats)

        visual_dir = f'data/multimodal_data/pkl/pkl_test/pkl_obj/eval/{exp}/pts_feats_neck'
        mmengine.mkdir_or_exist(visual_dir)
        np.save(f'{visual_dir}/{file_name}.npy', pts_feats[0].cpu().detach().numpy())
        #--------------------------------------------------- debug --------------------------------------------
        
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

    def add_pred_to_datasample_lane(self, data_samples: SampleList,
                                    data_instances_3d: OptInstanceList = None) -> SampleList:
                                
        for i, data_sample in enumerate(data_samples):
            if isinstance(data_instances_3d, dict):
                if 'line' in data_instances_3d:
                    data_sample.pred_instances_lane = data_instances_3d['line'][i]
                data_sample.pred_instances_lane_polygon = data_instances_3d['polygon'][i]
                if 'point' in data_instances_3d:
                    data_sample.pred_instances_lane_splitpoint = data_instances_3d['point'][i]
                if 'edge' in data_instances_3d:
                    data_sample.pred_instances_lane_roadedge = data_instances_3d['edge'][i]
            elif isinstance(data_instances_3d, list):
                data_sample.pred_instances_lane = data_instances_3d[i]
        return data_samples

    def add_pred_to_datasample_seg(self, data_samples: SampleList,
                                    data_instances_3d: OptInstanceList = None) -> SampleList:
        for i, data_sample in enumerate(data_samples):
            data_sample.pred_instances_seg = data_instances_3d[i]
        return data_samples