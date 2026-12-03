import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.dense_heads import DETRHead
from mmcv.cnn import Conv2d, Linear
from mmdet.models.layers.transformer import inverse_sigmoid
from mmdet.models.utils import multi_apply
from mmdet.utils import reduce_mean
from mmengine.model.weight_init import bias_init_with_prob
from mmdet3d.registry import MODELS, TASK_UTILS

from mmdet.models.dense_heads.anchor_free_head import AnchorFreeHead
from projects.BEVLane.lane.other_utils.normalize import normalize_2d_bbox, normalize_2d_pts, denormalize_2d_bbox, denormalize_2d_pts
from typing import List, Tuple
from mmengine.structures import InstanceData, PixelData
from mmdet.models.task_modules import (AssignResult, PseudoSampler,
                                       build_assigner, build_bbox_coder,
                                       build_sampler)
from mmcv.cnn import ConvModule, build_conv_layer
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh
from torchvision.models.resnet import resnet18
from torch import Tensor
from .bevencoder_upsample import BevEncodeUpsample
from mmseg.utils import ConfigType, SampleList
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.utils import SampleList, add_prefix
import torch.nn.functional as F
from mmseg.models.losses import accuracy
from mmseg.models.utils import resize
from mmseg.structures import SegDataSample
from ..maptr.bevfeature_slice import BevFeatureSlicer
from ..maptr.bevfeature_crop import BevFeatureCrop
def onehot_encoding(logits, dim=0):
    max_idx = torch.argmax(logits, dim, keepdim=True)
    one_hot = logits.new_full(logits.shape, 0)
    one_hot.scatter_(dim, max_idx, 1)
    return one_hot

@MODELS.register_module()
class HDMapNetHeadV2(BaseDecodeHead):
    """Dual Attention Network for Scene Segmentation.

    This head is the implementation of `DANet
    <https://arxiv.org/abs/1809.02983>`_.

    Args:
        pam_channels (int): The channels of Position Attention Module(PAM).
    """

    def __init__(self, 
                 use_lidar=True,
                 hidden_channel=128,
                 bias=True,
                 out_channels=128,
                 out_channels_shape=128,
                 out_channels_split=128,
                 embedded_dim=16,
                 direction_dim=36,
                 segmap_size=(200,200),
                 bev_w=200,bev_h=200,
                 crop_feat=True,
                 grid_conf=None,
                 senmantic_conf=None,
                 pc_use_2d=True,
                 upsample_scale=8,
                 **kwargs):
        super().__init__(**kwargs)
        self.losses_decode_dict=dict()
        for arg_loss, loss in zip(kwargs['loss_decode'], self.loss_decode):
            self.losses_decode_dict[arg_loss['loss_name']] = loss
        
        # a shared convolution
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.out_channels = out_channels
        self.out_channels_shape = out_channels_shape
        self.out_channels_split = out_channels_split
        self.embedded_dim = embedded_dim
        self.direction_dim = direction_dim
        self.segmap_size = segmap_size
        self.shared_conv = build_conv_layer(
            dict(type='Conv2d'),
            kwargs['in_channels'],
            hidden_channel,
            kernel_size=3,
            padding=1,
            bias=bias,
        )
        self.bevencode = BevEncodeUpsample(inC=hidden_channel, 
                                    outC=self.out_channels+1,
                                    outC_shape=self.out_channels_shape+1,
                                    outC_split=self.out_channels_split+1,
                                    instance_seg=True,
                                    embedded_dim=embedded_dim, 
                                    direction_pred=False, 
                                    direction_dim=direction_dim+1,
                                    upsample_scale=upsample_scale)
        self.index = 0
        self.pc_use_2d = pc_use_2d
        if crop_feat:
            self.senmantic_feat_slicer = BevFeatureCrop(grid_conf, senmantic_conf)
        else:
            self.senmantic_feat_slicer = BevFeatureSlicer(grid_conf, senmantic_conf)
        self.upsample_scale = upsample_scale

    def forward(self, feats, metas):
        """Forward pass.

        Args:
            feats (list[torch.Tensor]): Multi-level features, e.g.,
                features produced by FPN.
        Returns:
            tuple(list[dict]): Output results. first index by level, second
            index by layer
        """
        if isinstance(feats, torch.Tensor):
            feats = [feats]
        res = multi_apply(self.forward_single, feats, [metas])
        assert len(res) == 1, 'only support one level features.'
        return res
    
    def forward_single(self, inputs, metas):
        """Forward function.""" #[(bs,512,h,w)]
        #################################
        # crop bev_size to generate map
        #################################
        bev_embed = inputs
        bev_embed_whole = bev_embed ##(256, 64,180)
        if self.pc_use_2d:
            bev_embed_whole = bev_embed_whole.permute(0,1,3,2)
        bev_embed = self.senmantic_feat_slicer(bev_embed_whole) # ->>
        
        # upsample
        # b,c,h,w = bev_embed.shape
        # upsample_size = (self.bev_h*self.upsample_scale[0], self.bev_w*self.upsample_scale[1])
        # bev_embed = self.resize_inputs(bev_embed, upsample_size)

        bev_shape = bev_embed.shape[-2:]
        # bev_shape = inputs[0].shape[-2:]
        resize_input = self.resize_inputs(bev_embed, self.segmap_size) #(10,128,80,24)
        x = self.shared_conv(resize_input)#(10,128,80,24)
        # from tools.visual.feature_visualization import draw_feature_map
        # draw_feature_map(x, save_dir='visual/map_feat', i=self.index)
        
        semantic, semantic_shape, semantic_split, x_embedded = self.bevencode(x)
        # from tools.visual.feature_visualization import draw_feature_map
        # draw_feature_map(x, save_dir='visual/map_feat_after', i=self.index)
        # self.index += 1
        # x = self.resize_inputs(x, bev_shape)
        # x_embedded = self.resize_inputs(x_embedded, bev_shape)
        # x_direction = self.resize_inputs(x_direction, bev_shape)
        outs = {
            'segmentation': semantic,
            'segmentation_shape': semantic_shape,
            'segmentation_split': semantic_split,
            'segmentation_embedded': x_embedded,
            # 'segmentation_direction': x_direction
        }
        return [outs]

    def loss(self, inputs: Tuple[Tensor], batch_data_samples: SampleList,
             train_cfg: ConfigType) -> dict:
        """Forward function for training.

        Args:
            inputs (Tuple[Tensor]): List of multi-level img features.
            batch_data_samples (list[:obj:`SegDataSample`]): The seg
                data samples. It usually includes information such
                as `img_metas` or `gt_semantic_seg`.
            train_cfg (dict): The training config.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        seg_logits = self.forward(inputs, batch_data_samples)
        losses = self.loss_by_feat(seg_logits, batch_data_samples)
        return losses
    
    def resize_inputs(self, input, resize_shape):
        resize_input = F.interpolate(input, size=resize_shape, mode='bilinear', align_corners=True)
        return resize_input
    
    def predict(self, inputs, batch_img_metas: List[dict],
                **kwargs) -> List[Tensor]:
        """Forward function for testing, only ``pam_cam`` is used."""
        preds_dicts = self.forward(inputs, batch_img_metas)
        return self.predict_by_feat(preds_dicts, batch_img_metas, **kwargs)

    def predict_by_feat(self, preds_dicts: List[dict],
                        batch_img_metas: List[dict]) -> Tensor:
        """Transform a batch of output seg_logits to the input shape.

        Args:
            seg_logits (Tensor): The output from decode head forward function.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.

        Returns:
            Tensor: Outputs segmentation logits map.
        """
        seg_logits = preds_dicts[0][0]
        semantics = seg_logits['segmentation']
        semantics_shape = seg_logits['segmentation_shape']
        semantics_split = seg_logits['segmentation_split']
        embeddings = seg_logits['segmentation_embedded']
        # directions = seg_logits['segmentation_direction']
        
        num_samples = semantics.shape[0]
        rets = []
        for i in range(num_samples):
            semantic = semantics[i]
            semantic_shape = semantics_shape[i]
            semantic_split = semantics_split[i]
            segmask = self.post_process(semantic)
            segmask_shape = self.post_process(semantic_shape)
            segmask_split = self.post_process(semantic_split)
            pred_seg = SegDataSample(
                pred_semantic_seg=PixelData(data=segmask),
                pred_semantic_shape_seg=PixelData(data=segmask_shape),
                pred_semantic_split_seg=PixelData(data=segmask_split))
                # pred_direction_seg=PixelData(data=direction))
            # pred_embedding_seg = SegDataSample(pred_embedding_seg=PixelData(data=embedding))
            # pred_direction_seg = SegDataSample(pred_direction_seg=PixelData(data=direction))

            rets.append(pred_seg)
        return rets

    def post_process(self, semantic):
        semantic = torch.sigmoid(semantic)
        mask = semantic > 0.4
        return mask

    def post_process2(self, semantic):
        semantic = semantic.softmax(0)
        mask = onehot_encoding(semantic).bool()
        return mask 
            
    def _stack_batch_gt(self, batch_data_samples: SampleList, device='gpu') -> Tensor:
        gt_semantic_segs = [
            data_sample.gt_sem_seg.data.to(device) for data_sample in batch_data_samples
        ]
        return torch.stack(gt_semantic_segs, dim=0)

    def _stack_batch_gt(self, batch_data_samples: SampleList, seg_logits) -> Tensor:
        # gt_semantic_segs = []
        # for i, data_sample in enumerate(batch_data_samples):
        #     if len(batch_data_samples[0].gt_sem_seg.data) == 0:
        #         data_sample.gt_sem_seg = torch.zeros_like(seg_logits[i]).to(device)
        device = seg_logits.device
        gt_semantic_segs = [
            data_sample.gt_sem_seg.data.to(device) for data_sample in batch_data_samples
        ]
        return torch.stack(gt_semantic_segs, dim=0)
    
    def loss_by_feat_one(self, seg_logits: Tensor,
                     batch_data_samples: SampleList,
                     loss_name='seg') -> dict:
        """Compute segmentation loss.

        Args:
            seg_logits (Tensor): The output from decode head forward function.
            batch_data_samples (List[:obj:`SegDataSample`]): The seg
                data samples. It usually includes information such
                as `metainfo` and `gt_sem_seg`.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """

        seg_label = self._stack_batch_gt(batch_data_samples, seg_logits)
        loss = dict()
        # seg_logits = resize(
        #     input=seg_logits,
        #     size=seg_label.shape[2:],
        #     mode='bilinear',
        #     align_corners=self.align_corners)
        if self.sampler is not None:
            seg_weight = self.sampler.sample(seg_logits, seg_label)
        else:
            seg_weight = None
        seg_label = seg_label.squeeze(1)

        loss_decode = self.losses_decode_dict[loss_name]
        assert loss_decode.loss_name == loss_name
        loss[loss_decode.loss_name] = loss_decode(
            seg_logits,
            seg_label,
            weight=seg_weight,
            ignore_index=self.ignore_index)
        return loss, seg_label
    

    def loss_by_feat(self, preds_dicts: List[dict],
                     batch_data_samples: SampleList, **kwargs) -> dict:
        """Compute ``pam_cam``, ``pam``, ``cam`` loss."""
        # semantic, embedding, direction = seg_logit[0]
        seg_logits = preds_dicts[0][0]
        semantic = seg_logits['segmentation']
        semantic_shape = seg_logits['segmentation_shape']
        semantic_split = seg_logits['segmentation_split']
        embedding = seg_logits['segmentation_embedded']
        # direction = seg_logits['segmentation_direction']
        gt_semantic_seg_list = []
        gt_embedding_seg_list = []
        gt_instance_seg_list = []
        gt_direction_seg_list = []
        gt_semantic_seg_shape_list = []
        gt_semantic_seg_split_list = []
        for data_sample in batch_data_samples:
            gt_semantic_seg_list.append(data_sample.gt_semantic_seg)
            gt_embedding_seg_list.append(data_sample.gt_instance_seg)
            gt_semantic_seg_shape_list.append(data_sample.gt_semantic_seg_shape)
            gt_semantic_seg_split_list.append(data_sample.gt_semantic_seg_split)
        loss = dict()
        loss.update(self.loss_by_feat_one(semantic, gt_semantic_seg_list, 'loss_semantic')[0])
        loss.update(self.loss_by_feat_one(semantic_shape, gt_semantic_seg_shape_list, 'loss_semantic_shape')[0])
        loss.update(self.loss_by_feat_one(semantic_split, gt_semantic_seg_split_list, 'loss_semantic_split')[0])
        loss.update(self.loss_by_feat_one(embedding, gt_embedding_seg_list, 'loss_embedded')[0])
        # direction_loss, direction_gt = self.loss_by_feat_one(torch.softmax(direction, 1), gt_direction_seg_list, 'loss_direction')
        # lane_mask = (1 - direction_gt[:, 0]).unsqueeze(1)
        # direction_loss['loss_direction'] = (direction_loss['loss_direction'] * lane_mask).sum() / \
        #             (lane_mask.sum() * direction_loss['loss_direction'].shape[1] + 1e-6)
        # loss.update(direction_loss)
        loss['loss_embedded_var'] = loss['loss_embedded'][0]
        loss['loss_embedded_dist'] = loss['loss_embedded'][1]
        loss['loss_embedded_reg'] = loss['loss_embedded'][2]
        del loss['loss_embedded']
        return loss