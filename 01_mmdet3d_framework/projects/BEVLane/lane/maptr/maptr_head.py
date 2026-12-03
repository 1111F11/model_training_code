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
from mmengine.structures import InstanceData
from mmdet.models.task_modules import (AssignResult, PseudoSampler,
                                       build_assigner, build_bbox_coder,
                                       build_sampler)
from mmcv.cnn import ConvModule, build_conv_layer
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh
@MODELS.register_module()
class BevEncoder(nn.Sequential):

    def __init__(self, in_channels: int, out_channels: int) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return super().forward(inputs)
    
@MODELS.register_module()
class MapTRHead(AnchorFreeHead):
    """Implements the DETR transformer head. See `paper: End-to-End Object
    Detection with Transformers.

    <https://arxiv.org/pdf/2005.12872>`_ for details.
    Args:
        num_classes (int): Number of categories excluding the background.
        in_channels (int): Number of channels in the input feature map.
        num_query (int): Number of query in Transformer.
        num_reg_fcs (int, optional): Number of fully-connected layers used in
            `FFN`, which is then used for the regression head. Default 2.
        transformer (obj:`mmcv.ConfigDict`|dict): Config for transformer.
            Default: None.
        sync_cls_avg_factor (bool): Whether to sync the avg_factor of
            all ranks. Default to False.
        positional_encoding (obj:`mmcv.ConfigDict`|dict):
            Config for position encoding.
        loss_cls (obj:`mmcv.ConfigDict`|dict): Config of the
            classification loss. Default `CrossEntropyLoss`.
        loss_bbox (obj:`mmcv.ConfigDict`|dict): Config of the
            regression loss. Default `L1Loss`.
        loss_iou (obj:`mmcv.ConfigDict`|dict): Config of the
            regression iou loss. Default `GIoULoss`.
        tran_cfg (obj:`mmcv.ConfigDict`|dict): Training config of
            transformer head.
        test_cfg (obj:`mmcv.ConfigDict`|dict): Testing config of
            transformer head.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """
    _version = 2
    def __init__(self,
                 num_classes=5,
                 in_channels=256,
                 hidden_channel=128,
                 use_lidar=False,
                 bias='auto',
                 num_query=100,
                 num_reg_fcs=2,
                 bev_w=200,
                 bev_h=100,
                 embed_dims=256,
                 num_classes_lane_shape=None,
                 num_classes_lane_color=None,
                 transformer=None,
                 sync_cls_avg_factor=False,
                 positional_encoding=dict(
                     type='mmdet.SinePositionalEncoding',
                     num_feats=128,
                     normalize=True),
                 code_weights=None,
                 bbox_coder=None,
                 loss_cls=dict(
                     type='mmdet.CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=True,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_cls_lane_shape=dict(
                    type='mmdet.FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=2.0),
                 loss_cls_lane_color=dict(
                    type='mmdet.FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=2.0),
                 loss_bbox=dict(type='mmdet.L1Loss', loss_weight=5.0),
                 loss_iou=dict(type='mmdet.GIoULoss', loss_weight=2.0),
                train_cfg=dict(
                    assigner=dict(
                        type='MapTRAssigner',
                        cls_cost=dict(type='mmdet.FocalLossCost', weight=2.0),
                        reg_cost=dict(type='BevLane_1_BBoxL1Cost', weight=0.0, box_format='xywh'),
                        # reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
                        # iou_cost=dict(type='IoUCost', weight=1.0), # Fake cost. This is just to make it compatible with DETR head.
                        iou_cost=dict(type='BevLane_1_IoUCost', iou_mode='giou', weight=0.0),
                        pts_cost=dict(type='OrderedPtsL1Cost', 
                                weight=5),
                        pc_range=[-15.0, -30.0, -2.0, 15.0, 30.0, 2.0])),
                 test_cfg=dict(max_per_img=100),
                 position_range=[-65, -65, -8.0, 65, 65, 8.0],
                 init_cfg=None,
                 normedlinear=False,
                 save_log=False,
                 with_box_refine=False,
                 num_vec=20, # Add for bevlane
                 num_pts_per_vec=2, # Add for bevlane
                 num_pts_per_gt_vec=2, # Add for bevlane
                 query_embed_type='all_pts', # Add for bevlane
                 transform_method='minmax', # Add for bevlane
                 gt_shift_pts_pattern='v0', # Add for bevlane
                 dir_interval=1, # Add for bevlane
                 loss_pts=dict(type='ChamferDistance', 
                             loss_src_weight=1.0, 
                             loss_dst_weight=1.0), # Add for bevlane
                 loss_dir=dict(type='PtsDirCosLoss', loss_weight=2.0), # Add for bevlane
                 **kwargs):
        # NOTE here use `AnchorFreeHead` instead of `TransformerHead`,
        # since it brings inconvenience when the initialization of
        # `AnchorFreeHead` is called.
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.num_pred = transformer.decoder.num_layers
        self.save_log = save_log
        self.with_box_refine = with_box_refine
        self.query_embed_type = query_embed_type
        self.use_lidar = use_lidar
        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']
        else:
            self.code_size = 10
        if code_weights is not None:
            self.code_weights = code_weights
        else:
            self.code_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]
        self.is_trans_onnx = False
        self.bg_cls_weight = 0
        self.bg_cls_weight_lane_loc = 0
        self.bg_cls_weight_lane_shape = 0
        self.bg_cls_weight_lane_color = 0
        self.sync_cls_avg_factor = sync_cls_avg_factor

        class_weight = loss_cls.get('class_weight', None)
        if class_weight is not None and (self.__class__ is MapTRHead):
            assert isinstance(class_weight, float), 'Expected ' \
                'class_weight to have type float. Found ' \
                f'{type(class_weight)}.'
            # NOTE following the official DETR rep0, bg_cls_weight means
            # relative classification weight of the no-object class.
            bg_cls_weight = loss_cls.get('bg_cls_weight', class_weight)
            assert isinstance(bg_cls_weight, float), 'Expected ' \
                'bg_cls_weight to have type float. Found ' \
                f'{type(bg_cls_weight)}.'
            class_weight = torch.ones(num_classes + 1) * class_weight
            # set background class as the last indice
            class_weight[num_classes] = bg_cls_weight
            loss_cls.update({'class_weight': class_weight})
            if 'bg_cls_weight' in loss_cls:
                loss_cls.pop('bg_cls_weight')
            self.bg_cls_weight = bg_cls_weight
        
        # class_weight_lane_shape = loss_cls_lane_shape.get('class_weight', None)
        # if class_weight_lane_shape is not None and (self.__class__ is MapTRHead):
        #     assert isinstance(class_weight_lane_shape, float), 'Expected ' \
        #         'class_weight to have type float. Found ' \
        #         f'{type(class_weight_lane_shape)}.'
        #     # NOTE following the official DETR rep0, bg_cls_weight means
        #     # relative classification weight of the no-object class.
        #     bg_cls_weight_lane_shape = loss_cls_lane_shape.get('bg_cls_weight', class_weight_lane_shape)
        #     assert isinstance(bg_cls_weight_lane_shape, float), 'Expected ' \
        #         'bg_cls_weight to have type float. Found ' \
        #         f'{type(bg_cls_weight_lane_shape)}.'
        #     class_weight_lane_shape = torch.ones(num_classes + 1) * class_weight_lane_shape
        #     # set background class as the last indice
        #     class_weight_lane_shape[num_classes] = bg_cls_weight_lane_shape
        #     loss_cls_lane_shape.update({'class_weight': class_weight_lane_shape})
        #     if 'bg_cls_weight' in loss_cls_lane_shape:
        #         loss_cls_lane_shape.pop('bg_cls_weight')
        #     self.bg_cls_weight_lane_shape = bg_cls_weight_lane_shape

        # class_weight_lane_color = loss_cls_lane_color.get('class_weight', None)
        # if class_weight_lane_color is not None and (self.__class__ is MapTRHead):
        #     assert isinstance(class_weight_lane_color, float), 'Expected ' \
        #         'class_weight to have type float. Found ' \
        #         f'{type(class_weight_lane_color)}.'
        #     # NOTE following the official DETR rep0, bg_cls_weight means
        #     # relative classification weight of the no-object class.
        #     bg_cls_weight_lane_color = loss_cls_lane_color.get('bg_cls_weight', class_weight_lane_color)
        #     assert isinstance(bg_cls_weight_lane_color, float), 'Expected ' \
        #         'bg_cls_weight to have type float. Found ' \
        #         f'{type(bg_cls_weight_lane_color)}.'
        #     class_weight_lane_color = torch.ones(num_classes + 1) * class_weight_lane_color
        #     # set background class as the last indice
        #     class_weight_lane_color[num_classes] = bg_cls_weight_lane_color
        #     loss_cls_lane_color.update({'class_weight': class_weight_lane_color})
        #     if 'bg_cls_weight' in loss_cls_lane_color:
        #         loss_cls_lane_color.pop('bg_cls_weight')
        #     self.bg_cls_weight_lane_color = bg_cls_weight_lane_color
        self.train_cfg = train_cfg
        self._init_assigner_sampler(loss_cls, loss_bbox)
        self.num_query = num_query
        self.num_classes = num_classes
        self.num_classes_lane_shape = num_classes_lane_shape
        self.num_classes_lane_color = num_classes_lane_color
        self.in_channels = in_channels
        self.bias = bias
        self.hidden_channel = hidden_channel
        self.num_reg_fcs = num_reg_fcs
        
        self.test_cfg = test_cfg
        self.fp16_enabled = False
        self.embed_dims = embed_dims
        self.position_range = position_range
        assert 'num_feats' in positional_encoding
        num_feats = positional_encoding['num_feats']
        assert num_feats * 2 == self.embed_dims, 'embed_dims should' \
            f' be exactly 2 times of num_feats. Found {self.embed_dims}' \
            f' and {num_feats}.'
        self.act_cfg = transformer.get('act_cfg',
                                       dict(type='ReLU', inplace=True))
        self.normedlinear = normedlinear
        
        self.transform_method = transform_method
        self.gt_shift_pts_pattern = gt_shift_pts_pattern
        num_query = num_vec * num_pts_per_vec
        self.num_query = num_query
        self.num_vec = num_vec
        self.num_pts_per_vec = num_pts_per_vec
        self.num_pts_per_gt_vec = num_pts_per_gt_vec
        self.dir_interval = dir_interval
        if loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes
        else:
            self.cls_out_channels = num_classes + 1
        # if loss_cls_lane_shape.use_sigmoid:
        #     self.cls_lane_shape_out_channels = num_classes_lane_shape
        # else:
        #     self.cls_lane_shape_out_channels = num_classes_lane_shape + 1
        # if loss_cls_lane_color.use_sigmoid:
        #     self.cls_lane_color_out_channels = num_classes_lane_color
        # else:
        #     self.cls_lane_color_out_channels = num_classes_lane_color + 1
        super(MapTRHead, self).__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            bbox_coder=bbox_coder,
            init_cfg=init_cfg)
        self.loss_cls = MODELS.build(loss_cls)
        self.loss_cls_lane_shape = MODELS.build(loss_cls_lane_shape)
        # self.loss_cls_lane_color = build_loss(loss_cls_lane_color)
        self.loss_bbox = MODELS.build(loss_bbox)
        self.loss_iou = MODELS.build(loss_iou)
        self.loss_pts = MODELS.build(loss_pts)
        self.loss_dir = MODELS.build(loss_dir)
        self.positional_encoding = MODELS.build(positional_encoding)
        self.transformer = MODELS.build(transformer)
        self.code_weights = nn.Parameter(torch.tensor(
            self.code_weights, requires_grad=False), requires_grad=False)
        # self.bbox_coder = TASK_UTILS.build(bbox_coder)
        self.pc_range = self.bbox_coder.pc_range
        self._init_layers()
        self.init_weights()

    def _init_layers(self):
        """Initialize classification branch and regression branch of head."""
        cls_branch = []
        # cls_branch.append(Linear(self.embed_dims * 2, self.embed_dims))
        # cls_branch.append(nn.LayerNorm(self.embed_dims))
        # cls_branch.append(nn.ReLU(inplace=True))
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch.append(nn.LayerNorm(self.embed_dims))
            cls_branch.append(nn.ReLU(inplace=True))
        cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))
        fc_cls = nn.Sequential(*cls_branch)

        # cls_lane_shape_branch = []
        # for _ in range(self.num_reg_fcs):
        #     cls_lane_shape_branch.append(Linear(self.embed_dims, self.embed_dims))
        #     cls_lane_shape_branch.append(nn.LayerNorm(self.embed_dims))
        #     cls_lane_shape_branch.append(nn.ReLU(inplace=True))
        # cls_lane_shape_branch.append(Linear(self.embed_dims, self.cls_lane_shape_out_channels))
        # fc_cls_lane_shape = nn.Sequential(*cls_lane_shape_branch)


        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, self.code_size))
        reg_branch = nn.Sequential(*reg_branch)

        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

        # last reg_branch is used to generate proposal from
        # encode feature map when as_two_stage is True.
        # num_pred = self.transformer.decoder.num_layers
        num_pred = self.num_pred
        if self.with_box_refine:
            self.cls_branches = _get_clones(fc_cls, num_pred)
            self.reg_branches = _get_clones(reg_branch, num_pred)
            # self.cls_lane_shape_branches = _get_clones(fc_cls_lane_shape, num_pred)
        else:
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(num_pred)])
            self.reg_branches = nn.ModuleList(
                [reg_branch for _ in range(num_pred)])
            # self.cls_lane_shape_branches = nn.ModuleList(
            #     [fc_cls_lane_shape for _ in range(num_pred)])

        if self.query_embed_type == 'all_pts':
            self.query_embedding = nn.Embedding(self.num_query,
                                                self.embed_dims * 2)
        elif self.query_embed_type == 'instance_pts':
            self.query_embedding = None
            self.instance_embedding = nn.Embedding(self.num_vec, self.embed_dims * 2)
            self.pts_embedding = nn.Embedding(self.num_pts_per_vec, self.embed_dims * 2)

        # Add bev encoder layer for lidar
        # a shared convolution
        if self.use_lidar == True:
            self.shared_conv = build_conv_layer(
                dict(type='Conv2d'),
                self.in_channels,
                self.hidden_channel,
                kernel_size=3,
                padding=1,
                bias=self.bias,
            )

        self.index = 0

    def init_weights(self):
        """Initialize weights of the DeformDETR head."""
        self.transformer.init_weights()
        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.cls_branches:
                nn.init.constant_(m[-1].bias, bias_init)
        # for m in self.reg_branches:
        #     constant_init(m[-1], 0, bias=0)
        # nn.init.constant_(self.reg_branches[0][-1].bias.data[2:], 0.)
    
    def _init_assigner_sampler(self, loss_cls, loss_bbox):
        """Initialize the target assigner and sampler of the head."""
        if self.train_cfg is None:
            return
        
        if self.train_cfg:
            assert 'assigner' in self.train_cfg, 'assigner should be provided '\
                'when train_cfg is set.'
            assert loss_cls['loss_weight'] == self.train_cfg.assigner['cls_cost']['weight'], \
                'The classification weight for loss and matcher should be' \
                'exactly the same.'
            assert loss_bbox['loss_weight'] == self.train_cfg.assigner['reg_cost'][
                'weight'], 'The regression L1 weight for loss and matcher ' \
                'should be exactly the same.'
            
        if 'sampler' in self.train_cfg:
            self.bbox_sampler = TASK_UTILS.build(self.train_cfg.sampler)
        else:
            self.sampler = PseudoSampler()
        if isinstance(self.train_cfg.assigner, dict):
            self.assigner = TASK_UTILS.build(self.train_cfg.assigner)
        elif isinstance(self.train_cfg.assigner, list):
            self.assigner = [
                TASK_UTILS.build(res) for res in self.train_cfg.assigner
            ]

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
    
    def forward_single(self, feats, metas):
        """Forward function.
        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
            prev_bev: previous bev featues
            only_bev: only compute BEV features with encoder. 
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        # bs,C,H,W = inputs.shape#（1，90，180，180
        batch_size = feats.shape[0] # input shape（1，256，180，180)
        if self.use_lidar:
            fusion_feat = self.shared_conv(feats) # (1,256, 180,180)
        else:
            fusion_feat = feats

        #################################
        # crop bev_size to generate map
        #################################
        _,c,h,w = fusion_feat.shape
        if self.bev_w != w:
            start_w = int((w - self.bev_w) / 2)
        else:
            start_w = 0
        
        start_h = 0
        
        fusion_feat = fusion_feat[:,:,start_h:start_h+self.bev_h, start_w:start_w+self.bev_w]
        
        fusion_feat_flatten = fusion_feat.contiguous().view(batch_size,c, -1).permute(0,2,1) # [BS, C, H*W] -> [BS, H*W, C]
        
        dtype = feats.dtype
        # import pdb;pdb.set_trace()
        if self.query_embed_type == 'all_pts':
            object_query_embeds = self.query_embedding.weight.to(dtype)
        elif self.query_embed_type == 'instance_pts':
            pts_embeds = self.pts_embedding.weight.unsqueeze(0)
            instance_embeds = self.instance_embedding.weight.unsqueeze(1)
            object_query_embeds = (pts_embeds + instance_embeds).flatten(0, 1).to(dtype)
        

        # bev_embed shape: bs, bev_h*bev_w, embed_dims
        bev_embed = fusion_feat_flatten #[BS, C, H*W]
        
        bev_mask = torch.zeros((batch_size, self.bev_h, self.bev_w),
                                device=bev_embed.device).to(dtype)
        bev_pos = self.positional_encoding(bev_mask).to(dtype)
        bev_pos_flatten = bev_pos.view(batch_size,
                                               bev_pos.shape[1],
                                               -1).permute(0,2,1)  # [BS, C, H*W] -> [BS, H*W, C]

        outputs = self.transformer(
            bev_embed,
            bev_pos_flatten,
            object_query_embeds,
            self.bev_h,
            self.bev_w,
            reg_branches=self.reg_branches if self.with_box_refine else None,  # noqa:E501
            cls_branches=None,
        )
        bev_embed, hs, init_reference, inter_references = outputs
        hs = hs.permute(0, 2, 1, 3)
        # hs = torch.nan_to_num(hs)
        outputs_classes = []
        outputs_coords = []
        outputs_pts_coords = []
        outputs_classes_lane_shape = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                # import pdb;pdb.set_trace()
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)
            # import pdb;pdb.set_trace()
            outputs_class = self.cls_branches[lvl](hs[lvl]
                                            .view(batch_size,self.num_vec, self.num_pts_per_vec,-1)
                                            .mean(2))
            # outputs_class_lane_shape = self.cls_lane_shape_branches[lvl](hs[lvl]
            #                                 .view(bs,self.num_vec, self.num_pts_per_vec,-1)
            #                                 .mean(2))
            tmp = self.reg_branches[lvl](hs[lvl])

            # TODO: check the shape of reference
            # assert reference.shape[-1] == 2
            tmp[..., 0:2] += reference[..., 0:2]
            tmp = tmp.sigmoid() # cx,cy,w,h
            # TODO: check if using sigmoid
            outputs_coord, outputs_pts_coord = self.transform_box(tmp)
            outputs_classes.append(outputs_class)
            # outputs_classes_lane_shape.append(outputs_class_lane_shape)
            outputs_coords.append(outputs_coord)
            outputs_pts_coords.append(outputs_pts_coord)

        outputs_classes = torch.stack(outputs_classes)
        # outputs_lane_shape = torch.stack(outputs_classes_lane_shape)
        outputs_coords = torch.stack(outputs_coords)
        outputs_pts_coords = torch.stack(outputs_pts_coords)
        outs = {
            'bev_embed': bev_embed,
            'all_cls_scores': outputs_classes,
            # 'all_cls_scores_lane_shape': outputs_lane_shape,
            'all_bbox_preds': outputs_coords,
            'all_pts_preds': outputs_pts_coords,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'enc_pts_preds': None
        }

        return [outs]
    
    def export_onnx_2(self, feats, metas):
        """Forward function.
        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
            prev_bev: previous bev featues
            only_bev: only compute BEV features with encoder. 
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        # bs,C,H,W = inputs.shape#（1，90，180，180
        batch_size = feats.shape[0] # input shape（1，256，180，180)
        if self.use_lidar:
            fusion_feat = self.shared_conv(feats) # (1,256, 180,180)
        else:
            fusion_feat = feats
        from tools.visual.feature_visualization import draw_feature_map
        draw_feature_map(fusion_feat, save_dir='visual/lane_feat', i=self.index)
        self.index += 1
        #################################
        # crop bev_size to generate map
        #################################
        _,c,h,w = fusion_feat.shape
        # if self.bev_w != w:
        #     start_w = int((w - self.bev_w) / 2)
        # else:
        #     start_w = 0
        start_w=0
        start_h = 0
        
        fusion_feat = fusion_feat[:,:,start_h:start_h+self.bev_h, start_w:start_w+self.bev_w]
        
        fusion_feat_flatten = fusion_feat.contiguous().view(batch_size,c, -1).permute(0,2,1) # [BS, C, H*W] -> [BS, H*W, C]
        
        dtype = feats.dtype
        # import pdb;pdb.set_trace()
        if self.query_embed_type == 'all_pts':
            object_query_embeds = self.query_embedding.weight.to(dtype)
        elif self.query_embed_type == 'instance_pts':
            pts_embeds = self.pts_embedding.weight.unsqueeze(0)
            instance_embeds = self.instance_embedding.weight.unsqueeze(1)
            object_query_embeds = (pts_embeds + instance_embeds).flatten(0, 1).to(dtype)
        

        # bev_embed shape: bs, bev_h*bev_w, embed_dims
        bev_embed = fusion_feat_flatten #[BS, C, H*W]
        
        bev_mask = torch.zeros((batch_size, self.bev_h, self.bev_w),
                                device=bev_embed.device).to(dtype)
        bev_pos = self.positional_encoding(bev_mask).to(dtype)
        bev_pos_flatten = bev_pos.view(batch_size,
                                               bev_pos.shape[1],
                                               -1).permute(0,2,1)  # [BS, C, H*W] -> [BS, H*W, C]
        self.transformer.decoder.return_intermediate = False
        outputs = self.transformer(
            bev_embed,
            bev_pos_flatten,
            object_query_embeds,
            self.bev_h,
            self.bev_w,
            reg_branches=self.reg_branches if self.with_box_refine else None,  # noqa:E501
            cls_branches=None,
        )
        bev_embed, hs, init_reference, inter_references = outputs
        hs = hs.permute(1, 0, 2)
        # hs = torch.nan_to_num(hs)
        outputs_classes = []
        outputs_coords = []
        outputs_pts_coords = []
        outputs_classes_lane_shape = []
        # for lvl in range(hs.shape[0]):
            # if lvl == 0:
            #     # import pdb;pdb.set_trace()
            #     reference = init_reference
            # else:
        lvl = 2
        reference = inter_references
        reference = inverse_sigmoid(reference)
        # import pdb;pdb.set_trace()
        outputs_class = self.cls_branches[lvl](hs
                                        .view(batch_size,self.num_vec, self.num_pts_per_vec,-1)
                                        .mean(2))
        # outputs_class_lane_shape = self.cls_lane_shape_branches[lvl](hs[lvl]
        #                                 .view(bs,self.num_vec, self.num_pts_per_vec,-1)
        #                                 .mean(2))
        tmp = self.reg_branches[lvl](hs)

        # TODO: check the shape of reference
        # assert reference.shape[-1] == 2
        tmp[..., 0:2] += reference[..., 0:2]
        tmp = tmp.sigmoid() # cx,cy,w,h
        # TODO: check if using sigmoid
        outputs_coord, outputs_pts_coord = self.transform_box(tmp)
        # outputs_classes.append(outputs_class)
        # # outputs_classes_lane_shape.append(outputs_class_lane_shape)
        # outputs_coords.append(outputs_coord)
        # outputs_pts_coords.append(outputs_pts_coord)

        # outputs_classes = torch.stack(outputs_classes)
        # # outputs_lane_shape = torch.stack(outputs_classes_lane_shape)
        # outputs_coords = torch.stack(outputs_coords)
        # outputs_pts_coords = torch.stack(outputs_pts_coords)
        outs = {
            # 'bev_embed': bev_embed,
            'all_cls_scores': outputs_class,
            # 'all_cls_scores_lane_shape': outputs_lane_shape,
            # 'all_bbox_preds': outputs_coord,
            'all_pts_preds': outputs_pts_coord,
            # 'enc_cls_scores': None,
            # 'enc_bbox_preds': None,
            # 'enc_pts_preds': None
        }

        return outs
    
    def transform_box(self, pts, y_first=False):
        """
        Converting the points set into bounding box.

        Args:
            pts: the input points sets (fields), each points
                set (fields) is represented as 2n scalar.
            y_first: if y_fisrt=True, the point set is represented as
                [y1, x1, y2, x2 ... yn, xn], otherwise the point set is
                represented as [x1, y1, x2, y2 ... xn, yn].
        Returns:
            The bbox [cx, cy, w, h] transformed from points.
        """
        pts_reshape = pts.view(pts.shape[0], self.num_vec,
                                self.num_pts_per_vec,2)
        pts_y = pts_reshape[:, :, :, 0] if y_first else pts_reshape[:, :, :, 1]
        pts_x = pts_reshape[:, :, :, 1] if y_first else pts_reshape[:, :, :, 0]
        if self.transform_method == 'minmax':
            # import pdb;pdb.set_trace()

            xmin = pts_x.min(dim=2, keepdim=True)[0]
            xmax = pts_x.max(dim=2, keepdim=True)[0]
            ymin = pts_y.min(dim=2, keepdim=True)[0]
            ymax = pts_y.max(dim=2, keepdim=True)[0]
            bbox = torch.cat([xmin, ymin, xmax, ymax], dim=2)
            bbox = bbox_xyxy_to_cxcywh(bbox)
        else:
            raise NotImplementedError
        return bbox, pts_reshape
    
    def _get_target_single(self,
                           cls_score,
                           bbox_pred,
                           pts_pred,
                           gt_labels,
                           gt_bboxes,
                           gt_shifts_pts,
                           gt_bboxes_ignore=None):
        """"Compute regression and classification targets for one image.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            cls_score (Tensor): Box score logits from a single decoder layer
                for one image. Shape [num_query, cls_out_channels].
            bbox_pred (Tensor): Sigmoid outputs from a single decoder layer
                for one image, with normalized coordinate (cx, cy, w, h) and
                shape [num_query, 4].
            gt_bboxes (Tensor): Ground truth bboxes for one image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels (Tensor): Ground truth class indices for one image
                with shape (num_gts, ).
            gt_bboxes_ignore (Tensor, optional): Bounding boxes
                which can be ignored. Default None.
        Returns:
            tuple[Tensor]: a tuple containing the following for one image.
                - labels (Tensor): Labels of each image.
                - label_weights (Tensor]): Label weights of each image.
                - bbox_targets (Tensor): BBox targets of each image.
                - bbox_weights (Tensor): BBox weights of each image.
                - pos_inds (Tensor): Sampled positive indices for each image.
                - neg_inds (Tensor): Sampled negative indices for each image.
        """
        # import pdb;pdb.set_trace()
        num_bboxes = bbox_pred.size(0)
        # assigner and sampler
        gt_c = gt_bboxes.shape[-1]
        # import pdb;pdb.set_trace()
        assign_result, order_index = self.assigner.assign(bbox_pred, cls_score, pts_pred,
                                             gt_bboxes, gt_labels, gt_shifts_pts,
                                             gt_bboxes_ignore)
        gt_instances, pred_instances = InstanceData(
            bboxes=gt_bboxes), InstanceData(priors=bbox_pred)
        sampling_result = self.sampler.sample(assign_result, pred_instances,
                                              gt_instances)
        
        # import pdb;pdb.set_trace()
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds

        # label targets
        labels = gt_bboxes.new_full((num_bboxes,),
                                    self.num_classes,
                                    dtype=torch.long)
        labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_ones(num_bboxes)

        # bbox targets
        bbox_targets = torch.zeros_like(bbox_pred)[..., :gt_c]
        bbox_weights = torch.zeros_like(bbox_pred)
        bbox_weights[pos_inds] = 1.0

        # pts targets
        # import pdb;pdb.set_trace()
        # pts_targets = torch.zeros_like(pts_pred)
        # num_query, num_order, num_points, num_coords
        if order_index is None:
            # import pdb;pdb.set_trace()
            assigned_shift = gt_labels[sampling_result.pos_assigned_gt_inds]
        else:
            assigned_shift = order_index[sampling_result.pos_inds, sampling_result.pos_assigned_gt_inds]
        pts_targets = pts_pred.new_zeros((pts_pred.size(0),
                        pts_pred.size(1), pts_pred.size(2)))
        pts_weights = torch.zeros_like(pts_targets)
        pts_weights[pos_inds] = 1.0

        # DETR
        bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
        pts_targets[pos_inds] = gt_shifts_pts[sampling_result.pos_assigned_gt_inds,assigned_shift,:,:]
        return (labels, label_weights, bbox_targets, bbox_weights,
                pts_targets, pts_weights,
                pos_inds, neg_inds)

    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    pts_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_shifts_pts_list,
                    gt_bboxes_ignore_list=None):
        """"Compute regression and classification targets for a batch image.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            cls_scores_list (list[Tensor]): Box score logits from a single
                decoder layer for each image with shape [num_query,
                cls_out_channels].
            bbox_preds_list (list[Tensor]): Sigmoid outputs from a single
                decoder layer for each image, with normalized coordinate
                (cx, cy, w, h) and shape [num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            tuple: a tuple containing the following targets.
                - labels_list (list[Tensor]): Labels for all images.
                - label_weights_list (list[Tensor]): Label weights for all \
                    images.
                - bbox_targets_list (list[Tensor]): BBox targets for all \
                    images.
                - bbox_weights_list (list[Tensor]): BBox weights for all \
                    images.
                - num_total_pos (int): Number of positive samples in all \
                    images.
                - num_total_neg (int): Number of negative samples in all \
                    images.
        """
        assert gt_bboxes_ignore_list is None, \
            'Only supports for gt_bboxes_ignore setting to None.'
        num_imgs = len(cls_scores_list)
        gt_bboxes_ignore_list = [
            gt_bboxes_ignore_list for _ in range(num_imgs)
        ]

        (labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, pts_targets_list, pts_weights_list,
         pos_inds_list, neg_inds_list) = multi_apply(
            self._get_target_single, cls_scores_list, bbox_preds_list,pts_preds_list,
            gt_labels_list, gt_bboxes_list, gt_shifts_pts_list, gt_bboxes_ignore_list)
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, bbox_targets_list,
                bbox_weights_list, pts_targets_list, pts_weights_list,
                num_total_pos, num_total_neg)

    def loss_by_feat_single(self,
                    cls_scores,
                    bbox_preds,
                    pts_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_shifts_pts_list,
                    gt_bboxes_ignore_list=None):
        """"Loss function for outputs from a single decoder layer of a single
        feature level.
        Args:
            cls_scores (Tensor): Box score logits from a single decoder layer
                for all images. Shape [bs, num_query, cls_out_channels].
            bbox_preds (Tensor): Sigmoid outputs from a single decoder layer
                for all images, with normalized coordinate (cx, cy, w, h) and
                shape [bs, num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            gt_pts_list (list[Tensor]): Ground truth pts for each image
                with shape (num_gts, fixed_num, 2) in [x,y] format.
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components for outputs from
                a single decoder layer.
        """
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        pts_preds_list = [pts_preds[i] for i in range(num_imgs)]
        # import pdb;pdb.set_trace()
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,pts_preds_list,
                                           gt_bboxes_list, gt_labels_list,gt_shifts_pts_list,
                                           gt_bboxes_ignore_list)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         pts_targets_list, pts_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        # import pdb;pdb.set_trace()
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)
        pts_targets = torch.cat(pts_targets_list, 0)
        pts_weights = torch.cat(pts_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # import pdb;pdb.set_trace()
        # regression L1 loss
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        normalized_bbox_targets = normalize_2d_bbox(bbox_targets, self.pc_range)
        # normalized_bbox_targets = bbox_targets
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights

        loss_bbox = self.loss_bbox(
            bbox_preds[isnotnan, :4], normalized_bbox_targets[isnotnan,
                                                               :4], bbox_weights[isnotnan, :4],
            avg_factor=num_total_pos)

        # regression pts CD loss
        # pts_preds = pts_preds
        # import pdb;pdb.set_trace()
        
        # num_samples, num_order, num_pts, num_coords
        normalized_pts_targets = normalize_2d_pts(pts_targets, self.pc_range)

        # num_samples, num_pts, num_coords
        pts_preds = pts_preds.reshape(-1, pts_preds.size(-2),pts_preds.size(-1))
        if self.num_pts_per_vec != self.num_pts_per_gt_vec:
            pts_preds = pts_preds.permute(0,2,1)
            pts_preds = F.interpolate(pts_preds, size=(self.num_pts_per_gt_vec), mode='linear',
                                    align_corners=True)
            pts_preds = pts_preds.permute(0,2,1).contiguous()

        # import pdb;pdb.set_trace()
        loss_pts = self.loss_pts(
            pts_preds[isnotnan,:,:], normalized_pts_targets[isnotnan,
                                                            :,:], 
            pts_weights[isnotnan,:,:],
            avg_factor=num_total_pos * self.num_pts_per_gt_vec)
            # avg_factor=num_total_pos)
        dir_weights = pts_weights[:, :-self.dir_interval,0]
        denormed_pts_preds = denormalize_2d_pts(pts_preds, self.pc_range)
        denormed_pts_preds_dir = denormed_pts_preds[:,self.dir_interval:,:] - denormed_pts_preds[:,:-self.dir_interval,:]
        pts_targets_dir = pts_targets[:, self.dir_interval:,:] - pts_targets[:,:-self.dir_interval,:]
        # dir_weights = pts_weights[:, indice,:-1,0]
        # import pdb;pdb.set_trace()
        loss_dir = self.loss_dir(
            denormed_pts_preds_dir[isnotnan,:,:], pts_targets_dir[isnotnan,
                                                                          :,:],
            dir_weights[isnotnan,:],
            avg_factor=num_total_pos)

        bboxes = denormalize_2d_bbox(bbox_preds, self.pc_range)
        # regression IoU loss, defaultly GIoU loss
        loss_iou = self.loss_iou(
            bboxes[isnotnan, :4], bbox_targets[isnotnan, :4], bbox_weights[isnotnan, :4], 
            avg_factor=num_total_pos)

        # loss_cls = torch.nan_to_num(loss_cls)
        # loss_bbox = torch.nan_to_num(loss_bbox)
        # loss_iou = torch.nan_to_num(loss_iou)
        # loss_pts = torch.nan_to_num(loss_pts)
        # loss_dir = torch.nan_to_num(loss_dir)
        return loss_cls, loss_bbox, loss_iou, loss_pts, loss_dir

    # @force_fp32(apply_to=('preds_dicts'))
    def loss_by_feat(self,
        preds_dicts: Tuple[List[dict]],
        batch_gt_instances_3d: List[InstanceData], 
        *args,
        **kwargs):
        """"Loss function.
        Args:

            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            preds_dicts:
                all_cls_scores (Tensor): Classification score of all
                    decoder layers, has shape
                    [nb_dec, bs, num_query, cls_out_channels].
                all_bbox_preds (Tensor): Sigmoid regression
                    outputs of all decode layers. Each is a 4D-tensor with
                    normalized coordinate format (cx, cy, w, h) and shape
                    [nb_dec, bs, num_query, 4].
                enc_cls_scores (Tensor): Classification scores of
                    points on encode feature map , has shape
                    (N, h*w, num_classes). Only be passed when as_two_stage is
                    True, otherwise is None.
                enc_bbox_preds (Tensor): Regression results of each points
                    on the encode feature map, has shape (N, h*w, 4). Only be
                    passed when as_two_stage is True, otherwise is None.
            gt_bboxes_ignore (list[Tensor], optional): Bounding boxes
                which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        gt_bboxes_ignore = None
        gt_bboxes_list = [gt_instances_3d.bboxes for gt_instances_3d in batch_gt_instances_3d]
        gt_labels_list = [gt_instances_3d.det_labels for gt_instances_3d in batch_gt_instances_3d]
        gt_vecs_list = copy.deepcopy(gt_bboxes_list)
        # import pdb;pdb.set_trace()

        all_cls_scores = preds_dicts[0][0]['all_cls_scores']
        all_bbox_preds = preds_dicts[0][0]['all_bbox_preds']
        all_pts_preds  = preds_dicts[0][0]['all_pts_preds']
        enc_cls_scores = preds_dicts[0][0]['enc_cls_scores']
        enc_bbox_preds = preds_dicts[0][0]['enc_bbox_preds']
        enc_pts_preds  = preds_dicts[0][0]['enc_pts_preds']

        num_dec_layers = len(all_cls_scores)
        device = all_cls_scores.device

        # gt_bboxes_list = [torch.cat(
        #     (gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
        #     dim=1).to(device) for gt_bboxes in gt_bboxes_list]
        # import pdb;pdb.set_trace()
        # gt_bboxes_list = [
        #     gt_bboxes.to(device) for gt_bboxes in gt_bboxes_list]
        gt_bboxes_list = [
            gt_bboxes.bbox.to(device) for gt_bboxes in gt_vecs_list]
        gt_pts_list = [
            gt_bboxes.fixed_num_sampled_points.to(device) for gt_bboxes in gt_vecs_list]
        if self.gt_shift_pts_pattern == 'v0':
            gt_shifts_pts_list = [
                gt_bboxes.shift_fixed_num_sampled_points.to(device) for gt_bboxes in gt_vecs_list]
        elif self.gt_shift_pts_pattern == 'v1':
            gt_shifts_pts_list = [
                gt_bboxes.shift_fixed_num_sampled_points_v1.to(device) for gt_bboxes in gt_vecs_list]
        elif self.gt_shift_pts_pattern == 'v2':
            gt_shifts_pts_list = [
                gt_bboxes.shift_fixed_num_sampled_points_v2.to(device) for gt_bboxes in gt_vecs_list]
        elif self.gt_shift_pts_pattern == 'v3':
            gt_shifts_pts_list = [
                gt_bboxes.shift_fixed_num_sampled_points_v3.to(device) for gt_bboxes in gt_vecs_list]
        elif self.gt_shift_pts_pattern == 'v4':
            gt_shifts_pts_list = [
                gt_bboxes.shift_fixed_num_sampled_points_v4.to(device) for gt_bboxes in gt_vecs_list]
        else:
            raise NotImplementedError
        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        all_gt_pts_list = [gt_pts_list for _ in range(num_dec_layers)]
        all_gt_shifts_pts_list = [gt_shifts_pts_list for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [
            gt_bboxes_ignore for _ in range(num_dec_layers)
        ]
        # import pdb;pdb.set_trace()
        losses_cls, losses_bbox, losses_iou, losses_pts, losses_dir = multi_apply(
            self.loss_by_feat_single, all_cls_scores, all_bbox_preds,all_pts_preds,
            all_gt_bboxes_list, all_gt_labels_list,all_gt_shifts_pts_list,
            all_gt_bboxes_ignore_list)

        loss_dict = dict()
        # loss of proposal generated from encode feature map.
        if enc_cls_scores is not None:
            binary_labels_list = [
                torch.zeros_like(gt_labels_list[i])
                for i in range(len(all_gt_labels_list))
            ]
            # TODO bug here
            enc_loss_cls, enc_losses_bbox, enc_losses_iou, enc_losses_pts, enc_losses_dir = \
                self.loss_by_feat_single(enc_cls_scores, enc_bbox_preds, enc_pts_preds,
                                 gt_bboxes_list, binary_labels_list, gt_pts_list,gt_bboxes_ignore)
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox
            loss_dict['enc_losses_iou'] = enc_losses_iou
            loss_dict['enc_losses_pts'] = enc_losses_pts
            loss_dict['enc_losses_dir'] = enc_losses_dir

        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_iou'] = losses_iou[-1]
        loss_dict['loss_pts'] = losses_pts[-1]
        loss_dict['loss_dir'] = losses_dir[-1]
        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i, loss_iou_i, loss_pts_i, loss_dir_i in zip(losses_cls[:-1],
                                           losses_bbox[:-1],
                                           losses_iou[:-1],
                                           losses_pts[:-1],
                                           losses_dir[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_iou'] = loss_iou_i
            loss_dict[f'd{num_dec_layer}.loss_pts'] = loss_pts_i
            loss_dict[f'd{num_dec_layer}.loss_dir'] = loss_dir_i
            num_dec_layer += 1
        return loss_dict

    def loss(self, batch_feats, batch_data_samples):
        """Loss function for CenterHead.

        Args:
            batch_feats (): Features in a batch.
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`.
        Returns:
            dict[str:torch.Tensor]: Loss of heatmap and bbox of each task.
        """
        batch_input_metas, batch_gt_instances_3d = [], []
        for data_sample in batch_data_samples:
            batch_input_metas.append(data_sample.metainfo)
            batch_gt_instances_3d.append(data_sample.gt_instances_lane)
        preds_dicts = self(batch_feats, batch_input_metas)
        loss = self.loss_by_feat(preds_dicts, batch_gt_instances_3d)

        return loss
    
    def predict(self, batch_feats, batch_input_metas):
        preds_dicts = self(batch_feats, batch_input_metas)
        res = self.predict_by_feat(preds_dicts, batch_input_metas)
        return res

    def export(self, batch_feats, batch_input_metas):
        preds_dicts = self(batch_feats, batch_input_metas)
        return preds_dicts
    
    # @force_fp32(apply_to=('preds_dicts'))
    def predict_by_feat(self, preds_dicts, img_metas, rescale=False):
        """Generate bboxes from bbox head predictions.
        Args:
            preds_dicts (tuple[list[dict]]): Prediction results.
            img_metas (list[dict]): Point cloud and image's meta info.
        Returns:
            list[dict]: Decoded bbox, scores and labels after nms.
        """
        # bboxes: xmin, ymin, xmax, ymax
        rets = []
        for layer_id, preds_dict in enumerate(preds_dicts):
            preds_dicts = self.bbox_coder.decode(preds_dict[layer_id])

            num_samples = len(preds_dicts)
            ret_layer = []
            for i in range(num_samples):
                preds = preds_dicts[i]
                bboxes = preds['bboxes']
                # bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5

                # code_size = bboxes.shape[-1]
                # bboxes = img_metas[i]['box_type_3d'](bboxes, code_size)
                scores = preds['scores']
                labels = preds['labels']
                pts = preds['pts']
                ret = dict(
                    bboxes=pts,
                    scores=scores,
                    labels=labels,
                )
                temp_instances = InstanceData()
                # temp_instances.bboxes_3d = metas[0]['box_type_3d'](
                #     ret['bboxes'], box_dim=ret['bboxes'].shape[-1])
                temp_instances.bboxes_3d = ret['bboxes']
                temp_instances.scores_3d = ret['scores']
                temp_instances.labels_3d = ret['labels']

                ret_layer.append(temp_instances)
            rets.append(ret_layer)
            
        assert len(
            rets
        ) == 1, f'only support one layer now, but get {len(rets)} layers'

        return rets[0]