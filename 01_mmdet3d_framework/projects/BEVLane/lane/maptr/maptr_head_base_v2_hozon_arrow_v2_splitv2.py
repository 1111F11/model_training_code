import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from .detr_head_base import DETRHeadBase
from mmengine.model.weight_init import bias_init_with_prob
from mmdet3d.registry import MODELS, TASK_UTILS

from mmcv.cnn import Linear
from mmdet.models.layers.transformer import inverse_sigmoid
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh
from mmdet.models.utils import multi_apply
from mmdet.utils import reduce_mean
from mmdet.models.task_modules import PseudoSampler
from mmengine.structures import InstanceData
from .bevfeature_slice import BevFeatureSlicer
from .bevfeature_crop import BevFeatureCrop
from mmcv.cnn import ConvModule, build_conv_layer
def normalize_2d_bbox(bboxes, pc_range):

    patch_h = pc_range[4]-pc_range[1]
    patch_w = pc_range[3]-pc_range[0]
    cxcywh_bboxes = bbox_xyxy_to_cxcywh(bboxes)
    cxcywh_bboxes[...,0:1] = cxcywh_bboxes[..., 0:1] - pc_range[0]
    cxcywh_bboxes[...,1:2] = cxcywh_bboxes[...,1:2] - pc_range[1]
    factor = bboxes.new_tensor([patch_w, patch_h,patch_w,patch_h])

    normalized_bboxes = cxcywh_bboxes / factor
    return normalized_bboxes

def normalize_2d_pts(pts, pc_range):
    patch_h = pc_range[4]-pc_range[1]
    patch_w = pc_range[3]-pc_range[0]
    new_pts = pts.clone()
    new_pts[...,0:1] = pts[..., 0:1] - pc_range[0]
    new_pts[...,1:2] = pts[...,1:2] - pc_range[1]
    factor = pts.new_tensor([patch_w, patch_h])
    normalized_pts = new_pts / factor
    return normalized_pts

def denormalize_2d_bbox(bboxes, pc_range):

    bboxes = bbox_cxcywh_to_xyxy(bboxes)
    bboxes[..., 0::2] = (bboxes[..., 0::2]*(pc_range[3] -
                            pc_range[0]) + pc_range[0])
    bboxes[..., 1::2] = (bboxes[..., 1::2]*(pc_range[4] -
                            pc_range[1]) + pc_range[1])

    return bboxes
def denormalize_2d_pts(pts, pc_range):
    new_pts = pts.clone()
    new_pts[...,0:1] = (pts[..., 0:1]*(pc_range[3] -
                            pc_range[0]) + pc_range[0])
    new_pts[...,1:2] = (pts[...,1:2]*(pc_range[4] -
                            pc_range[1]) + pc_range[1])
    return new_pts

@MODELS.register_module()
class MapTRHeadBaseV2HozonArrowV2SplitV2(DETRHeadBase):
    """Head of Detr3D.
    Args:
        with_box_refine (bool): Whether to refine the reference points
            in the decoder. Defaults to False.
        as_two_stage (bool) : Whether to generate the proposal from
            the outputs of encoder.
        transformer (obj:`ConfigDict`): ConfigDict is used for building
            the Encoder and Decoder.
        bev_h, bev_w (int): spatial shape of BEV queries.
    """

    def __init__(self,
                 *args,
                 with_box_refine=False,
                 as_two_stage=False,
                 transformer=None,
                 bbox_coder=None,
                 num_cls_fcs=2,
                 code_weights=None,
                 bev_h=30,
                 bev_w=30,
                 num_vec=20,
                 num_vec_arrow=20,
                 num_vec_splitpoint=20,
                 num_pts_per_vec=2,
                 num_pts_per_vec_arrow=4,
                 num_pts_per_vec_splitpoint=1,
                 num_pts_per_gt_vec=2,
                 query_embed_type='all_pts',
                 transform_method='minmax',
                 gt_shift_pts_pattern='v0',
                 dir_interval=1,
                 num_classes_shape=2,
                 num_classes_color=2,
                 num_classes_split=3,
                 num_classes_arrow=19,
                 num_classes_splitpoint=2,
                 loss_cls_shape=dict(
                    type='mmdet.FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=2.0),
                 loss_cls_color=dict(
                    type='mmdet.FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=2.0),
                 loss_cls_split=dict(
                    type='mmdet.FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=2.0),
                 loss_pts=dict(type='ChamferDistance', 
                             loss_src_weight=1.0, 
                             loss_dst_weight=1.0),
                 loss_dir=dict(type='PtsDirCosLoss', loss_weight=2.0),
                 grid_conf=None,
                 lane_grid_conf=None,
                 pc_use_2d=False,
                 inter_point=False,
                 crop_feat=False,
                 **kwargs):

        self.bev_h = bev_h
        self.bev_w = bev_w
        self.fp16_enabled = False
        self.pc_use_2d = pc_use_2d
        self.with_box_refine = with_box_refine
        self.as_two_stage = as_two_stage
        if self.as_two_stage:
            transformer['as_two_stage'] = self.as_two_stage
        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']
        else:
            self.code_size = 10
        if code_weights is not None:
            self.code_weights = code_weights
        else:
            self.code_weights = [1.0, 1.0, 1.0,
                                 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]

        # self.bbox_coder = build_bbox_coder(bbox_coder)
        self.bbox_coder = TASK_UTILS.build(bbox_coder)
        self.pc_range = self.bbox_coder.pc_range
        self.num_cls_fcs = num_cls_fcs - 1
        self.query_embed_type = query_embed_type
        self.num_vec = num_vec + num_vec_arrow + num_vec_splitpoint
        self.num_arrow = num_vec_arrow
        self.num_lane = num_vec
        self.num_splitpoint = num_vec_splitpoint
       
        self.num_pts_per_vec = num_pts_per_vec
        self.num_pts_per_vec_arrow = num_pts_per_vec_arrow
        self.num_pts_per_vec_splitpoint = num_pts_per_vec_splitpoint
        self.num_pts_per_gt_vec = num_pts_per_gt_vec
        self.gt_shift_pts_pattern = gt_shift_pts_pattern

        self.num_pts_lane = self.num_lane * num_pts_per_vec
        self.num_pts_arrow = num_vec_arrow * num_pts_per_vec_arrow
        self.num_pts_splitpoint = num_vec_splitpoint * num_pts_per_vec_splitpoint

        self.inter_point = inter_point

        self.bg_cls_weight_shape = 0
        self.bg_cls_weight_color = 0
        self.sync_cls_avg_factor_shape = True
        self.sync_cls_avg_factor_color = True
        class_weight = loss_cls_shape.get('class_weight', None)
        if class_weight is not None and (self.__class__ is MapTRHeadBaseV2HozonArrowV2SplitV2):
            assert isinstance(class_weight, float), 'Expected ' \
                'class_weight to have type float. Found ' \
                f'{type(class_weight)}.'
            # NOTE following the official DETR rep0, bg_cls_weight means
            # relative classification weight of the no-object class.
            bg_cls_weight = loss_cls_shape.get('bg_cls_weight', class_weight)
            assert isinstance(bg_cls_weight, float), 'Expected ' \
                'bg_cls_weight to have type float. Found ' \
                f'{type(bg_cls_weight)}.'
            class_weight = torch.ones(num_classes_shape + 1) * class_weight
            # set background class as the last indice
            class_weight[num_classes_shape] = bg_cls_weight
            loss_cls_shape.update({'class_weight': class_weight})
            if 'bg_cls_weight' in loss_cls_shape:
                loss_cls_shape.pop('bg_cls_weight')
            self.bg_cls_weight_shape = loss_cls_shape
        
        class_weight = loss_cls_color.get('class_weight', None)
        if class_weight is not None and (self.__class__ is MapTRHeadBaseV2HozonArrowV2SplitV2):
            assert isinstance(class_weight, float), 'Expected ' \
                'class_weight to have type float. Found ' \
                f'{type(class_weight)}.'
            # NOTE following the official DETR rep0, bg_cls_weight means
            # relative classification weight of the no-object class.
            bg_cls_weight = loss_cls_color.get('bg_cls_weight', class_weight)
            assert isinstance(bg_cls_weight, float), 'Expected ' \
                'bg_cls_weight to have type float. Found ' \
                f'{type(bg_cls_weight)}.'
            class_weight = torch.ones(num_classes_color + 1) * class_weight
            # set background class as the last indice
            class_weight[num_classes_color] = bg_cls_weight
            loss_cls_color.update({'class_weight': class_weight})
            if 'bg_cls_weight' in loss_cls_color:
                loss_cls_color.pop('bg_cls_weight')
            self.bg_cls_weight_color = loss_cls_color

        super(MapTRHeadBaseV2HozonArrowV2SplitV2, self).__init__(
            *args, transformer=transformer, **kwargs)
        self.code_weights = nn.Parameter(torch.tensor(
            self.code_weights, requires_grad=False), requires_grad=False)
        self.loss_cls_shape = MODELS.build(loss_cls_shape)
        self.loss_cls_color = MODELS.build(loss_cls_color)
        self.loss_cls_split = MODELS.build(loss_cls_split)

        if self.loss_cls_shape.use_sigmoid:
            self.cls_out_channels_shape = num_classes_shape
        else:
            self.cls_out_channels_shape = num_classes_shape + 1
        
        if self.loss_cls_color.use_sigmoid:
            self.cls_out_channels_color = num_classes_color
        else:
            self.cls_out_channels_color = num_classes_color + 1

        if self.loss_cls_color.use_sigmoid:
            self.cls_out_channels_color = num_classes_color
        else:
            self.cls_out_channels_color = num_classes_color + 1
        if self.loss_cls.use_sigmoid:
            self.cls_out_channels_arrow = num_classes_arrow
        else:
            self.cls_out_channels_arrow = num_classes_arrow + 1

        if self.loss_cls.use_sigmoid:
            self.cls_out_channels_splitpoint = num_classes_splitpoint
        else:
            self.cls_out_channels_splitpoint = num_classes_splitpoint + 1

        if self.loss_cls_split.use_sigmoid:
            self.cls_out_channels_split = num_classes_split
        else:
            self.cls_out_channels_split = num_classes_split + 1
        
        self.num_classes_shape = num_classes_shape
        self.num_classes_color = num_classes_color
        self.num_classes_arrow = num_classes_arrow
        self.num_classes_split = num_classes_split
        self.num_classes_splitpoint = num_classes_splitpoint
        num_query = self.num_pts_lane + self.num_pts_arrow + self.num_pts_splitpoint
        self.num_query = num_query
        self.loss_pts = MODELS.build(loss_pts)
        self.loss_dir =  MODELS.build(loss_dir)
        self.transform_method = transform_method
        if crop_feat:
            self.lane_feat_slicer = BevFeatureCrop(grid_conf, lane_grid_conf)
        else:
            self.lane_feat_slicer = BevFeatureSlicer(grid_conf, lane_grid_conf)
        self.dir_interval = dir_interval
        
        self._init_layers()

    def _init_layers(self):
        """Initialize classification branch and regression branch of head."""
        cls_branch = []
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch.append(nn.LayerNorm(self.embed_dims))
            cls_branch.append(nn.ReLU(inplace=True))
        cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))
        fc_cls = nn.Sequential(*cls_branch)

        cls_branch_shape = []
        for _ in range(self.num_reg_fcs):
            cls_branch_shape.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch_shape.append(nn.LayerNorm(self.embed_dims))
            cls_branch_shape.append(nn.ReLU(inplace=True))
        cls_branch_shape.append(Linear(self.embed_dims, self.cls_out_channels_shape))
        fc_cls_shape = nn.Sequential(*cls_branch_shape)

        cls_branch_color = []
        for _ in range(self.num_reg_fcs):
            cls_branch_color.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch_color.append(nn.LayerNorm(self.embed_dims))
            cls_branch_color.append(nn.ReLU(inplace=True))
        cls_branch_color.append(Linear(self.embed_dims, self.cls_out_channels_color))
        fc_cls_color = nn.Sequential(*cls_branch_color)

        cls_branch_split = []
        for _ in range(self.num_reg_fcs):
            cls_branch_split.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch_split.append(nn.LayerNorm(self.embed_dims))
            cls_branch_split.append(nn.ReLU(inplace=True))
        cls_branch_split.append(Linear(self.embed_dims, self.cls_out_channels_split))
        fc_cls_split = nn.Sequential(*cls_branch_split)

        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, self.code_size))
        reg_branch = nn.Sequential(*reg_branch)

        #--------------------------------
        cls_branch_arrow = []
        for _ in range(self.num_reg_fcs):
            cls_branch_arrow.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch_arrow.append(nn.LayerNorm(self.embed_dims))
            cls_branch_arrow.append(nn.ReLU(inplace=True))
        cls_branch_arrow.append(Linear(self.embed_dims, self.cls_out_channels_arrow))
        fc_cls_arrow = nn.Sequential(*cls_branch_arrow)

        reg_branch_arrow = []
        for _ in range(self.num_reg_fcs):
            reg_branch_arrow.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch_arrow.append(nn.ReLU())
        reg_branch_arrow.append(Linear(self.embed_dims, self.code_size))
        reg_branch_arrow = nn.Sequential(*reg_branch_arrow)

        cls_branch_splitpoint = []
        for _ in range(self.num_reg_fcs):
            cls_branch_splitpoint.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch_splitpoint.append(nn.LayerNorm(self.embed_dims))
            cls_branch_splitpoint.append(nn.ReLU(inplace=True))
        cls_branch_splitpoint.append(Linear(self.embed_dims, self.cls_out_channels_splitpoint))
        fc_cls_splitpoint = nn.Sequential(*cls_branch_splitpoint)

        reg_branch_splitpoint = []
        for _ in range(self.num_reg_fcs):
            reg_branch_splitpoint.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch_splitpoint.append(nn.ReLU())
        reg_branch_splitpoint.append(Linear(self.embed_dims, self.code_size))
        reg_branch_splitpoint = nn.Sequential(*reg_branch_splitpoint)

        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

        # last reg_branch is used to generate proposal from
        # encode feature map when as_two_stage is True.
        num_pred = (self.transformer.decoder.num_layers + 1) if \
            self.as_two_stage else self.transformer.decoder.num_layers

        if self.with_box_refine:
            self.cls_branches = _get_clones(fc_cls, num_pred)
            self.cls_branches_shape = _get_clones(fc_cls_shape, num_pred)
            self.cls_branches_color = _get_clones(fc_cls_color, num_pred)
            self.cls_branches_split = _get_clones(fc_cls_split, num_pred)
            self.reg_branches = _get_clones(reg_branch, num_pred)
            #--------------------------------------------------
            self.cls_branches_arrow = _get_clones(fc_cls_arrow, num_pred)
            self.reg_branches_arrow = _get_clones(reg_branch_arrow, num_pred)
            #---------------------------------------------------
            self.cls_branches_splitpoint = _get_clones(fc_cls_splitpoint, num_pred)
            self.reg_branches_splitpoint = _get_clones(reg_branch_splitpoint, num_pred)
        else:
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(num_pred)])
            self.cls_branches_shape = nn.ModuleList(
                [fc_cls_shape for _ in range(num_pred)])
            self.cls_branches_color = nn.ModuleList(
                [fc_cls_color for _ in range(num_pred)])
            self.cls_branches_split = nn.ModuleList(
                [fc_cls_split for _ in range(num_pred)])
            self.reg_branches = nn.ModuleList(
                [reg_branch for _ in range(num_pred)])
            #------------------------------------------
            self.cls_branches_arrow = nn.ModuleList(
                [fc_cls_arrow for _ in range(num_pred)])
            self.reg_branches_arrow = nn.ModuleList(
                [reg_branch_arrow for _ in range(num_pred)])
            #------------------------------------------
            self.cls_branches_splitpoint = nn.ModuleList(
                [fc_cls_splitpoint for _ in range(num_pred)])
            self.reg_branches_splitpoint = nn.ModuleList(
                [reg_branch_splitpoint for _ in range(num_pred)])

        if not self.as_two_stage:
            if self.query_embed_type == 'all_pts':
                self.query_embedding = nn.Embedding(self.num_query,
                                                    self.embed_dims * 2)
            elif self.query_embed_type == 'instance_pts':
                self.query_embedding = None
                if self.inter_point:
                    # self.pts_embedding = nn.Embedding(self.num_pts_per_vec*self.num_vec, self.embed_dims * 2)
                    self.pts_embedding = nn.Embedding(self.num_query, self.embed_dims * 2)
                else:
                    self.pts_embedding = nn.Embedding(self.num_pts_per_vec, self.embed_dims * 2)
                self.instance_embedding = nn.Embedding(self.num_vec, self.embed_dims * 2)

        self.shared_conv = build_conv_layer(
                dict(type='Conv2d'),
                self.in_channels,
                self.embed_dims,
                kernel_size=3,
                padding=1,
                bias=False,
            )
        
    def init_weights(self):
        """Initialize weights of the DeformDETR head."""
        print('------------------- lane_head weight init----------------')
        self.transformer.init_weights()
        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.cls_branches:
                nn.init.constant_(m[-1].bias, bias_init)
        # for m in self.reg_branches:
        #     constant_init(m[-1], 0, bias=0)
        # nn.init.constant_(self.reg_branches[0][-1].bias.data[2:], 0.)
    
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
        return res[0][0]
    
    # @auto_fp16(apply_to=('mlvl_feats'))
    def forward_single(self, bev_embed, img_metas):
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
        bev_embed_whole = bev_embed #(256, 64,180)
        if self.pc_use_2d:
            bev_embed_whole = bev_embed_whole.permute(0,1,3,2)
        bev_embed = self.lane_feat_slicer(bev_embed_whole) # ->>
        bev_embed = self.shared_conv(bev_embed)
        bs, c, _,_ = bev_embed.shape
        bev_embed = bev_embed.view(bs,c,-1).permute(0,2,1).contiguous()
        dtype = bev_embed.dtype
        # import pdb;pdb.set_trace()
        if self.query_embed_type == 'all_pts':
            object_query_embeds = self.query_embedding.weight.to(dtype)
        elif self.query_embed_type == 'instance_pts':
            if self.inter_point:
                # pts_embeds = self.pts_embedding.weight.view(self.num_vec, self.num_pts_per_vec,self.embed_dims * 2)
                pts_embeds = self.pts_embedding.weight[:self.num_pts_lane].view(self.num_lane, self.num_pts_per_vec,self.embed_dims * 2)
                pts_embeds_arrow = self.pts_embedding.weight[self.num_pts_lane:self.num_pts_lane+self.num_pts_arrow].view(self.num_arrow, self.num_pts_per_vec_arrow,self.embed_dims * 2)
                pts_embeds_splitpoint = self.pts_embedding.weight[self.num_pts_lane+self.num_pts_arrow:self.num_pts_lane+self.num_pts_arrow+self.num_pts_splitpoint].view(self.num_splitpoint, self.num_pts_per_vec_splitpoint,self.embed_dims * 2)
            else:
                pts_embeds = self.pts_embedding.weight.unsqueeze(0)
            instance_embeds = self.instance_embedding.weight[:self.num_lane].unsqueeze(1)
            instance_embeds_arrow = self.instance_embedding.weight[self.num_lane:self.num_lane+self.num_arrow].unsqueeze(1)
            instance_embeds_splitpoint = self.instance_embedding.weight[self.num_lane+self.num_arrow:self.num_lane+self.num_arrow+self.num_splitpoint].unsqueeze(1)
            object_query_embeds = (pts_embeds + instance_embeds).flatten(0, 1).to(dtype)
            object_query_embeds_arrow = (pts_embeds_arrow + instance_embeds_arrow).flatten(0, 1).to(dtype)
            object_query_embeds_splitpoint = (pts_embeds_splitpoint + instance_embeds_splitpoint).flatten(0, 1).to(dtype)
            object_query_embeds = torch.cat((object_query_embeds, object_query_embeds_arrow, object_query_embeds_splitpoint), axis=0)
        bev_mask = torch.zeros((bs, self.bev_h, self.bev_w),
                                device=bev_embed.device).to(dtype)
        bev_pos = self.positional_encoding(bev_mask).to(dtype)
        bev_pos = bev_pos.view(bs,bev_pos.shape[1],-1).permute(0,2,1).contiguous()


        outputs = self.transformer(
            bev_embed,
            object_query_embeds,
            self.bev_h,
            self.bev_w,
            bev_pos=bev_pos,
            reg_branches=self.reg_branches if self.with_box_refine else None,  # noqa:E501
            cls_branches=self.cls_branches if self.as_two_stage else None,
            img_metas=img_metas,
        )

        bev_embed, hs, init_reference, inter_references = outputs
        hs = hs.permute(0, 2, 1, 3)
        outputs_classes = []
        outputs_classes_shape = []
        outputs_classes_color = []
        outputs_classes_split = []
        outputs_coords = []
        outputs_pts_coords = []

        outputs_classes_arrow = []
        outputs_coords_arrow = []
        outputs_pts_coords_arrow = []
        outputs_classes_shape_arrow = []
        outputs_classes_color_arrow = []
        outputs_classes_split_arrow = []

        outputs_classes_splitpoint = []
        outputs_coords_splitpoint = []
        outputs_pts_coords_splitpoint = []
        outputs_classes_shape_splitpoint = []
        outputs_classes_color_splitpoint = []
        outputs_classes_split_splitpoint = []

        for lvl in range(hs.shape[0]):
            if lvl == 0:
                # import pdb;pdb.set_trace()
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)

            hs_lane = hs[lvl][:,:self.num_pts_lane,...]
            hs_arrow = hs[lvl][:,self.num_pts_lane:self.num_pts_lane+self.num_pts_arrow,...]
            hs_splitpoint = hs[lvl][:,self.num_pts_lane+self.num_pts_arrow:self.num_pts_lane+self.num_pts_arrow+self.num_pts_splitpoint,...]
            # ---------------- lane type ----------------------------------
            hs_reshape_lane = hs_lane.view(bs, self.num_lane, self.num_pts_per_vec,-1).mean(2)
            outputs_class = self.cls_branches[lvl](hs_reshape_lane)
            outputs_class_shape = self.cls_branches_shape[lvl](hs_reshape_lane)
            outputs_class_color = self.cls_branches_color[lvl](hs_reshape_lane)
            outputs_class_split = self.cls_branches_split[lvl](hs_reshape_lane)
            tmp_lane = self.reg_branches[lvl](hs_lane)
            # ---------------- arrow type ----------------------------------
            hs_reshape_arrow = hs_arrow.view(bs, self.num_arrow, self.num_pts_per_vec_arrow,-1).mean(2)
            outputs_class_arrow = self.cls_branches_arrow[lvl](hs_reshape_arrow)
            tmp_arrow = self.reg_branches_arrow[lvl](hs_arrow)
            outputs_class_shape_arrow = self.cls_branches_shape[lvl](hs_reshape_arrow)
            outputs_class_color_arrow = self.cls_branches_color[lvl](hs_reshape_arrow)
            outputs_class_split_arrow = self.cls_branches_split[lvl](hs_reshape_arrow)
            # ---------------- splitpoint type ----------------------------------
            hs_reshape_splitpoint = hs_splitpoint.view(bs, self.num_splitpoint, self.num_pts_per_vec_splitpoint,-1).mean(2)
            outputs_class_splitpoint = self.cls_branches_splitpoint[lvl](hs_reshape_splitpoint)
            tmp_splitpoint = self.reg_branches_splitpoint[lvl](hs_splitpoint)
            outputs_class_shape_splitpoint = self.cls_branches_shape[lvl](hs_reshape_splitpoint)
            outputs_class_color_splitpoint = self.cls_branches_color[lvl](hs_reshape_splitpoint)
            outputs_class_split_splitpoint = self.cls_branches_split[lvl](hs_reshape_splitpoint)
            # --------------------------------------------------------------

            # TODO: check the shape of reference
            assert reference.shape[-1] == 2
            tmp_lane[..., 0:2] += reference[:,:self.num_pts_lane, 0:2]
            tmp_lane = tmp_lane.sigmoid() # cx,cy,w,h

            tmp_arrow[..., 0:2] += reference[:,self.num_pts_lane:self.num_pts_lane+self.num_pts_arrow, 0:2]
            tmp_arrow = tmp_arrow.sigmoid() # cx,cy,w,h

            tmp_splitpoint[..., 0:2] += reference[:,self.num_pts_lane+self.num_pts_arrow:self.num_pts_lane+self.num_pts_arrow+self.num_pts_splitpoint, 0:2]
            tmp_splitpoint = tmp_splitpoint.sigmoid() # cx,cy,w,h

            outputs_coord, outputs_pts_coord = self.transform_box(tmp_lane, self.num_lane, self.num_pts_per_vec)
            outputs_coord_arrow, outputs_pts_coord_arrow = self.transform_box(tmp_arrow, self.num_arrow, self.num_pts_per_vec_arrow)
            outputs_coord_splitpoint, outputs_pts_coord_splitpoint = self.transform_box(tmp_splitpoint, self.num_splitpoint, self.num_pts_per_vec_splitpoint)
            # --------------------------------------------------------------

            outputs_classes.append(outputs_class)
            outputs_classes_shape.append(outputs_class_shape)
            outputs_classes_color.append(outputs_class_color)
            outputs_classes_split.append(outputs_class_split)
            outputs_coords.append(outputs_coord)
            outputs_pts_coords.append(outputs_pts_coord)

            outputs_classes_arrow.append(outputs_class_arrow)
            outputs_classes_shape_arrow.append(outputs_class_shape_arrow)
            outputs_classes_color_arrow.append(outputs_class_color_arrow)
            outputs_classes_split_arrow.append(outputs_class_split_arrow)
            outputs_coords_arrow.append(outputs_coord_arrow)
            outputs_pts_coords_arrow.append(outputs_pts_coord_arrow)

            outputs_classes_splitpoint.append(outputs_class_splitpoint)
            outputs_classes_shape_splitpoint.append(outputs_class_shape_splitpoint)
            outputs_classes_color_splitpoint.append(outputs_class_color_splitpoint)
            outputs_classes_split_splitpoint.append(outputs_class_split_splitpoint)
            outputs_coords_splitpoint.append(outputs_coord_splitpoint)
            outputs_pts_coords_splitpoint.append(outputs_pts_coord_splitpoint)

        outputs_classes = torch.stack(outputs_classes)
        outputs_classes_shape = torch.stack(outputs_classes_shape)
        outputs_classes_color = torch.stack(outputs_classes_color)
        outputs_classes_split = torch.stack(outputs_classes_split)
        outputs_coords = torch.stack(outputs_coords)
        outputs_pts_coords = torch.stack(outputs_pts_coords)

        outputs_classes_arrow = torch.stack(outputs_classes_arrow)
        outputs_coords_arrow = torch.stack(outputs_coords_arrow)
        outputs_pts_coords_arrow = torch.stack(outputs_pts_coords_arrow)
        outputs_classes_shape_arrow = torch.stack(outputs_classes_shape_arrow)
        outputs_classes_color_arrow = torch.stack(outputs_classes_color_arrow)
        outputs_classes_split_arrow = torch.stack(outputs_classes_split_arrow)

        outputs_classes_splitpoint = torch.stack(outputs_classes_splitpoint)
        outputs_coords_splitpoint = torch.stack(outputs_coords_splitpoint)
        outputs_pts_coords_splitpoint = torch.stack(outputs_pts_coords_splitpoint)
        outputs_classes_shape_splitpoint = torch.stack(outputs_classes_shape_splitpoint)
        outputs_classes_color_splitpoint = torch.stack(outputs_classes_color_splitpoint)
        outputs_classes_split_splitpoint = torch.stack(outputs_classes_split_splitpoint)

        outs = {}
        outs_lanes = {
            'bev_embed': bev_embed,
            'all_cls_scores': outputs_classes,
            'all_cls_scores_shape': outputs_classes_shape,
            'all_cls_scores_color': outputs_classes_color,
            'all_cls_scores_split': outputs_classes_split,
            'all_bbox_preds': outputs_coords,
            'all_pts_preds': outputs_pts_coords,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'enc_pts_preds': None
        }

        outs_arrow = {
            'all_cls_scores': outputs_classes_arrow,
            'all_cls_scores_shape': outputs_classes_shape_arrow,
            'all_cls_scores_color': outputs_classes_color_arrow,
            'all_cls_scores_split': outputs_classes_split_arrow,
            'all_bbox_preds': outputs_coords_arrow,
            'all_pts_preds': outputs_pts_coords_arrow,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'enc_pts_preds': None
        }

        outs_splitpoint = {
            'all_cls_scores': outputs_classes_splitpoint,
            'all_cls_scores_shape': outputs_classes_shape_splitpoint,
            'all_cls_scores_color': outputs_classes_color_splitpoint,
            'all_cls_scores_split': outputs_classes_split_splitpoint,
            'all_bbox_preds': outputs_coords_splitpoint,
            'all_pts_preds': outputs_pts_coords_splitpoint,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'enc_pts_preds': None
        }

        outs['lane'] = outs_lanes
        outs['arrow'] = outs_arrow
        outs['splitpoint'] = outs_splitpoint
        return [outs]

    def export_onnx(self, bev_embed):
        """Forward function.
        Args:
            bev_embed (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
            only_bev: only compute BEV features with encoder. 
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        bev_embed_whole = bev_embed #(256, 64,180)
        if self.pc_use_2d:
            bev_embed_whole = bev_embed_whole.permute(0,1,3,2)
        bev_embed = self.lane_feat_slicer(bev_embed_whole) # ->>
        bev_embed = self.shared_conv(bev_embed)
        bs, c, _,_ = bev_embed.shape
        bev_embed = bev_embed.view(bs,c,-1).permute(0,2,1).contiguous()
        dtype = bev_embed.dtype
        # import pdb;pdb.set_trace()
        if self.query_embed_type == 'all_pts':
            object_query_embeds = self.query_embedding.weight.to(dtype)
        elif self.query_embed_type == 'instance_pts':
            if self.inter_point:
                # pts_embeds = self.pts_embedding.weight.view(self.num_vec, self.num_pts_per_vec,self.embed_dims * 2)
                pts_embeds = self.pts_embedding.weight[:self.num_pts_lane].view(self.num_lane, self.num_pts_per_vec,self.embed_dims * 2)
                pts_embeds_arrow = self.pts_embedding.weight[self.num_pts_lane:self.num_pts_lane+self.num_pts_arrow].view(self.num_arrow, self.num_pts_per_vec_arrow,self.embed_dims * 2)
                pts_embeds_splitpoint = self.pts_embedding.weight[self.num_pts_lane+self.num_pts_arrow:self.num_pts_lane+self.num_pts_arrow+self.num_pts_splitpoint].view(self.num_splitpoint, self.num_pts_per_vec_splitpoint,self.embed_dims * 2)
            else:
                pts_embeds = self.pts_embedding.weight.unsqueeze(0)
            instance_embeds = self.instance_embedding.weight[:self.num_lane].unsqueeze(1)
            instance_embeds_arrow = self.instance_embedding.weight[self.num_lane:self.num_lane+self.num_arrow].unsqueeze(1)
            instance_embeds_splitpoint = self.instance_embedding.weight[self.num_lane+self.num_arrow:self.num_lane+self.num_arrow+self.num_splitpoint].unsqueeze(1)
            object_query_embeds = (pts_embeds + instance_embeds).flatten(0, 1).to(dtype)
            object_query_embeds_arrow = (pts_embeds_arrow + instance_embeds_arrow).flatten(0, 1).to(dtype)
            object_query_embeds_splitpoint = (pts_embeds_splitpoint + instance_embeds_splitpoint).flatten(0, 1).to(dtype)
            object_query_embeds = torch.cat((object_query_embeds, object_query_embeds_arrow, object_query_embeds_splitpoint), axis=0)
        bev_mask = torch.zeros((bs, self.bev_h, self.bev_w),
                                device=bev_embed.device).to(dtype)
        bev_pos = self.positional_encoding(bev_mask).to(dtype)
        bev_pos = bev_pos.view(bs,bev_pos.shape[1],-1).permute(0,2,1).contiguous()


        outputs = self.transformer(
            bev_embed,
            object_query_embeds,
            self.bev_h,
            self.bev_w,
            bev_pos=bev_pos,
            reg_branches=self.reg_branches if self.with_box_refine else None,  # noqa:E501
            cls_branches=self.cls_branches if self.as_two_stage else None,
            img_metas=img_metas,
        )

        bev_embed, hs, init_reference, inter_references = outputs
        hs = hs.permute(0, 2, 1, 3)
        lvl = 2
        reference = inter_references[lvl - 1]
        reference = inverse_sigmoid(reference)
        
        #---------------------------------------------------------------------
        hs_lane = hs[lvl][:,:self.num_pts_lane,...]
        hs_arrow = hs[lvl][:,self.num_pts_lane:self.num_pts_lane+self.num_pts_arrow,...]
        hs_splitpoint = hs[lvl][:,self.num_pts_lane+self.num_pts_arrow:self.num_pts_lane+self.num_pts_arrow+self.num_pts_splitpoint,...]
        # ---------------- lane type ----------------------------------
        hs_reshape_lane = hs_lane.view(bs, self.num_lane, self.num_pts_per_vec,-1).mean(2)
        outputs_class = self.cls_branches[lvl](hs_reshape_lane)
        outputs_class_shape = self.cls_branches_shape[lvl](hs_reshape_lane)
        outputs_class_color = self.cls_branches_color[lvl](hs_reshape_lane)
        outputs_class_split = self.cls_branches_split[lvl](hs_reshape_lane)
        tmp_lane = self.reg_branches[lvl](hs_lane)
        tmp_lane[..., 0:2] += reference[:,:self.num_pts_lane, 0:2]
        tmp_lane = tmp_lane.sigmoid() # cx,cy,w,h
        outputs_coord, outputs_pts_coord = self.transform_box(tmp_lane, self.num_lane, self.num_pts_per_vec)

        # ---------------- arrow type ----------------------------------
        hs_reshape_arrow = hs_arrow.view(bs, self.num_arrow, self.num_pts_per_vec_arrow,-1).mean(2)
        outputs_class_arrow = self.cls_branches_arrow[lvl](hs_reshape_arrow)
        tmp_arrow = self.reg_branches_arrow[lvl](hs_arrow)
        tmp_arrow[..., 0:2] += reference[:,self.num_pts_lane:self.num_pts_lane+self.num_pts_arrow, 0:2]
        tmp_arrow = tmp_arrow.sigmoid() # cx,cy,w,h
        outputs_coord_arrow, outputs_pts_coord_arrow = self.transform_box(tmp_arrow, self.num_arrow, self.num_pts_per_vec_arrow)

        # ---------------- splitpoint type ----------------------------------
        hs_reshape_splitpoint = hs_splitpoint.view(bs, self.num_splitpoint, self.num_pts_per_vec_splitpoint,-1).mean(2)
        outputs_class_splitpoint = self.cls_branches_splitpoint[lvl](hs_reshape_splitpoint)
        tmp_splitpoint = self.reg_branches_splitpoint[lvl](hs_splitpoint)
        tmp_splitpoint[..., 0:2] += reference[:,self.num_pts_lane+self.num_pts_arrow:self.num_pts_lane+self.num_pts_arrow+self.num_pts_splitpoint, 0:2]
        tmp_splitpoint = tmp_splitpoint.sigmoid() # cx,cy,w,h
        outputs_coord_splitpoint, outputs_pts_coord_splitpoint = self.transform_box(tmp_splitpoint, self.num_splitpoint, self.num_pts_per_vec_splitpoint)
        
        #---------------------------------------------------------------------
        outputs_class = outputs_class.unsqueeze(0)
        outputs_class_shape = outputs_class_shape.unsqueeze(0)
        outputs_class_color = outputs_class_color.unsqueeze(0)
        outputs_class_split = outputs_class_split.unsqueeze(0)
        outputs_coord = outputs_coord.unsqueeze(0)
        outputs_pts_coord = outputs_pts_coord.unsqueeze(0)

        outputs_class_arrow = outputs_class_arrow.unsqueeze(0)
        outputs_pts_coord_arrow = outputs_pts_coord_arrow.unsqueeze(0)

        outputs_class_splitpoint = outputs_class_splitpoint.unsqueeze(0)
        outputs_pts_coord_splitpoint = outputs_pts_coord_splitpoint.unsqueeze(0)
        outs = {
            'all_cls_scores': outputs_class,
            'all_cls_scores_shape': outputs_class_shape,
            'all_cls_scores_color': outputs_class_color,
            'all_cls_scores_split': outputs_class_split,
            'all_bbox_preds': outputs_coord,
            'all_pts_preds': outputs_pts_coord,
            'all_cls_scores_arrow': outputs_class_arrow,
            'all_pts_preds_arrow': outputs_pts_coord_arrow,
            'all_cls_scores_splitpoint': outputs_class_splitpoint,
            'all_pts_preds_splitpoint': outputs_pts_coord_splitpoint,
        }

        return outs
       
    def transform_box(self, pts, num_vec, num_pts_per_vec, y_first=False):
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
        pts_reshape = pts.view(pts.shape[0], num_vec,
                                num_pts_per_vec,-1)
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
                           gt_labels_shape,gt_labels_color,
                           gt_labels_split,
                           gt_bboxes,
                           gt_shifts_pts,
                           task='lane',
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
        num_bboxes = bbox_pred.size(0)
        if task == 'lane':
            num_classes = self.num_classes
        elif task == 'arrow':
            num_classes = self.num_classes_arrow
        elif task == 'splitpoint':
            num_classes = self.num_classes_splitpoint
        
        if len(gt_labels) ==0:
            labels = gt_bboxes.new_full((num_bboxes,), num_classes,dtype=torch.long)
            label_weights = gt_bboxes.new_zeros(num_bboxes)
            labels_shape = gt_bboxes.new_full((num_bboxes,),
                                    self.num_classes_shape,
                                    dtype=torch.long)
            label_weights_shape = gt_bboxes.new_zeros(num_bboxes)

            labels_color = gt_bboxes.new_full((num_bboxes,),
                                    self.num_classes_color,
                                    dtype=torch.long)
            label_weights_color = gt_bboxes.new_zeros(num_bboxes)

            labels_split = gt_bboxes.new_full((num_bboxes,),
                                    self.num_classes_split,
                                    dtype=torch.long)
            label_weights_split = gt_bboxes.new_zeros(num_bboxes)

            gt_c = gt_bboxes.shape[-1]
            bbox_targets = torch.zeros_like(bbox_pred)[..., :gt_c]
            bbox_weights = torch.zeros_like(bbox_pred)

            assigned_shift = gt_labels
            pts_targets = gt_bboxes.new_zeros((pts_pred.size(0),
                            pts_pred.size(1), pts_pred.size(2)))
            pts_weights = torch.zeros_like(pts_targets)
            pos_inds = gt_bboxes.new_zeros((0,),dtype=torch.long)
            neg_inds = gt_bboxes.new_zeros((0,),dtype=torch.long)
            return (labels, label_weights, 
                    labels_shape, label_weights_shape,
                    labels_color, label_weights_color,
                    labels_split, label_weights_split,
                    bbox_targets, bbox_weights,
                    pts_targets, pts_weights,
                    pos_inds, neg_inds)

        # import pdb;pdb.set_trace()
        
        # assigner and sampler
        gt_c = gt_bboxes.shape[-1]
        # import pdb;pdb.set_trace()
        assign_result, order_index = self.assigner.assign(bbox_pred, cls_score, pts_pred,
                                             gt_bboxes, gt_labels, gt_shifts_pts,
                                             gt_bboxes_ignore)
        gt_instances, pred_instances = InstanceData(
            bboxes_3d=gt_bboxes), InstanceData(priors=bbox_pred)
        sampling_result = self.sampler.sample(assign_result, pred_instances,
                                              gt_instances)
        # sampling_result = self.sampler.sample(assign_result, bbox_pred,
        #                                       gt_bboxes)
        # pts_sampling_result = self.sampler.sample(assign_result, pts_pred,
        #                                       gt_pts)

        
        # import pdb;pdb.set_trace()
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds
        # ign_inds = sampling_result.ign_inds

        # label targets
        labels = gt_bboxes.new_full((num_bboxes,),
                                    num_classes,
                                    dtype=torch.long)
        labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_ones(num_bboxes)
        #### set ignore & negative
        atrr_ignore = (labels == -2)
        labels[labels == -1 | atrr_ignore] = num_classes
        # label_weights[ign_inds] = 0
        label_weights[labels==-1 | atrr_ignore] = 0

        
        # label shape targets
        labels_shape = gt_bboxes.new_full((num_bboxes,),
                                    self.num_classes_shape,
                                    dtype=torch.long)
        labels_shape[pos_inds] = gt_labels_shape[sampling_result.pos_assigned_gt_inds]
        label_weights_shape = gt_bboxes.new_ones(num_bboxes)
        #### set ignore & negative
        atrr_ignore = (labels_shape == -2)
        labels_shape[labels_shape == -1 | atrr_ignore] = self.num_classes_shape
        # label_weights[ign_inds] = 0
        label_weights_shape[labels_shape ==-1 | atrr_ignore] = 0
        


        # label color targets
        labels_color = gt_bboxes.new_full((num_bboxes,),
                                    self.num_classes_color,
                                    dtype=torch.long)
        labels_color[pos_inds] = gt_labels_color[sampling_result.pos_assigned_gt_inds]
        label_weights_color = gt_bboxes.new_ones(num_bboxes)
        #### set ignore & negative
        atrr_ignore = (labels_color == -2)
        labels_color[labels_color == -1 | atrr_ignore] = self.num_classes_color
        # label_weights[ign_inds] = 0
        label_weights_color[labels_color ==-1 | atrr_ignore] = 0

        ## label split targets
        labels_split = gt_bboxes.new_full((num_bboxes,),
                                    self.num_classes_split,
                                    dtype=torch.long)
        labels_split[pos_inds] = gt_labels_color[sampling_result.pos_assigned_gt_inds]
        label_weights_split = gt_bboxes.new_ones(num_bboxes)
        #### set ignore & negative
        atrr_ignore = (labels_split == -2)
        labels_split[labels_split == -1 | atrr_ignore] = self.num_classes_split
        # label_weights[ign_inds] = 0
        label_weights_split[labels_split ==-1 | atrr_ignore] = 0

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

        if task !='lane':
            label_weights_shape[:] = 0
            label_weights_color[:] = 0
            label_weights_split[:] = 0
            bbox_weights[:] = 0
        # DETR
        bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
        pts_targets[pos_inds] = gt_shifts_pts[sampling_result.pos_assigned_gt_inds,assigned_shift,:,:self.code_size]
        return (labels, label_weights, 
                labels_shape, label_weights_shape,
                labels_color, label_weights_color,
                labels_split, label_weights_split,
                bbox_targets, bbox_weights,
                pts_targets, pts_weights,
                pos_inds, neg_inds)

    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    pts_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_labels_list_shape, gt_labels_list_color,
                    gt_labels_list_split,
                    gt_shifts_pts_list,
                    task_list,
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
        task_list = [
            task_list for _ in range(num_imgs)
        ]

        (labels_list, label_weights_list,
         labels_shape_list, label_shape_weights_list,
         labels_color_list, label_color_weights_list,
         labels_split_list, label_split_weights_list,
         bbox_targets_list,bbox_weights_list, 
         pts_targets_list, pts_weights_list,
         pos_inds_list, neg_inds_list) = multi_apply(
            self._get_target_single, cls_scores_list, bbox_preds_list,pts_preds_list,
            gt_labels_list, 
            gt_labels_list_shape, gt_labels_list_color,
            gt_labels_list_split,
            gt_bboxes_list, gt_shifts_pts_list, task_list, gt_bboxes_ignore_list)
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, 
                labels_shape_list, label_shape_weights_list,
                labels_color_list, label_color_weights_list,
                labels_split_list, label_split_weights_list,
                bbox_targets_list,
                bbox_weights_list, pts_targets_list, pts_weights_list,
                num_total_pos, num_total_neg)

    def loss_by_feat_single(self,
                    cls_scores,
                    cls_scores_shape, cls_scores_color,
                    cls_scores_split,
                    bbox_preds,
                    pts_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_labels_shape_list,gt_labels_color_list,
                    gt_labels_split_list,
                    gt_shifts_pts_list,
                    task_list,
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
                                           gt_bboxes_list, gt_labels_list,
                                           gt_labels_shape_list,gt_labels_color_list,
                                           gt_labels_split_list,
                                           gt_shifts_pts_list,
                                           task_list,
                                           gt_bboxes_ignore_list)
        (labels_list, label_weights_list,
         labels_shape_list, label_weights_list_shape,
         labels_color_list, label_weights_list_color,
         labels_split_list, label_weights_list_split,
         bbox_targets_list, bbox_weights_list,
         pts_targets_list, pts_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        # import pdb;pdb.set_trace()
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        labels_shape = torch.cat(labels_shape_list, 0)
        label_weights_shape = torch.cat(label_weights_list_shape, 0)
        labels_color = torch.cat(labels_color_list, 0)
        label_weights_color = torch.cat(label_weights_list_color, 0)
        labels_split = torch.cat(labels_split_list, 0)
        label_weights_split = torch.cat(label_weights_list_split, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)
        pts_targets = torch.cat(pts_targets_list, 0)
        pts_weights = torch.cat(pts_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, cls_scores.shape[-1])
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # classification shape loss
        
        cls_scores_shape = cls_scores_shape.reshape(-1, cls_scores_shape.shape[-1])
        loss_cls_shape = self.loss_cls_shape(
            cls_scores_shape, labels_shape, label_weights_shape, avg_factor=cls_avg_factor)
        
        # classification color loss
        cls_scores_color = cls_scores_color.reshape(-1, cls_scores_color.shape[-1])
        labels_color = torch.clamp(labels_color, max=self.num_classes_color)
        loss_cls_color = self.loss_cls_color(
            cls_scores_color, labels_color, label_weights_color, avg_factor=cls_avg_factor)

        # classification split loss
        cls_scores_split = cls_scores_split.reshape(-1, cls_scores_split.shape[-1])
        labels_split = torch.clamp(labels_split, max=self.num_classes_split)
        loss_cls_split = self.loss_cls_split(
            cls_scores_split, labels_split, label_weights_split, avg_factor=cls_avg_factor)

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
            avg_factor=num_total_pos)
        dir_weights = pts_weights[:, :-self.dir_interval,0]
        denormed_pts_preds = denormalize_2d_pts(pts_preds, self.pc_range)
        denormed_pts_preds_dir = denormed_pts_preds[:,self.dir_interval:,:] - denormed_pts_preds[:,:-self.dir_interval,:]
        pts_targets_dir = pts_targets[:, self.dir_interval:,:] - pts_targets[:,:-self.dir_interval,:]
        # dir_weights = pts_weights[:, indice,:-1,0]
        if task_list[0] != 'lane':
            dir_weights[:] = 0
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

        # if digit_version(TORCH_VERSION) >= digit_version('1.8'):
        loss_cls = torch.nan_to_num(loss_cls)
        loss_cls_shape = torch.nan_to_num(loss_cls_shape)
        loss_cls_color = torch.nan_to_num(loss_cls_color)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_iou = torch.nan_to_num(loss_iou)
        loss_pts = torch.nan_to_num(loss_pts)
        loss_dir = torch.nan_to_num(loss_dir)
        return loss_cls, loss_cls_shape, loss_cls_color, loss_cls_split, loss_bbox, loss_iou, loss_pts, loss_dir

    def loss_by_feat(self, preds_dicts, batch_gt_instances_3d, task, loss_dict):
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
        # gt_bboxes_list = [gt_instances_3d.bboxes for gt_instances_3d in batch_gt_instances_3d]
        # gt_labels_list = [gt_instances_3d.det_labels for gt_instances_3d in batch_gt_instances_3d]
        gt_bboxes_list = [gt_instances_lane.lanes_3d for gt_instances_lane in batch_gt_instances_3d]
        gt_labels_list = [gt_instances_lane.lanes_type for gt_instances_lane in batch_gt_instances_3d]
        gt_labels_shape_list = [gt_instances_lane.lanes_shape for gt_instances_lane in batch_gt_instances_3d]
        gt_labels_color_list = [gt_instances_lane.lanes_color for gt_instances_lane in batch_gt_instances_3d]
        gt_labels_split_list = [gt_instances_lane.lanes_split for gt_instances_lane in batch_gt_instances_3d]
        
        gt_vecs_list = copy.deepcopy(gt_bboxes_list)
        # import pdb;pdb.set_trace()
        all_cls_scores = preds_dicts['all_cls_scores']
        all_cls_scores_shape = preds_dicts['all_cls_scores_shape']
        all_cls_scores_color = preds_dicts['all_cls_scores_color']
        all_cls_scores_split = preds_dicts['all_cls_scores_split']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_pts_preds  = preds_dicts['all_pts_preds']
        enc_cls_scores = preds_dicts['enc_cls_scores']
        enc_bbox_preds = preds_dicts['enc_bbox_preds']
        enc_pts_preds  = preds_dicts['enc_pts_preds']

        num_dec_layers = len(all_cls_scores)
        # device = gt_labels_list[0].device
        device = all_cls_scores[0].device

        gt_bboxes_list = []
        if task == 'lane':
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) == 0:
                    gt_bboxes_list.append(torch.zeros((0,4), dtype=torch.float32).to(device))
                else:
                    gt_bboxes_list.append(gt_bboxes.bbox.to(device)) #(num_box,4)
            # gt_pts_list = [
            #     gt_bboxes.fixed_num_sampled_points.to(device) for gt_bboxes in gt_vecs_list]
            
            if self.gt_shift_pts_pattern == 'v0':
                gt_shifts_pts_list = [
                    gt_bboxes.shift_fixed_num_sampled_points.to(device) for gt_bboxes in gt_vecs_list]
            elif self.gt_shift_pts_pattern == 'v1':
                gt_shifts_pts_list = [
                    gt_bboxes.shift_fixed_num_sampled_points_v1.to(device) for gt_bboxes in gt_vecs_list]
            elif self.gt_shift_pts_pattern == 'v2':
                # gt_shifts_pts_list = [
                #     gt_bboxes.shift_fixed_num_sampled_points_v2.to(device) for gt_bboxes in gt_vecs_list]
                gt_shifts_pts_list = []
                for gt_bboxes in gt_vecs_list:
                    if len(gt_bboxes) ==0:
                        # gt_shifts_pts_list.append(all_cls_scores[0].new_zeros((0,19,20,3), dtype=torch.float32))
                        gt_shifts_pts_list.append(torch.zeros((0,19,20,3), dtype=torch.float32).to(device))
                    else:
                        gt_shifts_pts_list.append(gt_bboxes.shift_fixed_num_sampled_points_v2.to(device))
            elif self.gt_shift_pts_pattern == 'v3':
                gt_shifts_pts_list = [
                    gt_bboxes.shift_fixed_num_sampled_points_v3.to(device) for gt_bboxes in gt_vecs_list]
            elif self.gt_shift_pts_pattern == 'v4':
                gt_shifts_pts_list = [
                    gt_bboxes.shift_fixed_num_sampled_points_v4.to(device) for gt_bboxes in gt_vecs_list]
            else:
                raise NotImplementedError
        elif task == 'arrow':
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) == 0:
                    gt_bboxes_list.append(torch.zeros((0,4), dtype=torch.float32).to(device))
                else:
                    gt_bboxes_ = torch.stack((gt_bboxes[:,0,:2],gt_bboxes[:,2,:2]),axis=1)
                    gt_bboxes_ = gt_bboxes_.view(gt_bboxes_.shape[0], -1)
                    gt_bboxes_list.append(gt_bboxes_.to(device)) #(num_box,4,2) -> (num_box,4)
            
                gt_shifts_pts_list = []
                for gt_bboxes in gt_vecs_list:
                    if len(gt_bboxes) ==0:
                        gt_shifts_pts_list.append(all_cls_scores[0].new_zeros((0,1,4,3), dtype=torch.float32))
                    else:
                        gt_shifts_pts_list.append(gt_bboxes.unsqueeze(1).to(device))#(num_box,4,3) -》(num_box,1,4,3)
        elif task == 'splitpoint':
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) == 0:
                    gt_bboxes_list.append(torch.zeros((0,4), dtype=torch.float32).to(device))
                else:
                    gt_bboxes_ = torch.cat((gt_bboxes[:,0,:], gt_bboxes.new_zeros((gt_bboxes.shape[0],1))),axis=1)
                    # gt_bboxes_ = gt_bboxes_.view(gt_bboxes_.shape[0], -1)
                    gt_bboxes_list.append(gt_bboxes_.to(device)) #(num_box,1,3) -> (num_box,4)
            
                gt_shifts_pts_list = []
                for gt_bboxes in gt_vecs_list:
                    if len(gt_bboxes) ==0:
                        gt_shifts_pts_list.append(all_cls_scores[0].new_zeros((0,1,1,3), dtype=torch.float32))
                    else:
                        gt_shifts_pts_list.append(gt_bboxes.unsqueeze(1).to(device))#(num_box,1,3) ->(num_box,1,1,3)
        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        all_gt_labels_shape_list = [gt_labels_shape_list for _ in range(num_dec_layers)]
        all_gt_labels_color_list = [gt_labels_color_list for _ in range(num_dec_layers)]
        all_gt_labels_split_list = [gt_labels_split_list for _ in range(num_dec_layers)]
        # all_gt_pts_list = [gt_pts_list for _ in range(num_dec_layers)]
        all_gt_shifts_pts_list = [gt_shifts_pts_list for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [
            gt_bboxes_ignore for _ in range(num_dec_layers)
        ]
        all_task_list = [
            task for _ in range(num_dec_layers)
        ]
        # import pdb;pdb.set_trace()
        losses_cls, losses_cls_shape, losses_cls_color, losses_cls_split, losses_bbox, losses_iou, losses_pts, losses_dir = multi_apply(
            self.loss_by_feat_single, all_cls_scores, all_cls_scores_shape, all_cls_scores_color, 
            all_cls_scores_split,
            all_bbox_preds,all_pts_preds,
            all_gt_bboxes_list, all_gt_labels_list,
            all_gt_labels_shape_list, all_gt_labels_color_list,
            all_gt_labels_split_list,
            all_gt_shifts_pts_list,
            all_task_list,
            all_gt_bboxes_ignore_list)

        # loss_dict = dict()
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
        loss_dict[f'loss_cls_{task}'] = losses_cls[-1]
        loss_dict[f'loss_pts_{task}'] = losses_pts[-1]
        # if task == 'lane':
        loss_dict[f'loss_cls_shape_{task}'] = losses_cls_shape[-1]
        loss_dict[f'loss_cls_color_{task}'] = losses_cls_color[-1]
        loss_dict[f'loss_cls_split_{task}'] = losses_cls_split[-1]
        loss_dict[f'loss_bbox_{task}'] = losses_bbox[-1]
        loss_dict[f'loss_iou_{task}'] = losses_iou[-1]
        loss_dict[f'loss_dir_{task}'] = losses_dir[-1]
        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_cls_shape_i, loss_cls_color_i, loss_cls_split_i, loss_bbox_i, loss_iou_i, loss_pts_i, loss_dir_i in zip(losses_cls[:-1],
                                           losses_cls_shape[:-1], losses_cls_color[:-1],
                                           losses_cls_split[:-1],
                                           losses_bbox[:-1],
                                           losses_iou[:-1],
                                           losses_pts[:-1],
                                           losses_dir[:-1]):
            
            loss_dict[f'd{num_dec_layer}.loss_cls_{task}'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_pts_{task}'] = loss_pts_i
            # if task == 'lane':
            loss_dict[f'd{num_dec_layer}.loss_cls_shape_{task}'] = loss_cls_shape_i
            loss_dict[f'd{num_dec_layer}.loss_cls_color_{task}'] = loss_cls_color_i
            loss_dict[f'd{num_dec_layer}.loss_cls_split_{task}'] = loss_cls_split_i
            loss_dict[f'd{num_dec_layer}.loss_bbox_{task}'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_iou_{task}'] = loss_iou_i
            loss_dict[f'd{num_dec_layer}.loss_dir_{task}'] = loss_dir_i
            num_dec_layer += 1
        return loss_dict

    def predict_by_feat(self, preds_dicts, img_metas, rescale=False):
        """Generate bboxes from bbox head predictions.
        Args:
            preds_dicts (tuple[list[dict]]): Prediction results.
            img_metas (list[dict]): Point cloud and image's meta info.
        Returns:
            list[dict]: Decoded bbox, scores and labels after nms.
        """
        # bboxes: xmin, ymin, xmax, ymax
        rets_dict = {}
        # for layer_id, preds_dict in enumerate(preds_dicts):
        for task, predicts in preds_dicts.items():
            rets = []
            preds_dicts = self.bbox_coder.decode(predicts, task)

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
                scores_lane_shape = preds['scores_lane_shape']
                labels_lane_shape = preds['labels_lane_shape']
                scores_lane_color = preds['scores_lane_color']
                labels_lane_color = preds['labels_lane_color']
                scores_lane_split = preds['scores_lane_split']
                labels_lane_split = preds['labels_lane_split']
                pts = preds['pts']
                # ret = dict(
                #     bboxes=bboxes,
                #     scores=scores,
                #     labels=labels,
                #     pts=pts
                # )
                temp_instances = InstanceData()
                # temp_instances.bboxes_3d = metas[0]['box_type_3d'](
                #     ret['bboxes'], box_dim=ret['bboxes'].shape[-1])
                temp_instances.pts_3d = pts
                temp_instances.bboxes_3d = bboxes
                temp_instances.scores_3d = scores
                temp_instances.labels_3d = labels
                temp_instances.scores_lane_shape = scores_lane_shape
                temp_instances.labels_lane_shape = labels_lane_shape
                temp_instances.scores_lane_color = scores_lane_color
                temp_instances.labels_lane_color = labels_lane_color
                temp_instances.scores_lane_split = scores_lane_split
                temp_instances.labels_lane_split = labels_lane_split

                ret_layer.append(temp_instances)
            rets_dict[task] = ret_layer
        return rets_dict
    
    def predict(self, batch_feats, batch_input_metas):
        preds_dicts = self(batch_feats, batch_input_metas)
        res = self.predict_by_feat(preds_dicts, batch_input_metas)
        return res
    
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
        batch_gt_instances_arrow = []
        batch_gt_instances_splitpoint = []
        for data_sample in batch_data_samples:
            batch_input_metas.append(data_sample.metainfo)
            batch_gt_instances_3d.append(data_sample.gt_instances_lane)
            batch_gt_instances_arrow.append(data_sample.gt_instances_lane_arrow)
            batch_gt_instances_splitpoint.append(data_sample.gt_instances_lane_splitpoint)

        batch_gt_instances = dict()
        batch_gt_instances['lane'] = batch_gt_instances_3d
        batch_gt_instances['arrow'] = batch_gt_instances_arrow
        batch_gt_instances['splitpoint'] = batch_gt_instances_splitpoint
        preds_dicts = self(batch_feats, batch_input_metas)
        loss= {}
        for key, value in preds_dicts.items():
            loss = self.loss_by_feat(value, batch_gt_instances[key], key, loss)
        return loss