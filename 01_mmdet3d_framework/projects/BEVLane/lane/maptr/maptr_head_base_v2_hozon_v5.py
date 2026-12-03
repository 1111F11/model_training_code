'''
Description: From V4, Add category for each point of lane
version: V5.0
Author: lengjing
Date: 2023-11-07 16:39:41
LastEditors: lengjing
LastEditTime: 2023-11-15 09:48:26
FilePath: /dl_framework_bevfusion/projects/BEVLane/lane/maptr/maptr_head_base_v2_hozon_v5.py
'''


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
class MapTRHeadBaseV2HozonV5(DETRHeadBase):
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
                 num_vec_dict=dict(),
                 num_pts_per_vec_dict=dict(),
                 num_pts_per_gt_vec_dict=dict(),
                 num_classes_dict=dict(),
                 query_embed_type='all_pts',
                 transform_method='minmax',
                 gt_shift_pts_pattern='v0',
                 dir_interval=1,
                 attr_head=dict(),
                 attr_head_polygon=dict(),
                 attr_head_point=dict(),
                 attr_head_edge=dict(),
                 loss_attr=dict(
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

        self.bbox_coder = TASK_UTILS.build(bbox_coder)
        self.pc_range = self.bbox_coder.pc_range
        self.num_cls_fcs = num_cls_fcs - 1
        self.query_embed_type = query_embed_type
        num_vec = num_vec_dict['line']
        num_vec_polygon = num_vec_dict['polygon']
        num_vec_splitpoint = num_vec_dict['point']
        num_vec_roadedge = num_vec_dict['edge']
        
        self.num_vec = num_vec + num_vec_polygon + num_vec_splitpoint + num_vec_roadedge
        self.num_polygon = num_vec_polygon
        self.num_lane = num_vec
        self.num_splitpoint = num_vec_splitpoint
        self.num_roadedge = num_vec_roadedge
       
        self.num_pts_per_vec = num_pts_per_vec_dict['line']
        self.num_pts_per_vec_polygon = num_pts_per_vec_dict['polygon']
        self.num_pts_per_vec_splitpoint = num_pts_per_vec_dict['point']
        self.num_pts_per_vec_roadedge = num_pts_per_vec_dict['edge']
        # self.num_pts_per_gt_vec = num_pts_per_gt_vec
        self.gt_shift_pts_pattern = gt_shift_pts_pattern

        self.num_pts_lane = self.num_lane * self.num_pts_per_vec
        self.num_pts_polygon = num_vec_polygon * self.num_pts_per_vec_polygon
        self.num_pts_splitpoint = num_vec_splitpoint * self.num_pts_per_vec_splitpoint
        self.num_pts_roadedge = num_vec_roadedge * self.num_pts_per_vec_roadedge

        self.inter_point = inter_point
        self.attr_head = attr_head
        self.attr_head_polygon= attr_head_polygon
        self.attr_head_point = attr_head_point
        self.attr_head_edge = attr_head_edge
        super(MapTRHeadBaseV2HozonV5, self).__init__(
            *args, transformer=transformer, **kwargs)
        self.code_weights = nn.Parameter(torch.tensor(
            self.code_weights, requires_grad=False), requires_grad=False)
        if self.loss_cls.use_sigmoid:
            self.cls_out_channels_polygon = num_classes_dict['polygon']
            self.cls_out_channels_splitpoint = num_classes_dict['point']
            self.cls_out_channels_roadedge = num_classes_dict['edge']
        else:
            self.cls_out_channels_polygon = num_classes_dict['polygon'] + 1
            self.cls_out_channels_splitpoint = num_classes_dict['point'] + 1
            self.cls_out_channels_roadedge = num_classes_dict['edge'] + 1

        self.num_classes_dict = num_classes_dict
        # self.num_classes_shape = num_classes_shape
        # self.num_classes_color = num_classes_color
        # self.num_classes_polygon = num_classes_polygon
        # self.num_classes_split = num_classes_split
        # self.num_classes_splitpoint = num_classes_splitpoint
        num_query = self.num_pts_lane + self.num_pts_polygon + self.num_pts_splitpoint +self.num_pts_roadedge
        
        self.start_line_index = 0
        self.end_line_index = self.num_pts_lane
        self.start_polygon_index = self.end_line_index
        self.end_polygon_index = self.start_polygon_index + self.num_pts_polygon
        self.start_splitpoint_index = self.end_polygon_index
        self.end_splitpoint_index = self.start_splitpoint_index + self.num_pts_splitpoint
        self.start_roadedge_index = self.end_splitpoint_index
        self.end_roadedge_index = self.start_roadedge_index+self.num_pts_roadedge

        self.num_query = num_query
        self.loss_pts = MODELS.build(loss_pts)
        self.loss_dir =  MODELS.build(loss_dir)
        self.loss_attr = MODELS.build(loss_attr)
        self.transform_method = transform_method
        if crop_feat:
            self.lane_feat_slicer = BevFeatureCrop(grid_conf, lane_grid_conf)
        else:
            self.lane_feat_slicer = BevFeatureSlicer(grid_conf, lane_grid_conf)
        self.dir_interval = dir_interval
        
        self._init_layers()

    def _init_layers(self):
        """Initialize classification branch and regression branch of head."""
        #-------------------------------- line -------------------------------------
        cls_branch = []
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch.append(nn.LayerNorm(self.embed_dims))
            cls_branch.append(nn.ReLU(inplace=True))
        cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))
        fc_cls = nn.Sequential(*cls_branch)

        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, self.code_size))
        reg_branch = nn.Sequential(*reg_branch)
        attr_head_line = MODELS.build(self.attr_head)
        #-------------------------------- polygon -------------------------------------
        cls_branch_polygon = []
        for _ in range(self.num_reg_fcs):
            cls_branch_polygon.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch_polygon.append(nn.LayerNorm(self.embed_dims))
            cls_branch_polygon.append(nn.ReLU(inplace=True))
        cls_branch_polygon.append(Linear(self.embed_dims, self.cls_out_channels_polygon))
        fc_cls_polygon = nn.Sequential(*cls_branch_polygon)

        reg_branch_polygon = []
        for _ in range(self.num_reg_fcs):
            reg_branch_polygon.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch_polygon.append(nn.ReLU())
        reg_branch_polygon.append(Linear(self.embed_dims, self.code_size))
        reg_branch_polygon = nn.Sequential(*reg_branch_polygon)
        attr_head_polygon = MODELS.build(self.attr_head_polygon)

        #-------------------------------- point -------------------------------------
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
        attr_head_point = MODELS.build(self.attr_head_point)

        #-------------------------------- edge -------------------------------------
        cls_branch_roadedge = []
        for _ in range(self.num_reg_fcs):
            cls_branch_roadedge.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch_roadedge.append(nn.LayerNorm(self.embed_dims))
            cls_branch_roadedge.append(nn.ReLU(inplace=True))
        cls_branch_roadedge.append(Linear(self.embed_dims, self.cls_out_channels_roadedge))
        fc_cls_roadedge = nn.Sequential(*cls_branch_roadedge)

        reg_branch_roadedge = []
        for _ in range(self.num_reg_fcs):
            reg_branch_roadedge.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch_roadedge.append(nn.ReLU())
        reg_branch_roadedge.append(Linear(self.embed_dims, self.code_size))
        reg_branch_roadedge = nn.Sequential(*reg_branch_roadedge)
        attr_head_roadedge = MODELS.build(self.attr_head_edge)
        #----------------------------------------------------------------------------

        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

        # last reg_branch is used to generate proposal from
        # encode feature map when as_two_stage is True.
        num_pred = (self.transformer.decoder.num_layers + 1) if \
            self.as_two_stage else self.transformer.decoder.num_layers

        if self.with_box_refine:
            self.cls_branches = _get_clones(fc_cls, num_pred)
            self.reg_branches = _get_clones(reg_branch, num_pred)
            self.cls_branches_attr = _get_clones(attr_head_line, num_pred)
            #--------------------------------------------------
            self.cls_branches_polygon = _get_clones(fc_cls_polygon, num_pred)
            self.reg_branches_polygon = _get_clones(reg_branch_polygon, num_pred)
            self.cls_branches_attr_polygon = _get_clones(attr_head_polygon, num_pred)
            #---------------------------------------------------
            self.cls_branches_splitpoint = _get_clones(fc_cls_splitpoint, num_pred)
            self.reg_branches_splitpoint = _get_clones(reg_branch_splitpoint, num_pred)
            self.cls_branches_attr_point = _get_clones(attr_head_point, num_pred)
            #---------------------------------------------------
            self.cls_branches_roadedge = _get_clones(fc_cls_roadedge, num_pred)
            self.reg_branches_roadedge = _get_clones(reg_branch_roadedge, num_pred)
            self.cls_branches_attr_roadedge = _get_clones(attr_head_roadedge, num_pred)
        else:
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(num_pred)])
            self.cls_branches_attr = nn.ModuleList(
                [attr_head_line for _ in range(num_pred)])
            self.reg_branches = nn.ModuleList(
                [reg_branch for _ in range(num_pred)])
            #------------------------------------------
            self.cls_branches_polygon = nn.ModuleList(
                [fc_cls_polygon for _ in range(num_pred)])
            self.cls_branches_attr_polygon = nn.ModuleList(
                [attr_head_polygon for _ in range(num_pred)])
            self.reg_branches_polygon = nn.ModuleList(
                [reg_branch_polygon for _ in range(num_pred)])
            #------------------------------------------
            self.cls_branches_splitpoint = nn.ModuleList(
                [fc_cls_splitpoint for _ in range(num_pred)])
            self.cls_branches_attr_point = nn.ModuleList(
                [attr_head_point for _ in range(num_pred)])
            self.reg_branches_splitpoint = nn.ModuleList(
                [reg_branch_splitpoint for _ in range(num_pred)])
            #------------------------------------------
            self.cls_branches_roadedge = nn.ModuleList(
                [fc_cls_roadedge for _ in range(num_pred)])
            self.cls_branches_attr_roadedge = nn.ModuleList(
                [attr_head_roadedge for _ in range(num_pred)])
            self.reg_branches_roadedge = nn.ModuleList(
                [reg_branch_roadedge for _ in range(num_pred)])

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
                pts_embeds_line = self.pts_embedding.weight[self.start_line_index:self.end_line_index].view(self.num_lane, self.num_pts_per_vec,self.embed_dims * 2)
                pts_embeds_polygon = self.pts_embedding.weight[self.start_polygon_index:self.end_polygon_index].view(self.num_polygon, self.num_pts_per_vec_polygon,self.embed_dims * 2)
                pts_embeds_splitpoint = self.pts_embedding.weight[self.start_splitpoint_index:self.end_splitpoint_index].view(self.num_splitpoint, self.num_pts_per_vec_splitpoint,self.embed_dims * 2)
                pts_embeds_roadedge = self.pts_embedding.weight[self.start_roadedge_index:self.end_roadedge_index].view(self.num_roadedge, self.num_pts_per_vec_roadedge,self.embed_dims * 2)
            else:
                pts_embeds = self.pts_embedding.weight.unsqueeze(0)
            instance_embeds_line = self.instance_embedding.weight[:self.num_lane].unsqueeze(1)
            instance_embeds_polygon = self.instance_embedding.weight[self.num_lane:self.num_lane+self.num_polygon].unsqueeze(1)
            instance_embeds_splitpoint = self.instance_embedding.weight[self.num_lane+self.num_polygon:self.num_lane+self.num_polygon+self.num_splitpoint].unsqueeze(1)
            instance_embeds_roadedge = self.instance_embedding.weight[self.num_lane+self.num_polygon+self.num_splitpoint:self.num_lane+self.num_polygon+self.num_splitpoint+self.num_roadedge].unsqueeze(1)
            object_query_embeds_line = (pts_embeds_line + instance_embeds_line).flatten(0, 1).to(dtype)
            object_query_embeds_polygon = (pts_embeds_polygon + instance_embeds_polygon).flatten(0, 1).to(dtype)
            object_query_embeds_splitpoint = (pts_embeds_splitpoint + instance_embeds_splitpoint).flatten(0, 1).to(dtype)
            object_query_embeds_roadedge = (pts_embeds_roadedge + instance_embeds_roadedge).flatten(0, 1).to(dtype)
            object_query_embeds = torch.cat((object_query_embeds_line, object_query_embeds_polygon, object_query_embeds_splitpoint,object_query_embeds_roadedge), axis=0)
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
        outputs_classes_attr = []
        outputs_coords = []
        outputs_pts_coords = []

        outputs_classes_polygon = []
        outputs_coords_polygon = []
        outputs_pts_coords_polygon = []
        outputs_classes_attr_polygon = []

        outputs_classes_splitpoint = []
        outputs_coords_splitpoint = []
        outputs_pts_coords_splitpoint = []
        outputs_classes_attr_splitpoint = []

        outputs_classes_roadedge = []
        outputs_coords_roadedge = []
        outputs_pts_coords_roadedge = []
        outputs_classes_attr_roadedge = []

        for lvl in range(hs.shape[0]):
            if lvl == 0:
                # import pdb;pdb.set_trace()
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)

            
            hs_lane = hs[lvl][:,self.start_line_index:self.end_line_index,...]
            hs_polygon = hs[lvl][:,self.start_polygon_index:self.end_polygon_index,...]
            hs_splitpoint = hs[lvl][:,self.start_splitpoint_index:self.end_splitpoint_index,...]
            hs_roadedge = hs[lvl][:,self.start_roadedge_index:self.end_roadedge_index,...]
            # ---------------- lane ----------------------------------
            hs_reshape_lane = hs_lane.view(bs, self.num_lane, self.num_pts_per_vec,-1).mean(2)
            # outputs_class = self.cls_branches[lvl](hs_reshape_lane)
            # outputs_class_attr = self.cls_branches_attr[lvl](hs_reshape_lane)
            outputs_class = self.cls_branches[lvl](hs_lane).view(bs, self.num_lane, self.num_pts_per_vec,-1)
            outputs_class_attr = self.cls_branches_attr[lvl](hs_lane)
            for i, outputs_class_attr_ in enumerate(outputs_class_attr):
                outputs_class_attr_ = outputs_class_attr_.view(bs, self.num_lane, self.num_pts_per_vec,-1)
                outputs_class_attr[i] = outputs_class_attr_
                
            tmp_lane = self.reg_branches[lvl](hs_lane)
            # 
            # ---------------- polygon ----------------------------------
            hs_reshape_polygon = hs_polygon.view(bs, self.num_polygon, self.num_pts_per_vec_polygon,-1).mean(2)
            outputs_class_polygon = self.cls_branches_polygon[lvl](hs_reshape_polygon)
            tmp_polygon = self.reg_branches_polygon[lvl](hs_polygon)
            outputs_class_attr_polygon = self.cls_branches_attr_polygon[lvl](hs_reshape_polygon)
            # ---------------- splitpoint ----------------------------------
            hs_reshape_splitpoint = hs_splitpoint.view(bs, self.num_splitpoint, self.num_pts_per_vec_splitpoint,-1).mean(2)
            outputs_class_splitpoint = self.cls_branches_splitpoint[lvl](hs_reshape_splitpoint)
            tmp_splitpoint = self.reg_branches_splitpoint[lvl](hs_splitpoint)
            outputs_class_attr_splitpoint = self.cls_branches_attr_point[lvl](hs_reshape_splitpoint)
            # ---------------- roadedge ----------------------------------
            hs_reshape_roadedge = hs_roadedge.view(bs, self.num_roadedge, self.num_pts_per_vec_roadedge,-1).mean(2)
            outputs_class_roadedge = self.cls_branches_roadedge[lvl](hs_reshape_roadedge)
            tmp_roadedge = self.reg_branches_roadedge[lvl](hs_roadedge)
            outputs_class_attr_roadedge = self.cls_branches_attr_roadedge[lvl](hs_reshape_roadedge)
            # --------------------------------------------------------------
            # TODO: check the shape of reference
            assert reference.shape[-1] == 2
            tmp_lane[..., 0:2] += reference[:,self.start_line_index:self.end_line_index, 0:2]
            tmp_lane = tmp_lane.sigmoid() # cx,cy,w,h

            tmp_polygon[..., 0:2] += reference[:,self.start_polygon_index:self.end_polygon_index, 0:2]
            tmp_polygon = tmp_polygon.sigmoid() # cx,cy,w,h

            tmp_splitpoint[..., 0:2] += reference[:,self.start_splitpoint_index:self.end_splitpoint_index, 0:2]
            tmp_splitpoint = tmp_splitpoint.sigmoid() # cx,cy,w,h

            tmp_roadedge[..., 0:2] += reference[:,self.start_roadedge_index:self.end_roadedge_index, 0:2]
            tmp_roadedge = tmp_roadedge.sigmoid() # cx,cy,w,h

            outputs_coord, outputs_pts_coord = self.transform_box(tmp_lane, self.num_lane, self.num_pts_per_vec)
            outputs_coord_polygon, outputs_pts_coord_polygon = self.transform_box(tmp_polygon, self.num_polygon, self.num_pts_per_vec_polygon)
            outputs_coord_splitpoint, outputs_pts_coord_splitpoint = self.transform_box(tmp_splitpoint, self.num_splitpoint, self.num_pts_per_vec_splitpoint)
            outputs_coord_roadedge, outputs_pts_coord_roadedge = self.transform_box(tmp_roadedge, self.num_roadedge, self.num_pts_per_vec_roadedge)
            # --------------------------------------------------------------
            outputs_classes.append(outputs_class)
            outputs_classes_attr.append(outputs_class_attr)
            outputs_coords.append(outputs_coord)
            outputs_pts_coords.append(outputs_pts_coord)

            outputs_classes_polygon.append(outputs_class_polygon)
            outputs_classes_attr_polygon.append(outputs_class_attr_polygon)
            outputs_coords_polygon.append(outputs_coord_polygon)
            outputs_pts_coords_polygon.append(outputs_pts_coord_polygon)

            outputs_classes_splitpoint.append(outputs_class_splitpoint)
            outputs_classes_attr_splitpoint.append(outputs_class_attr_splitpoint)
            outputs_coords_splitpoint.append(outputs_coord_splitpoint)
            outputs_pts_coords_splitpoint.append(outputs_pts_coord_splitpoint)

            outputs_classes_roadedge.append(outputs_class_roadedge)
            outputs_classes_attr_roadedge.append(outputs_class_attr_roadedge)
            outputs_coords_roadedge.append(outputs_coord_roadedge)
            outputs_pts_coords_roadedge.append(outputs_pts_coord_roadedge)
            # --------------------------------------------------------------
        outputs_classes = torch.stack(outputs_classes)
        outputs_coords = torch.stack(outputs_coords)
        outputs_pts_coords = torch.stack(outputs_pts_coords)

        outputs_classes_polygon = torch.stack(outputs_classes_polygon)
        outputs_coords_polygon = torch.stack(outputs_coords_polygon)
        outputs_pts_coords_polygon = torch.stack(outputs_pts_coords_polygon)

        outputs_classes_splitpoint = torch.stack(outputs_classes_splitpoint)
        outputs_coords_splitpoint = torch.stack(outputs_coords_splitpoint)
        outputs_pts_coords_splitpoint = torch.stack(outputs_pts_coords_splitpoint)

        outputs_classes_roadedge = torch.stack(outputs_classes_roadedge)
        outputs_coords_roadedge = torch.stack(outputs_coords_roadedge)
        outputs_pts_coords_roadedge = torch.stack(outputs_pts_coords_roadedge)
        #-----------------------------------------------------------------------------

        outs = {}
        outs_line = {
            'bev_embed': bev_embed,
            'all_cls_scores': outputs_classes,
            'all_cls_scores_attr': outputs_classes_attr,
            'all_bbox_preds': outputs_coords,
            'all_pts_preds': outputs_pts_coords,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'enc_pts_preds': None
        }

        outs_polygon = {
            'all_cls_scores': outputs_classes_polygon,
            'all_cls_scores_attr': outputs_classes_attr_polygon,
            'all_bbox_preds': outputs_coords_polygon,
            'all_pts_preds': outputs_pts_coords_polygon,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'enc_pts_preds': None
        }

        outs_splitpoint = {
            'all_cls_scores': outputs_classes_splitpoint,
            'all_cls_scores_attr': outputs_classes_attr_splitpoint,
            'all_bbox_preds': outputs_coords_splitpoint,
            'all_pts_preds': outputs_pts_coords_splitpoint,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'enc_pts_preds': None
        }

        outs_roadedge = {
            'all_cls_scores': outputs_classes_roadedge,
            'all_cls_scores_attr': outputs_classes_attr_roadedge,
            'all_bbox_preds': outputs_coords_roadedge,
            'all_pts_preds': outputs_pts_coords_roadedge,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'enc_pts_preds': None
        }

        outs['line'] = outs_line
        outs['polygon'] = outs_polygon
        outs['point'] = outs_splitpoint
        outs['edge'] = outs_roadedge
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
                pts_embeds_polygon = self.pts_embedding.weight[self.num_pts_lane:self.num_pts_lane+self.num_pts_polygon].view(self.num_polygon, self.num_pts_per_vec_polygon,self.embed_dims * 2)
                pts_embeds_splitpoint = self.pts_embedding.weight[self.num_pts_lane+self.num_pts_polygon:self.num_pts_lane+self.num_pts_polygon+self.num_pts_splitpoint].view(self.num_splitpoint, self.num_pts_per_vec_splitpoint,self.embed_dims * 2)
            else:
                pts_embeds = self.pts_embedding.weight.unsqueeze(0)
            instance_embeds = self.instance_embedding.weight[:self.num_lane].unsqueeze(1)
            instance_embeds_polygon = self.instance_embedding.weight[self.num_lane:self.num_lane+self.num_polygon].unsqueeze(1)
            instance_embeds_splitpoint = self.instance_embedding.weight[self.num_lane+self.num_polygon:self.num_lane+self.num_polygon+self.num_splitpoint].unsqueeze(1)
            object_query_embeds = (pts_embeds + instance_embeds).flatten(0, 1).to(dtype)
            object_query_embeds_polygon = (pts_embeds_polygon + instance_embeds_polygon).flatten(0, 1).to(dtype)
            object_query_embeds_splitpoint = (pts_embeds_splitpoint + instance_embeds_splitpoint).flatten(0, 1).to(dtype)
            object_query_embeds = torch.cat((object_query_embeds, object_query_embeds_polygon, object_query_embeds_splitpoint), axis=0)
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
            img_metas=None,
        )

        bev_embed, hs, init_reference, inter_references = outputs
        hs = hs.permute(0, 2, 1, 3)
        lvl = 2
        reference = inter_references[lvl - 1]
        reference = inverse_sigmoid(reference)
        
        #---------------------------------------------------------------------
        hs_lane = hs[lvl][:,:self.num_pts_lane,...]
        hs_polygon = hs[lvl][:,self.num_pts_lane:self.num_pts_lane+self.num_pts_polygon,...]
        hs_splitpoint = hs[lvl][:,self.num_pts_lane+self.num_pts_polygon:self.num_pts_lane+self.num_pts_polygon+self.num_pts_splitpoint,...]
        # ---------------- lane type ----------------------------------
        hs_reshape_lane = hs_lane.view(bs, self.num_lane, self.num_pts_per_vec,-1).mean(2)
        outputs_class = self.cls_branches[lvl](hs_reshape_lane)
        outputs_class_attr = self.cls_branches_attr[lvl](hs_reshape_lane)
        tmp_lane = self.reg_branches[lvl](hs_lane)
        tmp_lane[..., 0:2] += reference[:,:self.num_pts_lane, 0:2]
        tmp_lane = tmp_lane.sigmoid() # cx,cy,w,h
        outputs_coord, outputs_pts_coord = self.transform_box(tmp_lane, self.num_lane, self.num_pts_per_vec)

        # ---------------- polygon type ----------------------------------
        hs_reshape_polygon = hs_polygon.view(bs, self.num_polygon, self.num_pts_per_vec_polygon,-1).mean(2)
        outputs_class_polygon = self.cls_branches_polygon[lvl](hs_reshape_polygon)
        outputs_class_attr_polygon = self.cls_branches_attr_polygon[lvl](hs_reshape_polygon)
        tmp_polygon = self.reg_branches_polygon[lvl](hs_polygon)
        tmp_polygon[..., 0:2] += reference[:,self.num_pts_lane:self.num_pts_lane+self.num_pts_polygon, 0:2]
        tmp_polygon = tmp_polygon.sigmoid() # cx,cy,w,h
        outputs_coord_polygon, outputs_pts_coord_polygon = self.transform_box(tmp_polygon, self.num_polygon, self.num_pts_per_vec_polygon)

        # ---------------- splitpoint type ----------------------------------
        hs_reshape_splitpoint = hs_splitpoint.view(bs, self.num_splitpoint, self.num_pts_per_vec_splitpoint,-1).mean(2)
        outputs_class_splitpoint = self.cls_branches_splitpoint[lvl](hs_reshape_splitpoint)
        # outputs_class_attr_splitpoint = self.cls_branches_attr_point[lvl](hs_reshape_splitpoint)
        tmp_splitpoint = self.reg_branches_splitpoint[lvl](hs_splitpoint)
        tmp_splitpoint[..., 0:2] += reference[:,self.num_pts_lane+self.num_pts_polygon:self.num_pts_lane+self.num_pts_polygon+self.num_pts_splitpoint, 0:2]
        tmp_splitpoint = tmp_splitpoint.sigmoid() # cx,cy,w,h
        outputs_coord_splitpoint, outputs_pts_coord_splitpoint = self.transform_box(tmp_splitpoint, self.num_splitpoint, self.num_pts_per_vec_splitpoint)
        
        #---------------------------------------------------------------------
        outputs_class = outputs_class.unsqueeze(0)
        outputs_pts_coord = outputs_pts_coord.unsqueeze(0)

        outputs_class_polygon = outputs_class_polygon.unsqueeze(0)
        outputs_pts_coord_polygon = outputs_pts_coord_polygon[:,:,:4,:].unsqueeze(0)

        outputs_class_splitpoint = outputs_class_splitpoint.unsqueeze(0)
        outputs_pts_coord_splitpoint = outputs_pts_coord_splitpoint.unsqueeze(0)
        outs = {
            'all_cls_scores': outputs_class,
            'all_pts_preds': outputs_pts_coord,
            'all_attr_scores': outputs_class_attr,
            'all_cls_scores_polygon': outputs_class_polygon,
            'all_pts_preds_polygon': outputs_pts_coord_polygon,
            'all_attr_scores_polygon': outputs_class_attr_polygon,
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
                           attrs_preds,
                           gt_labels,
                           gt_bboxes,
                           gt_shifts_pts,
                           gt_attrs,
                           task='line',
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
        num_classes = self.num_classes_dict[task]
        if len(gt_labels) ==0:
            if gt_attrs is not None:
                if task == 'point':
                   num_attrs = len(self.attr_head_point.attr_classes)
                elif task == 'polygon':
                    num_attrs = len(self.attr_head_polygon.attr_classes)
                elif task == 'line':
                    num_attrs = len(self.attr_head.attr_classes)
                elif task == 'edge':
                    num_attrs = len(self.attr_head_edge.attr_classes)
                # assigned_attrs_labels = [[gt_attrs[i]]*num_bboxes for i in range(num_attrs)]# [[]*num_bboxes for i in range(num_attrs)]
                assigned_attrs_labels = [(gt_bboxes.new_ones(num_bboxes, dtype=torch.long) * -1).long() for i in range(num_attrs)]
                pos_attrs_pred = [attrs_preds[i] for i in range(num_attrs)] #attrs_preds:(num_attrs, num_lane, num_atrrs_each)
            else:
                assigned_attrs_labels = None
                pos_attrs_pred = None

            labels = gt_bboxes.new_full((num_bboxes,), num_classes,dtype=torch.long)
            label_weights = gt_bboxes.new_zeros(num_bboxes)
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
                    assigned_attrs_labels, pos_attrs_pred,
                    bbox_targets, bbox_weights,
                    pts_targets, pts_weights,
                    pos_inds, neg_inds)

        # import pdb;pdb.set_trace()
        
        # assigner and sampler
        gt_c = gt_bboxes.shape[-1]
        # import pdb;pdb.set_trace()
        assign_result, order_index = self.assigner.assign(bbox_pred, cls_score, pts_pred,
                                             gt_bboxes, gt_labels, gt_shifts_pts,
                                             gt_bboxes_ignore, task)
        gt_instances, pred_instances = InstanceData(
            bboxes_3d=gt_bboxes), InstanceData(priors=bbox_pred)
        sampling_result = self.sampler.sample(assign_result, pred_instances,
                                              gt_instances)
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds
        pos_assigned_gt_inds = sampling_result.pos_assigned_gt_inds
        if gt_attrs is not None:
            num_attrs = len(gt_attrs)
            assigned_attrs_labels = [gt_attrs[i][pos_assigned_gt_inds] for i in range(num_attrs)]
            pos_attrs_pred = [attrs_preds[i][pos_inds] for i in range(num_attrs)] #[(3,50,11),()
        else:
            assigned_attrs_labels = None
            pos_attrs_pred = None

        # label targets
        if task == 'line':
            labels = gt_bboxes.new_full((num_bboxes,gt_labels.shape[1]),
                                        num_classes,
                                        dtype=torch.long)
            label_weights = gt_bboxes.new_ones((num_bboxes,gt_labels.shape[1]))
        else:
            labels = gt_bboxes.new_full((num_bboxes,),
                                        num_classes,
                                        dtype=torch.long)
            label_weights = gt_bboxes.new_ones(num_bboxes)
        labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
        
        #### set ignore & negative
        atrr_ignore = (labels == -2)
        ign_inds = (labels==-1)
        labels[labels == -1 | atrr_ignore] = num_classes
        label_weights[labels==-1 | atrr_ignore] = 0
        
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
        pts_targets[pos_inds] = gt_shifts_pts[sampling_result.pos_assigned_gt_inds,assigned_shift,:,:self.code_size]
        return (labels, label_weights, 
                assigned_attrs_labels, pos_attrs_pred,
                bbox_targets, bbox_weights,
                pts_targets, pts_weights,
                pos_inds, neg_inds)

    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    pts_preds_list,
                    attr_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_shifts_pts_list,
                    gt_attrs_list,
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
         assigned_attrs_labels_list, pos_attrs_pred_list,
         bbox_targets_list,bbox_weights_list, 
         pts_targets_list, pts_weights_list,
         pos_inds_list, neg_inds_list) = multi_apply(
            self._get_target_single, cls_scores_list, bbox_preds_list,pts_preds_list,
            attr_preds_list,
            gt_labels_list, gt_bboxes_list, gt_shifts_pts_list, 
            gt_attrs_list,
            task_list, gt_bboxes_ignore_list)
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, 
                assigned_attrs_labels_list, pos_attrs_pred_list,
                bbox_targets_list,
                bbox_weights_list, pts_targets_list, pts_weights_list,
                num_total_pos, num_total_neg)

    def loss_by_feat_single(self,
                    cls_scores,
                    bbox_preds,
                    pts_preds,
                    attrs_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_shifts_pts_list,
                    gt_attr_list,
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

        if attrs_preds is not None:
            attr_preds_list = []
            num_attrs = len(attrs_preds)
            for i in range(num_imgs):
                attr_preds_list.append([attrs_preds[j][i] for j in range(num_attrs)])
        else:
            attr_preds_list = [None for _ in range(num_imgs)]
            gt_attr_list = [None for _ in range(num_imgs)]

        # import pdb;pdb.set_trace()
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,pts_preds_list,
                                           attr_preds_list,
                                           gt_bboxes_list, gt_labels_list,
                                           gt_shifts_pts_list,
                                           gt_attr_list,
                                           task_list,
                                           gt_bboxes_ignore_list)

        (labels_list, label_weights_list,
         assigned_attrs_labels_list, pos_attrs_pred_list,
         bbox_targets_list, bbox_weights_list,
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
        cls_scores = cls_scores.reshape(-1, cls_scores.shape[-1])
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        if task_list == 'line':
            labels = labels.reshape(-1)
            label_weights = label_weights.reshape(-1)
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        #----------------- attr loss --------------------------#
        if attrs_preds is not None:
            assigned_attrs_labels = []
            pos_attrs_preds = []
            for i in range(num_attrs):
                assigned_attrs_labels.append(torch.cat([assigned_attrs_labels_list[j][i] for j in range(num_imgs)], 0))
                pos_attrs_preds.append(torch.cat([pos_attrs_pred_list[j][i] for j in range(num_imgs)], 0))
            loss_attr=torch.tensor([0.0], device = cls_scores.device)
            for assigned_attr_labels, pos_attr_preds in zip(assigned_attrs_labels, pos_attrs_preds):
                attr_label_weights = assigned_attr_labels.new_ones(assigned_attr_labels.shape, dtype=torch.long)
                # if (assigned_attr_labels==-1).all():
                #     attr_label_weights = assigned_attr_labels.new_zeros(assigned_attr_labels.shape, dtype=torch.long)
                ignore_index = torch.where(assigned_attr_labels==-1)[0]
                attr_label_weights[ignore_index] = 0
                if task_list == 'line':
                    pos_attr_preds = pos_attr_preds.reshape(-1,pos_attr_preds.shape[-1])
                    assigned_attr_labels = assigned_attr_labels.reshape(-1)
                    attr_label_weights = attr_label_weights.reshape(-1)
                loss_attr += self.loss_attr(
                    pos_attr_preds, assigned_attr_labels, attr_label_weights, avg_factor=cls_avg_factor)
        else:
            # loss_attr = None
            loss_attr=torch.tensor([0.0], device = cls_scores.device)
        #----------------- attr loss --------------------------#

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
        # if self.num_pts_per_vec != self.num_pts_per_gt_vec:
        #     pts_preds = pts_preds.permute(0,2,1)
        #     pts_preds = F.interpolate(pts_preds, size=(self.num_pts_per_gt_vec), mode='linear',
        #                             align_corners=True)
        #     pts_preds = pts_preds.permute(0,2,1).contiguous()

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
        loss_attr = torch.nan_to_num(loss_attr)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_iou = torch.nan_to_num(loss_iou)
        loss_pts = torch.nan_to_num(loss_pts)
        loss_dir = torch.nan_to_num(loss_dir)
        return loss_cls, loss_attr, loss_bbox, loss_iou, loss_pts, loss_dir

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
        gt_bboxes_list = [gt_instances_lane.lanes_3d for gt_instances_lane in batch_gt_instances_3d]
        gt_labels_list = [gt_instances_lane.lanes_label for gt_instances_lane in batch_gt_instances_3d]
        gt_labels_attr_list = [gt_instances_lane.lanes_attr.permute(1,0) for gt_instances_lane in batch_gt_instances_3d]
        
        gt_vecs_list = copy.deepcopy(gt_bboxes_list)
        all_cls_scores = preds_dicts['all_cls_scores']
        all_cls_scores_attr = preds_dicts['all_cls_scores_attr'] # attrs_preds:(num_attrs, num_lane, num_atrrs_each)
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_pts_preds  = preds_dicts['all_pts_preds']
        enc_cls_scores = preds_dicts['enc_cls_scores']
        enc_bbox_preds = preds_dicts['enc_bbox_preds']
        enc_pts_preds  = preds_dicts['enc_pts_preds']

        num_dec_layers = len(all_cls_scores)
        # device = gt_labels_list[0].device
        device = all_cls_scores[0].device

        gt_bboxes_list = []
        if task == 'line':
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) == 0:
                    gt_bboxes_list.append(torch.zeros((0,4), dtype=torch.float32).to(device))
                else:
                    gt_bboxes_list.append(gt_bboxes.bbox.to(device)) #(num_box,4)
            
            gt_shifts_pts_list = []
            gt_labels_point_attr_list = []
            gt_labels_point_label_list = []
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) ==0:
                    gt_shifts_pts_list.append(torch.zeros((0,19,20,3), dtype=torch.float32).to(device))
                    gt_labels_point_label_list.append((torch.ones((0,20), dtype=torch.long)*-1).to(device))
                    gt_labels_point_attr_list.append((torch.ones((0,20,len(self.attr_head.attr_classes)), dtype=torch.long)*-1).to(device))
                else:
                    gt_shifts_pts, gt_pts_label, gt_pts_attr = gt_bboxes.get_fix_point_attr #(num_lanes,20),(num_lanes,20,3)
                    gt_shifts_pts_list.append(gt_shifts_pts.to(device))
                    gt_labels_point_label_list.append(gt_pts_label.to(device))
                    gt_labels_point_attr_list.append(gt_pts_attr.permute(2,0,1).to(device))
            
            # gt_labels_attr_list_tmp = []
            # for gt_attr in gt_labels_attr_list:#(bs, num_attrs, num_lane)
            #     if len(gt_attr) == 0: #(num_attrs, num_lane)
            #         gt_labels_attr_list_tmp.append(all_cls_scores[0].new_ones((len(self.attr_head.attr_classes),1), dtype=torch.long)*-1)
            #     else:
            #         gt_labels_attr_list_tmp.append(gt_attr.to(device))
            # gt_labels_attr_list = gt_labels_attr_list_tmp
            gt_labels_list = gt_labels_point_label_list
            gt_labels_attr_list = gt_labels_point_attr_list
            
        elif task == 'polygon':
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) == 0:
                    gt_bboxes_list.append(torch.zeros((0,4), dtype=torch.float32).to(device))
                else:
                    gt_bboxes_list.append(gt_bboxes.bbox.to(device)) #(num_box,4,2) -> (num_box,4)
            
            gt_shifts_pts_list = []
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) ==0:
                    gt_shifts_pts_list.append(torch.zeros((0,4,5,3), dtype=torch.float32).to(device))
                else:
                    gt_shifts_pts_list.append(gt_bboxes.shift_fixed_num_sampled_points_polygon.to(device))

            # gt_shifts_pts_list = []
            # for gt_bboxes in gt_vecs_list:
            #     if len(gt_bboxes) ==0:
            #         gt_shifts_pts_list.append(all_cls_scores[0].new_zeros((0,1,5,3), dtype=torch.float32))
            #     else:
            #         gt_shifts_pts_list.append(gt_bboxes.unsqueeze(1).to(device))#(num_box,4,3) -》(num_box,1,4,3)
            gt_labels_attr_list_tmp = []
            for gt_attr in gt_labels_attr_list:
                if len(gt_attr) ==0:
                     # attrs_preds:(num_attrs, num_lane, num_atrrs_each), attrs_gt:(num_attrs, num_lane)
                    gt_labels_attr_list_tmp.append(all_cls_scores[0].new_ones((len(self.attr_head_polygon.attr_classes),1), dtype=torch.long)*-1)
                else:
                    gt_labels_attr_list_tmp.append(gt_attr.to(device))
            gt_labels_attr_list = gt_labels_attr_list_tmp
        elif task == 'point':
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
            # self.attr_head_point.attr_classes 2
            gt_labels_attr_list_tmp = []
            for gt_attr in gt_labels_attr_list:
                if len(gt_attr) ==0:
                    # attrs_preds:(num_attrs, num_lane, num_atrrs_each), attrs_gt:(num_attrs, num_lane)
                    gt_labels_attr_list_tmp.append(all_cls_scores[0].new_ones((len(self.attr_head_point.attr_classes),1), dtype=torch.long)*-1)
                else:
                    gt_labels_attr_list_tmp.append(gt_attr.to(device))
            gt_labels_attr_list = gt_labels_attr_list_tmp
        elif task == 'edge':
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) == 0:
                    gt_bboxes_list.append(torch.zeros((0,4), dtype=torch.float32).to(device))
                else:
                    gt_bboxes_list.append(gt_bboxes.bbox.to(device)) #(num_box,4)
            gt_shifts_pts_list = []
            for gt_bboxes in gt_vecs_list:
                if len(gt_bboxes) ==0:
                    # gt_shifts_pts_list.append(all_cls_scores[0].new_zeros((0,19,20,3), dtype=torch.float32))
                    gt_shifts_pts_list.append(torch.zeros((0,19,20,3), dtype=torch.float32).to(device))
                else:
                    gt_shifts_pts_list.append(gt_bboxes.shift_fixed_num_sampled_points_v2.to(device))
            
            gt_labels_attr_list_tmp = []
            for gt_attr in gt_labels_attr_list:#(bs, num_attrs, num_lane)
                if len(gt_attr) == 0: #(num_attrs, num_lane)
                    # attrs_preds:(num_attrs, num_lane, num_atrrs_each), attrs_gt:(num_attrs, num_lane)
                    if task == 'line':
                        gt_labels_attr_list_tmp.append(all_cls_scores[0].new_ones((len(self.attr_head.attr_classes),1), dtype=torch.long)*-1)
                    elif task == 'edge':
                        gt_labels_attr_list_tmp.append(all_cls_scores[0].new_ones((len(self.attr_head_edge.attr_classes),1), dtype=torch.long)*-1)
                else:
                    gt_labels_attr_list_tmp.append(gt_attr.to(device))
            gt_labels_attr_list = gt_labels_attr_list_tmp
        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        all_gt_labels_attr_list = [gt_labels_attr_list for _ in range(num_dec_layers)]
        # all_gt_labels_list = [gt_labels_point_label_list for _ in range(num_dec_layers)]
        # all_gt_labels_attr_list = [gt_labels_point_attr_list for _ in range(num_dec_layers)]
        all_gt_shifts_pts_list = [gt_shifts_pts_list for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [
            gt_bboxes_ignore for _ in range(num_dec_layers)
        ]
        all_task_list = [
            task for _ in range(num_dec_layers)
        ]
        # import pdb;pdb.set_trace()
        losses_cls, losses_attr, losses_bbox, losses_iou, losses_pts, losses_dir = multi_apply(
            self.loss_by_feat_single, all_cls_scores,
            all_bbox_preds,all_pts_preds,
            all_cls_scores_attr,
            all_gt_bboxes_list, all_gt_labels_list,
            all_gt_shifts_pts_list,
            all_gt_labels_attr_list,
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
        loss_dict[f'loss_attr_{task}'] = losses_attr[-1]
        loss_dict[f'loss_bbox_{task}'] = losses_bbox[-1]
        loss_dict[f'loss_iou_{task}'] = losses_iou[-1]
        loss_dict[f'loss_dir_{task}'] = losses_dir[-1]
        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_cls_attr_i, loss_bbox_i, loss_iou_i, loss_pts_i, loss_dir_i in zip(losses_cls[:-1],
                                           losses_attr[:-1],
                                           losses_bbox[:-1],
                                           losses_iou[:-1],
                                           losses_pts[:-1],
                                           losses_dir[:-1]):
            
            loss_dict[f'd{num_dec_layer}.loss_cls_{task}'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_pts_{task}'] = loss_pts_i
            loss_dict[f'd{num_dec_layer}.loss_attr_{task}'] = loss_cls_attr_i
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
                attr = preds['attr']
                pts = preds['pts']
                temp_instances = InstanceData()
                temp_instances.pts_3d = pts
                temp_instances.bboxes_3d = bboxes
                temp_instances.scores_3d = scores
                temp_instances.labels_3d = labels
                temp_instances_attr = InstanceData()
                temp_instances_attr.attr = attr
                ret_layer.append([temp_instances,temp_instances_attr])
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
        batch_gt_instances_polygon = []
        batch_gt_instances_splitpoint = []
        batch_gt_instances_roadedge = []
        for data_sample in batch_data_samples:
            batch_input_metas.append(data_sample.metainfo)
            batch_gt_instances_3d.append(data_sample.gt_instances_lane)
            batch_gt_instances_polygon.append(data_sample.gt_instances_lane_polygon)
            batch_gt_instances_splitpoint.append(data_sample.gt_instances_lane_splitpoint)
            batch_gt_instances_roadedge.append(data_sample.gt_instances_lane_roadedge)

        batch_gt_instances = dict()
        batch_gt_instances['line'] = batch_gt_instances_3d
        batch_gt_instances['polygon'] = batch_gt_instances_polygon
        batch_gt_instances['point'] = batch_gt_instances_splitpoint
        batch_gt_instances['edge'] = batch_gt_instances_roadedge
        preds_dicts = self(batch_feats, batch_input_metas)
        loss= {}
        for key, value in preds_dicts.items():
            loss = self.loss_by_feat(value, batch_gt_instances[key], key, loss)
        return loss