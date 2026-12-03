_base_ = [
    './bevfusion-cam_r50_fronthead_hozon.py',
    './dataset_loader_hozon.py',
    './optimizer.py'
]
custom_imports = dict(imports=['projects.BEVLane.lane'])
#
point_cloud_range = [-40.0, -15.0,-10.0, 80.0, 15.0, 10.0]
post_center_range = [-50.0, -25.0,-20.0, 90.0, 25.0, 20.0]
voxel_size = [0.15, 0.15, 20.0]

# map has classes: divider, ped_crossing, boundary
map_classes = ['normal', 'road_edge', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion']
# fixed_ptsnum_per_line = 20
# map_classes = ['divider',]
fixed_ptsnum_per_gt_line = 20 # now only support fixed_pts > 0
fixed_ptsnum_per_pred_line = 20
eval_use_same_gt_sample_num_flag=True
num_map_classes = len(map_classes)

input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)

_dim_ = 256
_pos_dim_ = _dim_//2
_ffn_dim_ = _dim_*2
_num_levels_ = 1
bev_h_ = 100
bev_w_ = 400
queue_length = 1 # each sequence contains `queue_length` frames.
num_heads=4
num_layers=3
model = dict(
    type='BEVFusionLane',
    lane_head=dict(
        type='MapTRHeadBaseV2Hozon',
        bev_h=bev_h_,
        bev_w=bev_w_,
        num_query=900,
        num_vec=50,
        num_pts_per_vec=fixed_ptsnum_per_pred_line, # one bbox
        num_pts_per_gt_vec=fixed_ptsnum_per_gt_line,
        dir_interval=1,
        query_embed_type='instance_pts',
        transform_method='minmax',
        gt_shift_pts_pattern='v2',
        num_classes=num_map_classes,
        in_channels=_dim_,
        sync_cls_avg_factor=True,
        with_box_refine=True,
        as_two_stage=False,
        code_size=2,
        code_weights=[1.0, 1.0, 1.0, 1.0],
        transformer=dict(
            type='MapTRPerceptionTransformerBaseV2',
            embed_dims=_dim_,
            decoder=dict(
                type='MapTRDecoder',
                num_layers=num_layers,
                return_intermediate=True,
                transformerlayers=dict(
                    type='DetrTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=_dim_,
                            num_heads=num_heads,
                            dropout=0.1),
                         dict(
                            type='PETRMultiheadAttention',
                            embed_dims=256,
                            num_heads=num_heads,
                            attn_drop=0.1,
                            dropout_layer=dict(type='Dropout', drop_prob=0.1)),
                    ],

                    feedforward_channels=_ffn_dim_,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')))),
        bbox_coder=dict(
            type='MapTRNMSFreeCoder',
            post_center_range=post_center_range,
            pc_range=point_cloud_range,
            max_num=50,
            voxel_size=voxel_size,
            num_classes=num_map_classes),
        positional_encoding=dict(
            type='mmdet.LearnedPositionalEncoding',
            num_feats=_pos_dim_,
            row_num_embed=bev_h_,
            col_num_embed=bev_w_,
            ),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='mmdet.L1Loss', loss_weight=0.0),
        loss_iou=dict(type='mmdet.GIoULoss', loss_weight=0.0),
        loss_pts=dict(type='PtsL1Loss', loss_weight=5.0),
        # loss_pts=dict(type='mmdet.L1Loss', 
        #               loss_weight=5.0),
        loss_dir=dict(type='PtsDirCosLoss', loss_weight=0.005),
        # model training and testing settings
        train_cfg=dict(
            # pts=dict(
                assigner=dict(
                    type='MapTRAssigner',
                    cls_cost=dict(type='mmdet.FocalLossCost', weight=2.0),
                    reg_cost=dict(type='BevLane_1_BBoxL1Cost', weight=0.0, box_format='xywh'),
                    # reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
                    # iou_cost=dict(type='IoUCost', weight=1.0), # Fake cost. This is just to make it compatible with DETR head.
                    iou_cost=dict(type='BevLane_1_IoUCost', iou_mode='giou', weight=0.0),
                    pts_cost=dict(type='OrderedPtsL1Cost', 
                            weight=5),
                    pc_range=point_cloud_range))))