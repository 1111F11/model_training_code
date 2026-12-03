_base_ = [
    '../../_base/bevfusion_lidar-cam_voxel004_second_secfpn_8xb4-cyclic-20e_nus-3d_y16_resize08_identy.py',
]
custom_imports = dict(imports=[
    'projects.BEVFusion.bevfusion',
    'projects.BEVLane.lane'])
point_cloud_range = [-16.0, -54.0, -5.0, 16.0, 54.0, 3.0] #(x,y,z)
post_center_range = [-26.0, -64.0, -15.0, 26.0, 64.0, 13.0]
xbound=[-16.0, 16.0, 0.16] #[0.04, 0.075, 0.2] [-16.0, -54.0, -5.0, 16.0, 54.0, 3.0] #(x,y,z)
ybound=[-54.0, 54.0, 0.3]
zbound=[-10.0, 10.0, 20.0]
voxel_size = [0.02, 0.0375, 0.2] #(800,1440)
# bev_h_ = int((xbound[2] - xbound[1]) / xbound[3]) #300
# bev_w_ = int((ybound[2] - ybound[1]) / ybound[3]) #360
bev_h_ = 360 #300
bev_w_ = 200 #360
# For nuScenes we usually do 10-class detection
dataset_type = 'CustomNuScenesLocalMapDataset'
# data_root = 'data/nuscenes/'
train_pkl='bevfusion_nuscenes_infos_train.pkl'
val_pkl='bevfusion_nuscenes_infos_val.pkl'
map_anno='map_anno/map_anno_val.json'

# map has classes: divider, ped_crossing, boundary
map_lane_type_classes = ['divider', 'ped_crossing','boundary']
num_map_lane_type_classes = len(map_lane_type_classes)
fixed_ptsnum_per_gt_line = 20 # now only support fixed_pts > 0
fixed_ptsnum_per_pred_line = 20
eval_use_same_gt_sample_num_flag=True
num_map_classes = len(map_lane_type_classes)
sample_dist=1
code_size=2

_dim_ = 256
in_channels=512
hidden_channel=256
_pos_dim_ = _dim_//2
_ffn_dim_ = _dim_*2
_num_levels_ = 1

embed_dims=256
num_heads=4
num_layers=3
model = dict(
    type='BEVFusionLane',
    lane_head=dict(
        type='MapTRHead',
        use_lidar=True,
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
        in_channels=in_channels,
        hidden_channel=hidden_channel,
        sync_cls_avg_factor=True,
        with_box_refine=True,
        as_two_stage=False,
        code_size=2,
        code_weights=[1.0, 1.0, 1.0, 1.0],
        embed_dims=embed_dims,
        num_decoder_layers=num_layers,
        transformer=dict(
            type='MapTRPerceptionTransformer',
            embed_dims=embed_dims,
            decoder=dict(
                type='MapTRDecoder',
                num_layers=num_layers,
                return_intermediate=True,
                transformerlayers=dict(
                    type='MaptrTransformerDecoderLayer',
                    cross_atten_type='MultiheadAttention',
                    self_attn_cfg=dict(embed_dims=_dim_, num_heads=num_heads, dropout=0.1,batch_first=False),
                    cross_attn_cfg=dict(embed_dims=_dim_, num_heads=num_heads, dropout=0.1, batch_first=False),
                    ffn_cfg=dict(
                        embed_dims=_dim_,
                        feedforward_channels=_ffn_dim_,
                        # num_fcs=2,
                        ffn_drop=0.1,
                    ),
                    norm_cfg=dict(type='LN')),
            )),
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
            loss_weight=8.0),
        loss_bbox=dict(type='mmdet.L1Loss', loss_weight=0.0),
        loss_iou=dict(type='mmdet.GIoULoss', loss_weight=0.0),
        loss_pts=dict(type='mmdet.L1Loss', 
                      loss_weight=20.0),
        loss_dir=dict(type='PtsDirCosLoss', loss_weight=0.005),
        # model training and testing settings
        train_cfg=dict(
            assigner=dict(
                type='MapTRAssigner',
                cls_cost=dict(type='mmdet.FocalLossCost', weight=8.0),
                reg_cost=dict(type='BevLane_1_BBoxL1Cost', weight=0.0, box_format='xywh'),
                # reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
                # iou_cost=dict(type='IoUCost', weight=1.0), # Fake cost. This is just to make it compatible with DETR head.
                iou_cost=dict(type='BevLane_1_IoUCost', iou_mode='giou', weight=0.0),
                pts_cost=dict(type='OrderedPtsL1Cost', 
                        weight=20),
                pc_range=point_cloud_range))))

train_dataloader = dict(
    batch_size=2,
    num_workers=14,
    dataset=dict(
        dataset=dict(
            type=dataset_type,
            ann_file=train_pkl,
            bev_size=(bev_h_, bev_w_),
            pc_range=point_cloud_range,
            fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
            eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
            padding_value=-10000,
            map_classes=map_lane_type_classes)))

val_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        # ann_file=val_pkl,
        ann_file=train_pkl,
        bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_lane_type_classes))

optim_wrapper = dict(
    # TODO Add Amp
    # type='AmpOptimWrapper',
    # loss_scale='dynamic',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={
        'img_backbone': dict(lr_mult=0.1),
    }),
    clip_grad=dict(max_norm=35, norm_type=2))

num_epochs = 50

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0 / 3,
        begin=0,
        end=500,
        by_epoch=False),
    dict(
        type='CosineAnnealingLR',
        # TODO Figure out what T_max
        T_max=num_epochs,
        by_epoch=True,
    )
]
train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=num_epochs)
find_unused_parameters = False
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
# load_from='work_dirs/bevfusion_lidar-cam_lane_nusc_fullatten_voxel004_y16_resize08_identy_objloss0/epoch_12.pth'
