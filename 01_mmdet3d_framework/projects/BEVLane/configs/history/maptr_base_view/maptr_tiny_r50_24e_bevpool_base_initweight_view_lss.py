_base_ = [
    '../maptr_base/custom_nus-3d.py',
    # '../../../../../configs/_base_/default_runtime.py'
    '../../../../configs/_base_/default_runtime.py'
]
custom_imports = dict(imports=['projects.BEVLane.lane'])
#
# plugin = True
# plugin_dir = 'projects/mmdet3d_plugin/'

# If point cloud range is changed, the models should also change their point
# cloud range accordingly
# point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
point_cloud_range = [-15.0, -30.0,-10.0, 15.0, 30.0, 10.0]
voxel_size = [0.15, 0.15, 20.0]
dbound=[1.0, 35.0, 0.5]




img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], bgr_to_rgb=True)

# For nuScenes we usually do 10-class detection
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
# map has classes: divider, ped_crossing, boundary
map_classes = ['divider', 'ped_crossing','boundary']
metainfo = dict(classes=class_names)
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
# bev_h_ = 50
# bev_w_ = 50
bev_h_ = 200
bev_w_ = 100
queue_length = 1 # each sequence contains `queue_length` frames.

model = dict(
    type='BEVFusionLane',
    use_grid_mask=False,
    video_test_mode=False,
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        mean=[0, 0, 0],
        std=[1, 1, 1],
        bgr_to_rgb=False),
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(3,),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='pytorch',
        pretrained='ckpts/resnet50-19c8e357.pth'),
    img_neck=dict(
        type='mmdet.FPN',
        in_channels=[2048],
        out_channels=_dim_,
        start_level=0,
        add_extra_convs='on_output',
        num_outs=_num_levels_,
        relu_before_extra_convs=True),
    view_transform=dict(
        type='LSSTransform',
        in_channels=_dim_,
        out_channels=_dim_,
        image_size=[480, 800],
        feature_size=[15,25],#15，25
        xbound=[point_cloud_range[0], point_cloud_range[3], voxel_size[0]],
        ybound=[point_cloud_range[1], point_cloud_range[4], voxel_size[1]],
        zbound=[point_cloud_range[2], point_cloud_range[5], voxel_size[2]],
        dbound=dbound,
        downsample=2),
    lane_head=dict(
        type='MapTRHeadBaseV2',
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
            rotate_prev_bev=True,
            use_shift=True,
            use_can_bus=True,
            embed_dims=_dim_,
            decoder=dict(
                type='MapTRDecoder',
                num_layers=6,
                return_intermediate=True,
                transformerlayers=dict(
                    type='DetrTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=_dim_,
                            num_heads=8,
                            dropout=0.1),
                         dict(
                            type='CustomMSDeformableAttention',
                            embed_dims=_dim_,
                            num_levels=1),
                    ],

                    feedforward_channels=_ffn_dim_,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')))),
        bbox_coder=dict(
            type='MapTRNMSFreeCoder',
            post_center_range=[-20, -35, -20, -35, 20, 35, 20, 35],
            # post_center_rangequeue_length=[-20, -35, -20, -35, 20, 35, 20, 35],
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


dataset_type = 'CustomNuScenesLocalMapDataset'
data_root = 'data/nuscenes/'
# data_root = 'data/nuscenes/v1.0-mini/'
train_pkl='bevfusion_nuscenes_infos_train.pkl'
val_pkl='bevfusion_nuscenes_infos_val.pkl'
val_pkl=train_pkl
# train_pkl='train.pkl'
# val_pkl='train.pkl'
map_anno='map_anno/map_anno_val.json'
data_prefix = dict(
    pts='samples/LIDAR_TOP',
    CAM_FRONT='samples/CAM_FRONT',
    CAM_FRONT_LEFT='samples/CAM_FRONT_LEFT',
    CAM_FRONT_RIGHT='samples/CAM_FRONT_RIGHT',
    CAM_BACK='samples/CAM_BACK',
    CAM_BACK_RIGHT='samples/CAM_BACK_RIGHT',
    CAM_BACK_LEFT='samples/CAM_BACK_LEFT',
    sweeps='sweeps/LIDAR_TOP')

file_client_args = dict(backend='disk')
backend_args = None


train_pipeline = [
    # dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='BEVLoadMultiViewImageFromFilesBase', to_float32=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.5]),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(
        type='Pack3DDetInputs',
        keys=[
            # 'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
            # 'gt_labels'
            'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
            'gt_labels'
        ],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans',
            'lidar_aug_matrix', 'num_pts_feats',
            'cam2ego', 'lidar2ego'
        ])
    # dict(type='DefaultFormatBundle3D', class_names=class_names),
    # dict(type='CustomCollect3D', keys=['gt_bboxes_3d', 'gt_labels_3d', 'img'])
]

test_pipeline = [
    # dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='BEVLoadMultiViewImageFromFilesBase', to_float32=True),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.5]),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(
        type='Pack3DDetInputs',
        keys=['img', 'points', 'gt_bboxes_3d', 'gt_labels_3d'],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'num_pts_feats',
            'cam2ego', 'lidar2ego'
    ])
            # dict(
            #     type='DefaultFormatBundle3D',
            #     class_names=class_names,
            #     with_label=False),
            # dict(type='CustomCollect3D', keys=['img'])
]

train_dataloader = dict(
    batch_size=4,
    num_workers=14,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=train_pkl,
        pipeline=train_pipeline,
        metainfo=metainfo,
        modality=input_modality,
        test_mode=False,
        data_prefix=data_prefix,
        use_valid_flag=True,
        bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes,
        # map_lane_shape_classes=map_lane_shape_classes,
        # map_lane_color_classes=map_lane_color_classes,
        # dataset_type=dataset_type,
        # code_size=code_size,
        # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
        # and box_type_3d='Depth' in sunrgbd and scannet dataset.
        box_type_3d='LiDAR'))

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        test_mode=False,
        is_vis_on_test=True,
        data_prefix=data_prefix,
        metainfo=metainfo,
        data_root=data_root,
        ann_file=val_pkl,
        map_ann_file=data_root + map_anno,
        pipeline=test_pipeline,  
        bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes,
        # map_lane_shape_classes=map_lane_shape_classes,
    #  map_lane_color_classes=map_lane_color_classes,
        modality=input_modality,
        # dataset_type=dataset_type,
        # code_size=code_size,
        box_type_3d='LiDAR',
        backend_args=backend_args))
test_dataloader = val_dataloader
val_evaluator = dict(
    type='NuScenesMetric',
    data_root=data_root,
    ann_file=data_root + 'nuscenes_infos_val.pkl',
    metric='bbox',
    backend_args=backend_args)
val_cfg = dict()
test_cfg = dict()
test_evaluator = val_evaluator
optim_wrapper = dict(
    # TODO Add Amp
    # type='AmpOptimWrapper',
    # loss_scale='dynamic',
    optimizer=dict(type='AdamW', lr=6e-4, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={
        'img_backbone': dict(lr_mult=0.1),
    }),
    clip_grad=dict(max_norm=35, norm_type=2))

total_epochs = 24
# learning policy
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
        T_max=total_epochs,
        by_epoch=True,
    )
]

train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
# train_cfg = dict(max_epochs=num_epochs, val_interval=num_epochs)
val_cfg = dict()
test_cfg = dict()
find_unused_parameters = True
resume = False
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))