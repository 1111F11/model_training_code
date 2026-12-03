'''
Description: Lane point output is occlusion filter
version: V6
Author: lengjing
Date: 2023-12-11 13:37:52
LastEditors: lengjing
LastEditTime: 2024-01-12 11:12:04
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_sub_v1/lidar_centerhead_only_camera_s1.py
'''
_base_ = [
    '../../_base_/head_box_lane/release_sub_v1/centerhead_lanehead_occhead_release_sub_v1_0119.py',
    '../../_base_/dataset/release_sub_v1/dataset_loader_hozon_lidar_camera_box_lane_occ.py',
    '../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=[
        'projects.BEVFusion.bevfusion',
        'projects.BEVLane.lane',
        'projects.BEVObj.bevobj',
        'projects.BEVSeg.bevseg',
    ],
    allow_failed_imports=False,
)

data_root = 'data/merged_lane_occ_objclass16/train_0506'
val_pkl = 'val_lane_obj_occ.pkl'
train_pkl = val_pkl

model = dict(
    test_cfg=dict(
        pts=dict(
            # min_radius=[4, 12, 10, 1, 0.85, 0.175],
            # min_radius=[2, 12, 5, 0.2, 0.85, 2.0, 2.0, 2.0]
            min_radius=[2.0, 4.0, 0.8, 0.5, 0.8, 0.2, 2.0, 2.0]
        )
    ),
    train_bbox_head=True,
    train_lane_head=True,
    train_seg_head=True
)

train_batch_size=9
train_dataloader = dict(
    num_workers=4,
    prefetch_factor=2,
    batch_size=train_batch_size,
    sampler=dict(type='SliceDefaultSampler', shuffle=True),
    dataset=dict(
        data_root=data_root,
        ann_file=train_pkl,
        lazy_init=True,
        serialize_data=False,
        lazy_init_cfg=dict(
            batch_size=train_batch_size,
            base_length=6000000,
            task_sequence=['object', 'lane', 'occ'],    
            object_anno_file='slice_data/object_anno_file.pkl',
            lane_anno_file='slice_data/lane_anno_file.pkl',
            occ_anno_file='slice_data/occ_anno_file.pkl',
        )
    )
)

val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)

test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)

T_max = 10
total_epochs = T_max
backbone_lr_mult = 1.0
optim_wrapper = dict(
    optimizer=dict(type="AdamW", lr=2e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    paramwise_cfg=dict(
        custom_keys=dict(
            img_backbone=dict(lr_mult=backbone_lr_mult),
            img_neck=dict(lr_mult=backbone_lr_mult),
            view_transform=dict(lr_mult=backbone_lr_mult),
            pts_voxel_encoder=dict(lr_mult=backbone_lr_mult),
            pts_backbone=dict(lr_mult=backbone_lr_mult),
            fusion_layer=dict(lr_mult=backbone_lr_mult),
            fusion_backbone=dict(lr_mult=backbone_lr_mult),
            pts_neck=dict(lr_mult=backbone_lr_mult),
            lane_head=dict(lr_mult=1.0),
            seg_head=dict(lr_mult=1.0),
            pts_bbox_head=dict(lr_mult=1.0)
        )
    )
)
# learning policy
param_scheduler = [
    # dict(type='ExponentialLR', gamma=1.01, by_epoch=False, begin=0),
    dict(type='LinearLR', by_epoch=False, start_factor=1.0 / 3, begin=0, end=500),
    dict(
        type="CosineAnnealingLR",
        by_epoch=True,
        convert_to_iter_based=True,
        T_max=T_max,
        eta_min=1e-6,
    ),
]

# val_evaluator = dict(
#     type='HozonVisMetric',
#     data_root=data_root,
#     ann_file=data_root + '/' + val_pkl,
#     classes=['smallvehicle','bigtruck','middletruck','minitruck','bigbus','middlebus','minibus',
#      'bicycle','emotorbicycle','cyclist','emotorbicyclist','pedestrian','tricyclist', 'cone', 'waterhorse','crashbarrels'],
#     config_path='projects/BEVObj/datasets/config/detection_hozon_v4_class16.json',
#     backend_args=None)

val_evaluator = dict(
    type='HozonLaneObjMetric',
    data_root=data_root,
    ann_file=data_root + '/' + val_pkl,
    backend_args=None)

test_evaluator = val_evaluator

find_unused_parameters = True
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50), 
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=500)
)
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
custom_hooks = [dict(type='EMAHook', ema_type='MomentumAnnealingEMA', begin_iter=500, momentum=0.0002, gamma=100, interval=1)]
load_from = 'work_dirs/lidar_centerhead_lanehead_occhead_lidar_camera_0119/iter_2500.pth'
resume = False
