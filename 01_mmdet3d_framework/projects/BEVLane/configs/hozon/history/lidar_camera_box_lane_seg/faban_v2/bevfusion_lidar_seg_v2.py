'''
Description: 
version: 
Author: lengjing
Date: 2023-11-03 22:16:34
LastEditors: lengjing
LastEditTime: 2023-11-03 22:21:20
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane_seg/faban_v2/bevfusion_lidar_seg_v2.py
'''
_base_ = [
    '../../_base_/head_box_lane_seg/faban_v2/seghead_only_v3.py',
    '../../_base_/dataset/faban_v2/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_refine_v2_seg.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)


data_root = 'data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split_v102/train_bevlane1023_arrow_split'
train_pkl = 'train_normal_220676_fishbone_8476_stop_line_5530_cross_guide_line_29x4.pkl'
val_pkl = 'val_normal_2381_fishbone_91_stop_line_64.pkl'

data_root = 'data/multimodal_data/pkl/pkl_bevlane_arrow_split_v102/2023-08-23_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
val_pkl = 'val_normal_56_fishbone_5_stop_line_1.pkl'
train_pkl = val_pkl

train_dataloader = dict(
    batch_size=6,
    dataset=dict(
        data_root=data_root,
        ann_file=train_pkl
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
# load_from='work_dirs/bevfusion_lane_2d/epoch_24.pth'
total_epochs = 110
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

find_unused_parameters = True
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
load_from='work_dirs/bevfusion_lidar_seg_v2/epoch_8.pth'
resume=False