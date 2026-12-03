'''
Description: For each lane, output point label and point attr
version: V4.0
Author: lengjing
Date: 2023-11-08 14:42:34
LastEditors: lengjing
LastEditTime: 2023-11-14 14:40:23
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v4/lidar_lanehead_only_release_v4_1108_test.py
'''
_base_ = [
    '../../_base_/head_box_lane/release_v4_1108/only_lanehead_release_v4_1108.py',
    '../../_base_/dataset/release_v4/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge_pointattr.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

# data_root='data/multimodal_data/pkl/pkl_bevlane_arrow_split_v102_pointattr_1108/2023-08-23_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='val_normal_53_fishbone_1.pkl'
# val_pkl='val_normal_53_fishbone_1.pkl'

# data_root = 'data/multimodal_data/trainval_pkl/pkl_bevlane_arrow_split_v102_pointattr_1108/train_bevlane1106'
# train_pkl = 'train_normal_232447_fishbone_8871_stop_line_6511_cross_guide_line_35.pkl'
# val_pkl = 'val_normal_2522_stop_line_90_fishbone_73_cross_guide_line_2.pkl'

data_root = 'data/multimodal_data/pkl/pkl_test/pkl_change_normal_fish'
train_pkl = 'normal_fish_point_only.pkl'
val_pkl = train_pkl

train_dataloader = dict(
    batch_size=10,
    dataset=dict(
        data_root=data_root,
        ann_file=train_pkl
    )
)

val_dataloader = dict(
    batch_size=10,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)
test_dataloader = dict(
    batch_size=10,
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

find_unused_parameters = False
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
# load_from='work_dirs/lidar_lanehead_only_release_v4_1108/epoch_110.pth'
load_from = 'work_dirs/lidar_lanehead_only_release_v4_1108_new/epoch_5.pth'
resume=False