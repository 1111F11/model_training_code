'''
Description: Release V3, Add roadedge + hdmap
version: 
Author: lengjing
Date: 2023-11-03 16:37:33
LastEditors: lengjing
LastEditTime: 2023-11-15 09:14:32
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v3/lidar_centerhead_lanehead_release_v3_1113.py
'''
_base_ = [
    '../../_base_/head_box_lane/release_v3_1103/centerhead_lanehead_release_v3_1113.py',
    '../../_base_/dataset/release_v3/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

data_root='data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231113_release_v3'
train_pkl='train_lidar_vision_obs1101_4d_class9_lane_hdmap_arrow_split_v102_roadedge_1113.pkl'
val_pkl='val_vision_obs1101_4d_class9_lane_arrow_split_v102.pkl'

# data_root='data/multimodal_data/pkl/pkl_bevlane_arrow_split_v102_noroadedge_1113/2023-08-02_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='val_normal_7_fishbone_3.pkl'
# val_pkl=train_pkl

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
load_from='work_dirs/lidar_centerhead_lanehead_release_v3_1113/epoch_7.pth'
resume=False