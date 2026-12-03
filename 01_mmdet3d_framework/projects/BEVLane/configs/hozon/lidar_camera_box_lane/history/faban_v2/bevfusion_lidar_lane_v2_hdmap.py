'''
Description: 
version: 
Author: lengjing
Date: 2023-11-04 09:05:38
LastEditors: lengjing
LastEditTime: 2023-11-06 15:59:00
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/faban_v2/bevfusion_lidar_lane_v2_hdmap.py
'''
_base_ = [
    '../../_base_/head_box_lane/faban_v2/only_lanehead_v4.py',
    '../../_base_/dataset/faban_v2/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_refine_v2.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)


# data_root='data/multimodal_data/trainval_pkl/trainval_pkl_hdmap_4d'
# train_pkl='trainval_pkl_hdmap_arrow_split_v102_trainval_pkl_lane_arrow_split_v102.pkl'
# val_pkl='val_pkl_hdmap_arrow_split_v102_trainval_pkl_lane_arrow_split_v102.pkl'


# data_root='data/multimodal_data/pkl/pkl_bevlane_arrow_split_v102/2023-08-23_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='val_normal_56_fishbone_5_stop_line_1.pkl'
# val_pkl='val_normal_56_fishbone_5_stop_line_1.pkl'

# data_root = 'data/multimodal_data/trainval_pkl/trainval_pkl_hdmap_arrow_split_v102_roadedge/train_bevlane1102_hdmap'
# train_pkl = 'train_normal_458931_fishbone_64418_stop_line_5.pkl'
# val_pkl = 'val_normal_4753_fishbone_607.pkl'

data_root = 'data/pickle/combine_pkl/lidar_vision/obj/obj_4d/train_obs1101'
train_pkl='val_smallvehicle_5674_bicyclist_1477_cone_1130_bigvehicle_1094_bicycle_565.pkl'
val_pkl=train_pkl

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
load_from='work_dirs/bevfusion_lidar_lane_v2_step2/epoch_110.pth'
resume=False