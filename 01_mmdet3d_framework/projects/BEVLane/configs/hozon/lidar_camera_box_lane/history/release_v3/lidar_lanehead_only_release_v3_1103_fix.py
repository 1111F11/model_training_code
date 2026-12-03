'''
Description: Release V3, Add roadedge + hdmap
version: 
Author: lengjing
Date: 2023-11-03 16:37:33
LastEditors: lengjing
LastEditTime: 2023-11-07 16:46:21
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v3/lidar_lanehead_only_release_v3_1103_fix.py
'''
_base_ = [
    '../../_base_/head_box_lane/release_v3_1103/only_lanehead_release_v3_1103.py',
    '../../_base_/dataset/release_v3/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

# data_root='data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split_v102_1106/train_bevlane1106'
# train_pkl='train_normal_234530_fishbone_9076_stop_line_6516_cross_guide_line_35.pkl'
# val_pkl='val_normal_2514_fishbone_87_stop_line_85_cross_guide_line_2.pkl'
data_root='data/multimodal_data/test_data/pickle/2023-09-13-arrow_test_data/data_occlude_7v_resize_HozonDataLaneArrowSplit'
train_pkl='val_fishbone_4x20.pkl'
val_pkl=train_pkl

# data_root = 'data/multimodal_data/trainval_pkl/trainval_pkl_hdmap_arrow_split_v102_roadedge/train_bevlane1102_hdmap'
# train_pkl = 'train_normal_458931_fishbone_64418_stop_line_5.pkl'
# val_pkl = 'val_normal_4753_fishbone_607.pkl'
# data_root='data/multimodal_data/pkl/pkl_hdmap_arrow_split_v102_roadedge/20230531_batch1_data_hdmap_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='train_normal_1103_fishbone_758.pkl'
# # data_root = 'data/multimodal_data/pkl/pkl_hdmap_arrow_split_v102_roadedge/20230531_batch1_data_hdmap_occlude_7v_resize_HozonDataLaneArrowSplit'
# # train_pkl =  'train_normal_1103_fishbone_758.pkl'
# val_pkl = train_pkl

# data_root='data/multimodal_data/trainval_pkl/trainval_pkl_hdmap_4d'
# train_pkl='trainval_pkl_hdmap_arrow_split_v102_trainval_pkl_lane_arrow_split_v102.pkl'
# val_pkl='val_pkl_hdmap_arrow_split_v102_trainval_pkl_lane_arrow_split_v102.pkl'
# data_root = 'data/multimodal_data/test_data/pickle/2023-08-02_weilan_test_data/data_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='val_normal_3x10.pkl'
# val_pkl=train_pkl
# data_root = 'data/multimodal_data/trainval_pkl/trainval_pkl_hdmap_4d'
# data_root = 'data/multimodal_data/pkl/pkl_bevlane_arrow_split_v102_1106/2023-08-25_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl = 'val_normal_174_stop_line_10_fishbone_5.pkl'
# val_pkl = 'val_normal_174_stop_line_10_fishbone_5.pkl'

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
load_from='work_dirs/lidar_lanehead_only_release_v3_1103/epoch_58.pth'
resume=False