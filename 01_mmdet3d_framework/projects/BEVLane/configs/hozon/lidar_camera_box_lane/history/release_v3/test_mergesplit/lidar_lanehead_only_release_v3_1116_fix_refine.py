'''
Description: Release V3, Add roadedge + hdmap
version: 
Author: lengjing
Date: 2023-11-03 16:37:33
LastEditors: lengjing
LastEditTime: 2023-11-17 16:36:02
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v3/test_mergesplit/lidar_lanehead_only_release_v3_1116_fix_refine.py
'''
_base_ = [
    '../../../_base_/head_box_lane/release_v3_1103/only_lanehead_release_v3_1115_fix_refine.py',
    '../../../_base_/dataset/release_v3/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge.py',
    '../../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_polygon'
# train_pkl = '4d_v102_1113_polygonx5.pkl'
# val_pkl = '4d_v102_1113_polygon.pkl'
# data_root = 'data/multimodal_data/trainval_pkl/pkl_hdmap_arrow_split_v103_roadedge_1116/train_bevlane1116_hdmap_roadedge'
# train_pkl = 'train_normal_490884_fishbone_74196_stop_line_7.pkl'
# val_pkl = 'val_normal_5071_fishbone_730.pkl'

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_merge_split'
# train_pkl = 'hdmap_v103_1116.pkl'
# val_pkl = train_pkl

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_two_line/20230708_batch10_data_hdmap_occlude_7v_resize_HozonDataLaneArrowSplitEdge_V3'
# train_pkl='val_normal_5.pkl'
# val_pkl=train_pkl

data_root = 'data/multimodal_data/pkl/pkl_bevlane_arrow_split_v102_noroadedge_1113/2023-08-23_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
train_pkl = 'val_normal_53_fishbone_1.pkl'
val_pkl =  train_pkl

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
# load_from='work_dirs/lidar_lanehead_only_release_v3_1115_fix_refine/epoch_1.pth'
load_from = 'work_dirs/lidar_lanehead_only_release_v3_1103_fix_hd/epoch_22.pth'
resume=False