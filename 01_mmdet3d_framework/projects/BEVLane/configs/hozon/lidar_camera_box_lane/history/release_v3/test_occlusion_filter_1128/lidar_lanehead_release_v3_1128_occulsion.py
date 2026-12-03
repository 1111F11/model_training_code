'''
Description: Release V3, Add roadedge + hdmap + obj data, inferce obj based lane data
version: 
Author: lengjing
Date: 2023-11-03 16:37:33
LastEditors: lengjing
LastEditTime: 2023-12-06 09:27:04
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v3/test_occlusion_filter_1128/lidar_lanehead_release_v3_1128_occulsion.py
'''
_base_ = [
    '../../../_base_/head_box_lane/release_v3_1103/only_lanehead_release_v3_1120.py',
    '../../../_base_/dataset/release_v3/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge.py',
    '../../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_polygon'
# train_pkl = '4d_v102_1113_polygonx5.pkl'
# val_pkl = '4d_v102_1113_polygon.pkl'

data_root = 'data/multimodal_data/trainval_pkl/result_pkl_lengjing/combine_pkl'
train_pkl = 'train_lane_infer_obj_occlude.pkl'
val_pkl = 'val_lane_infer_obj_occlude.pkl'
val_pkl = train_pkl

# data_root = 'data/multimodal_data/trainval_pkl/result_pkl_lengjing/train_bevlane1120_noroadedge_noupdate1/'
# train_pkl = 'train_normal_87151_fishbone_4573_stop_line_3336_cross_guide_line_34_new_update_occlusion_filter.pkl'
# val_pkl = 'val_normal_976_stop_line_39_fishbone_30_new_update_occlusion_filter.pkl'

# data_root = 'data/multimodal_data/pkl/pkl_bevlane_arrow_split_v103_noroadedge_1130_test/produce_20231013_data_4d_occlude_7v_resize_HozonDataLaneArrowSplitNoEdge_V3'
# train_pkl = 'train_normal_22539_stop_line_1437_fishbone_1052_cross_guide_line_19_update.pkl'
# val_pkl = 'val_normal_225_stop_line_15_fishbone_8_update.pkl'

# data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231129_lane_obj_infer_v3/20231129_filter_obj_lane'
# train_pkl = '0_gt_lane_gt_obj.pkl'
# val_pkl = train_pkl


train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        data_root=data_root,
        ann_file=train_pkl
    )
)

val_dataloader = dict(
    batch_size=4,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)
test_dataloader = dict(
    batch_size=4,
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
val_evaluator = dict(
    data_root=data_root,
    ann_file=val_pkl)

test_evaluator = val_evaluator

find_unused_parameters = False
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1),
    logger=dict(type='LoggerHook', interval=50))
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
load_from='work_dirs/lidar_lanehead_release_v3_1128_occulsion/epoch_18.pth'
resume=True