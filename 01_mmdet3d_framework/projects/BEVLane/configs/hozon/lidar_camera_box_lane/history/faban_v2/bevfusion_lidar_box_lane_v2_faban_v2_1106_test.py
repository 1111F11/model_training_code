'''
Description: 
version: 
Author: lengjing
Date: 2023-11-06 17:37:10
LastEditors: lengjing
LastEditTime: 2023-11-22 16:40:14
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/faban_v2/bevfusion_lidar_box_lane_v2_faban_v2_1106_test.py
'''
_base_ = [
    '../../_base_/head_box_lane/faban_v2/centerhead_lanehead_v3.py',
    '../../_base_/dataset/faban_v2/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_refine_v2.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

# data_root='data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231106'
# train_pkl='train_lidar_vision_obs1101_4d_class9_lane_hdmap_arrow_split_v102_fix.pkl'
# val_pkl='val_vision_obs1101_4d_class9_lane_arrow_split_v102.pkl'

# data_root='data/multimodal_data/pkl/pkl_bevlane_arrow_split_v102_1106/2023-09-06_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='train_normal_6644_fishbone_296.pkl'
# val_pkl='train_normal_6644_fishbone_296.pkl'

# data_root= 'data/multimodal_data/pkl/pkl_case/orin_1110_test_data_case_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='test_orin_1110_test.pkl'
# val_pkl=train_pkl
# data_root='data/pickle/combine_pkl/lidar_vision/obj/obj_vision/dzf_train_20231101_data_occlude_7v_resize_v1_v2_v3_wfix_class9_alldata'
# train_pkl='val_smallvehicle_42747_cone_24733_pedestrian_10037_bigvehicle_8186_bicyclist_8178.pkl'
# val_pkl=train_pkl

#### for model compare
# data_root='data/multimodal_data/pkl/pkl_case/orin_1110_1_v3_data_case_occlude_7v_resize_HozonDataLaneArrowSplit_V2'
# train_pkl='test_orin_1110_1_v3.pkl'
# val_pkl=train_pkl

data_root = 'data/multimodal_data/pkl/pkl_bevlane_arrow_split_v102_noroadedge_1113/2023-08-25_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
train_pkl = 'val_normal_178_stop_line_10_fishbone_4.pkl'
val_pkl = train_pkl

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_obj_occlude'
# train_pkl = 'arrow.pkl'
# val_pkl = train_pkl

# data_root = 'data/multimodal_data/pkl/pkl_hdmap_arrow_split_v103_roadedge_1117_fix/20230619_batch6_data_hdmap_occlude_7v_resize_HozonDataLaneArrowSplitEdge_V3'
# train_pkl = 'train_normal_3392_fishbone_467.pkl'
# val_pkl = 'train_normal_3392_fishbone_467.pkl'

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
# load_from='work_dirs/bevfusion_lidar_lane_v2_step2/epoch_110.pth'
load_from='work_dirs/bevfusion_lidar_lane_v2_hdmap/epoch_51.pth'
resume=False