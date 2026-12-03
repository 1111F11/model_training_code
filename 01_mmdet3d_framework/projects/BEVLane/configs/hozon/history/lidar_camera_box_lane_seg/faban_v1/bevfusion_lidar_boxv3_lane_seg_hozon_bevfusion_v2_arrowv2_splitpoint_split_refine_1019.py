_base_ = [
    '../../_base_/head_box_lane_seg/faban_v1/centerheadv3_lanehead_hdmaphead_hozon_bevfusion_v2_crop_inter_arrowv2_splitpoint_split_refine.py',
    '../../_base_/dataset/faban_v1/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_refine_seg.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)


# data_root='data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split/train_bevlane1013_arrow_split'
# train_pkl='train_normal_401700_crosswalk_30559_ignore_24398_fishbone_23418_stop_lane_18903.pkl'
# val_pkl='val_normal_4060_crosswalk_280_ignore_234_stop_lane_177_fishbone_168.pkl'
# val_pkl=train_pkl
# data_root='data/multimodal_data/pkl/pkl_obj/2023-08-06_data_4d_occlude_7v_resize_HozonDataObj'
# train_pkl='val_smallvehicle_20_bigvehicle_9_cone_7.pkl'
# val_pkl='val_smallvehicle_20_bigvehicle_9_cone_7.pkl'

# data_root='data/multimodal_data/pkl/pkl_bevlane_arrow_split/2023-08-25_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='train_normal_22560_fishbone_2412_crosswalk_1176_ignore_1130_stop_lane_706.pkl'
# val_pkl='val_normal_242_fishbone_34_crosswalk_19_stop_lane_13_ignore_12.pkl'
# data_root = "data/multimodal_data/pkl/pkl_bevlane_arrow_split"
# train_pkl = "2023-08-24_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit/train_normal_16997_ignore_2480_fishbone_1868_crosswalk_694_stop_line_391.pkl"
# val_pkl = "2023-08-24_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit/train_normal_16997_ignore_2480_fishbone_1868_crosswalk_694_stop_line_391.pkl"

# data_root="data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split/train_bevlane1023_arrow_split"
# train_pkl='train_normal_793148_crosswalk_50563_ignore_50157_fishbone_38809_stop_line_35196x2.pkl'
# val_pkl="val_normal_7798_crosswalk_492_ignore_485_fishbone_348_stop_line_341.pkl"

# data_root='data/multimodal_data/pkl/pkl_bevlane_arrow_split_test'
# train_pkl='2023-08-23_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit/val_normal_5_ignore_2.pkl'
# val_pkl=train_pkl
data_root='data/multimodal_data/pkl/pkl_bevlane_arrow_split'
train_pkl='2023-08-25_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit/train_normal_24072_fishbone_2421_ignore_1024_stop_line_716_cross_guide_line_5.pkl'
val_pkl=train_pkl

train_dataloader = dict(
    batch_size=8,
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
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
load_from='work_dirs/bevfusion_lidar_boxv3_lane_seg_hozon_bevfusion_v2_arrowv2_splitpoint_split_refine_1019/epoch_1.pth'
resume=False