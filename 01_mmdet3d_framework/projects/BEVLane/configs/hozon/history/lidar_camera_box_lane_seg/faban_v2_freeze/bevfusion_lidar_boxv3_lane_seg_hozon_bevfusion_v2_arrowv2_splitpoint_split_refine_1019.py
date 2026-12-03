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
# data_root = "data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split"
# train_pkl = "train_bevlane1023_arrow_split_v1/train_normal_583593_crosswalk_44058_ignore_40253_fishbone_32391_stop_lane_28020.pkl"
# val_pkl = "train_bevlane1023_arrow_split_v1/val_normal_5667_crosswalk_432_ignore_359_fishbone_292_stop_lane_268.pkl"

data_root="data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split/train_bevlane1023_arrow_split"
# train_pkl="train_normal_690457_crosswalk_50707_ignore_48019_fishbone_36497_stop_lane_33508.pkl"
train_pkl='train_normal_690457_crosswalk_50707_ignore_48019_fishbone_36497_stop_lane_33508x5.pkl'
val_pkl="val_normal_6760_crosswalk_489_ignore_424_fishbone_332_stop_lane_325.pkl"

model = dict(
    train_backbone=False,
    train_bbox_head=False
)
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

find_unused_parameters = False
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_seg_hozon_bevfusion_v2_arrowv2_splitpoint_split_refine_1019/epoch_5.pth'
load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_step3/epoch_43.pth'
resume=False