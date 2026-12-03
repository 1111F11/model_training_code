_base_ = [
    '../../_base_/head_box_lane/faban_v1/lidar_centerheadv3_lanehead_hozon_bevfusion_v2_crop_inter_arrowv2_splitpoint_split_refine.py',
    '../../_base_/dataset/faban_v1/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_refine.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)


# data_root='data/pickle/combine_pkl/lidar_vision/bevlane'
# train_pkl = 'train_bevlane1008cross_bevlaneclean.pkl'
# val_pkl = 'val_normal_4042_crosswalk_280_ignore_229_stop_lane_175_fishbone_168.pkl'
# data_root='data/multimodal_data/pkl/pkl_bevlane/2023-09-15_data_4d_occlude_7v_resize_HozonDataLane'
# train_pkl='train_normal_36059_crosswalk_2695_ignore_2071_fishbone_1935_stop_lane_1608.pkl'
# data_root ='data/multimodal_data/pkl/pkl_bevlane/2023-08-28_data_4d_occlude_7v_resize_HozonDataLane'
# train_pkl='train_normal_24387_crosswalk_3076_stop_lane_1754_ignore_1048_cross_guide_line_617.pkl'
# val_pkl=train_pkl
# data_root='data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split/train_bevlane1013_arrow_split'
# train_pkl='train_.pkl'
# val_pkl = 'val_.pkl'
# train_pkl='train_normal_401700_crosswalk_30559_ignore_24398_fishbone_23418_stop_lane_18903.pkl'
# val_pkl='val_normal_4060_crosswalk_280_ignore_234_stop_lane_177_fishbone_168.pkl'
# val_pkl=train_pkl

# data_root='data/multimodal_data/pkl/pkl_bevlane_arrow_split/2023-08-02_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl = 'train_normal_304_ignore_160_fishbone_45.pkl'
# val_pkl=train_pkl

# data_root='data/multimodal_data/pkl/pkl_obj/2023-08-06_data_4d_occlude_7v_resize_HozonDataObj'
# train_pkl='val_smallvehicle_20_bigvehicle_9_cone_7.pkl'
# val_pkl='val_smallvehicle_20_bigvehicle_9_cone_7.pkl'

# data_root='data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split/train_bevlane1023_arrow_split'
# train_pkl='train_normal_690457_crosswalk_50707_ignore_48019_fishbone_36497_stop_lane_33508x5.pkl'
# val_pkl='val_normal_6760_crosswalk_489_ignore_424_fishbone_332_stop_lane_325.pkl'

data_root="data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split/train_bevlane1023_arrow_split"
train_pkl='train_normal_793148_crosswalk_50563_ignore_50157_fishbone_38809_stop_line_35196x2.pkl'
val_pkl="val_normal_7798_crosswalk_492_ignore_485_fishbone_348_stop_line_341.pkl"
model = dict(
    train_backbone=False,
    train_bbox_head=False
)
train_dataloader = dict(
    batch_size=20,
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

optim_wrapper = dict(
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0),
            'img_neck': dict(lr_mult=0),
            'view_transform': dict(lr_mult=0),
            'pts_backbone': dict(lr_mult=0),
            'pts_neck': dict(lr_mult=0),
            'pts_bbox_head': dict(lr_mult=0.0)
        }))
find_unused_parameters = True
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_arrowv2_splitpoint_split_refine_1019_freeze/epoch_1.pth'
resume=False