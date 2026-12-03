_base_ = [
    '../../_base_/head_box_lane/faban_v2/only_lanehead_v3.py',
    '../../_base_/dataset/faban_v2/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_refine_v2.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)


# data_root='data/multimodal_data/trainval_pkl/trainval_pkl_lane_arrow_split_v102/train_bevlane1023_arrow_split'
# train_pkl='train_normal_220676_fishbone_8476_stop_line_5530_cross_guide_line_29x4.pkl'
# val_pkl='val_normal_2357_fishbone_90_stop_line_64.pkl'

data_root='data/multimodal_data/trainval_pkl/trainval_pkl_hdmap_arrow_split_v102/train_bevlane1102_hdmap'
train_pkl='train_normal_458931_fishbone_64418_stop_line_5.pkl'
val_pkl='train_normal_458931_fishbone_64418_stop_line_5.pkl'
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
load_from='work_dirs/bevfusion_lidar_lane_v2/epoch_48.pth'
resume=False