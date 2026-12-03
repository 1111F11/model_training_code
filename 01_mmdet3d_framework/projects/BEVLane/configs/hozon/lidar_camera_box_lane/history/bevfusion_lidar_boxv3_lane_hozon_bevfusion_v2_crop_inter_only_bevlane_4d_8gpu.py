_base_ = [
    '../_base_/head_box_lane/lidar_centerheadv3_lanehead_hozon_bevfusion_v2_crop_inter.py',
    '../_base_/dataset/dataset_loader_hozon_lidar_camera_box_lane_lidar.py',
    '../_base_/optimizer/optimizer.py'
]
# data_root = 'data/multimodal_data/trainval_pkl/trainval_pkl_lane/train_bevlane1008'
# train_pkl = 'train_normal_400639_fishbone_23206_stop_lane_18847_merge_diversion_14453_split_diversion_12506.pkl'
# val_pkl = 'val_normal_4028_fishbone_178_stop_lane_175_merge_diversion_135_split_diversion_116.pkl'

data_root = 'data/multimodal_data/pkl/pkl_bevlane'
val_pkl = '2023-09-16_data_4d_occlude_7v_resize_HozonDataLane/train_normal_48203_stop_lane_2779_fishbone_2277_merge_diversion_1421_split_diversion_1309.pkl'
train_pkl = val_pkl

custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

train_dataloader = dict(
    batch_size=10,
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
load_from='work_dirs/bevfusion_lidar_box_lane_hozon_bevfusion_v2_crop_inter_emptylidar/epoch_110.pth'
resume=False