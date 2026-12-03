_base_ = [
    '../../_base_/head_box_lane/lidar_centerheadv3_lanehead_hozon_bevfusion_v2_crop_inter.py',
    '../../_base_/dataset/dataset_loader_hozon_lidar_camera_box_lane_lidar.py',
    '../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

# data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane_4d_old'
# train_pkl = 'train_obj_old_bevlane1008_obs1008_bevlaneclean.pkl'
# val_pkl = 'val_lane_obj_lidar_v2_bevlane1008_obs1008.pkl'

data_root = 'data/multimodal_data/pkl/pkl_bevlane/2023-09-11_data_4d_occlude_7v_resize_HozonDataLane'
train_pkl = 'train_normal_41573_crosswalk_4178_stop_lane_2285_ignore_1748_fishbone_1677.pkl'
val_pkl = 'train_normal_41573_crosswalk_4178_stop_lane_2285_ignore_1748_fishbone_1677.pkl'
# data_root = 'data/pickle/vision/bevlane_old/manu_label'
# train_pkl = 'trainval_clean_0724_0913_0914_7v.pkl'
# val_pkl = 'trainval_clean_0724_0913_0914_7v.pkl'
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
optim_wrapper = dict(
    paramwise_cfg=dict(
        custom_keys={
            'lane_head': dict(lr_mult=0.01)
        }))
find_unused_parameters = False
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d/epoch_24.pth'
resume=False