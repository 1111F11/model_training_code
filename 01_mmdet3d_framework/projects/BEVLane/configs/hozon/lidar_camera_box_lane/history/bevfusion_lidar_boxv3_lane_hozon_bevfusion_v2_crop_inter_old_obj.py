_base_ = [
    '../_base_/head_box_lane/lidar_centerheadv3_lanehead_hozon_bevfusion_v2_crop_inter.py',
    '../_base_/dataset/dataset_loader_hozon_lidar_camera_box_lane_lidar.py',
    '../_base_/optimizer/optimizer.py'
]
# data_root='data/pickle/lidar'
# train_pkl='hozon_infos_train_cam_update.pkl'
# val_pkl = 'hozon_infos_val_cam_update.pkl'
# data_root = 'data/pickle/vision/obj_old'
# train_pkl = 'dzf_train_20230923_data_occlude_7v_resize_v1_v2_v3_wfix_class8/train_smallvehicle_3216797_trafficbarrier_1594416_pedestrian_645746_bigvehicle_637678_cone_613797_update.pkl'
# val_pkl = train_pkl
data_root = 'data/multimodal_data/trainval_pkl/trainval_pkl_obj'
train_pkl = 'train_obs1008/train_smallvehicle_208145_bicyclist_118002_bigvehicle_46943_trafficbarrier_28518_tricyclist_11175.pkl'
val_pkl = train_pkl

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