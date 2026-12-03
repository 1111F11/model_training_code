'''
Description: depth supervised
version: V7
Author: lengjing
Date: 2023-12-11 13:37:52
LastEditors: lengjing
LastEditTime: 2023-12-22 22:36:25
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v7/lidar_centerhead_lanehead_release_v7_1222_depth.py
'''

_base_ = [
    '../../_base_/head_box_lane/release_v7_1222/centerhead_lanehead_release_v7_1222.py',
    '../../_base_/dataset/release_v7/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge_depth.py',
    '../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'], allow_failed_imports=False)

data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231212_exp_occlude/step4_occlusion_filter_combine'
train_pkl = 'step4_combine_lane_obj.pkl'
val_pkl = 'train_smallvehicle_9840_cone_5411_bigvehicle_2662_bicyclist_760_bicycle_705.pkl'


# data_root = 'data/hozon/trainval_pkl_obj/train_20231102_data_bevfusion_7v_resize_v0'
# train_pkl='val_smallvehicle_25461_bicyclist_9483_bigvehicle_4779_trafficbarrier_3990_pedestrian_1230.pkl'
# val_pkl=train_pkl

# data_root = 'data/hozon_data/pkl/20220926_82_special_car_data_occlude_7v_resize_HozonDataVisObj'
# train_pkl = 'val_smallvehicle_677_cone_257_bicyclist_73_pedestrian_64_bigvehicle_52.pkl'
# val_pkl = train_pkl

# data_root = 'data/hozon/pkl/20230802_data_occlude_7v_resize_HozonDataObj'
# train_pkl = 'val_smallvehicle_12_cone_9_bigvehicle_7.pkl'
# val_pkl = 'val_smallvehicle_12_cone_9_bigvehicle_7.pkl'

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
sub_lr = 0.1
custom_keys={
   'img_backbone': dict(lr_mult=sub_lr, decay_mult=1.0)
}
# load_from='work_dirs/bevfusion_lane_2d/epoch_24.pth'
optim_wrapper = dict(
    # TODO Add Amp
    optimizer=dict(type='AdamW', lr=4e-4, weight_decay=0.01), # 6e-4 -> 2e-4 -> 1e-4
    paramwise_cfg=dict(custom_keys=custom_keys))
    
total_epochs = 50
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
    type='HozonVisMetric', #HozonVisMetric,HozonMetric
    data_root=data_root,
    ann_file=data_root + '/' + val_pkl,
    backend_args=None)

# val_evaluator = dict(
#     type='HozonLaneObjMetric', #HozonVisMetric,HozonMetric
#     data_root=data_root,
#     ann_file=data_root + '/' + val_pkl,
#     backend_args=None)

test_evaluator = val_evaluator

find_unused_parameters = False
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
# load_from='work_dirs/lidar_centerhead_lanehead_release_v4_1206_finetune_newdata_lanelr_objdata/epoch_1.pth'
load_from='work_dirs/lidar_centerhead_lanehead_release_v6_1220_occlude_radius1/epoch_7.pth'
resume=False