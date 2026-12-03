'''
Description: Add occ head
version: V7
Author: lengjing
Date: 2023-12-11 13:37:52
LastEditors: lengjing
LastEditTime: 2024-01-09 10:29:32
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v6/no_oclude/lidar_centerhead_lanehead_release_v6_0101_step2_ped_up.py
'''

_base_ = [
    '../../../_base_/head_box_lane/release_v7_0204/centerhead_lanehead_occhead_release_v7_0204.py',
    '../../../_base_/dataset/release_v7/dataset_loader_hozon_lidar_camera_box_lane_occ.py',
    '../../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'], allow_failed_imports=False)

# data_root = 'data/lane_occ_objclass9_merged'
# train_pkl = 'train_merged_1887162.pkl'
# val_pkl = 'val_merged_6000.pkl'

data_root = 'data/hozon/QA-TEST_lengjing/trainval_pkl_obj/QA_test_20240109_lengjing_day'
train_pkl = 'train_smallvehicle_34011_cone_16816_bicycle_9179_bicyclist_8619_bigvehicle_7452.pkl'
# data_root='data/hozon/QA-TEST_lengjing/trainval_pkl_obj/QA_test_20240109_lengjing_night'
# train_pkl = 'train_smallvehicle_7038_cone_2852_bigvehicle_2327_waterhorse_1227_bicyclist_1052.pkl'
val_pkl = train_pkl

model = dict(
    test_cfg=dict(pts=dict(
        # min_radius=[4, 12, 10, 1, 0.85, 0.175],
        min_radius=[2, 12, 5, 0.2, 0.85, 2.0, 2.0]
)))

train_dataloader = dict(
    num_workers=2,
    batch_size=6,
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
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)
optim_wrapper = dict(
    # TODO Add Amp
    optimizer=dict(type='AdamW', lr=1e-5, weight_decay=0.01)) # 6e-4 -> 2e-4 -> 1e-4)
    
total_epochs = 20
# learning policy
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0 / 3,
        begin=0,
        end=2000,
        by_epoch=False),
    dict(
        type='CosineAnnealingLR',
        # TODO Figure out what T_max
        T_max=total_epochs,
        by_epoch=True,
        eta_min=1e-6
    )
]

val_evaluator = dict(
    type='HozonVisMetric',
    data_root=data_root,
    ann_file=data_root + '/' + val_pkl,
    backend_args=None)

# val_evaluator = dict(
#     type='HozonLaneObjMetric',
#     data_root=data_root,
#     ann_file=data_root + '/' + val_pkl,
#     backend_args=None)

test_evaluator = val_evaluator

find_unused_parameters = True
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=500))
custom_hooks = [dict(type='EMAHook', ema_type='ExponentialMovingAverage', momentum=0.0002)]
load_from='work_dirs/lidar_centerhead_lanehead_occhead_release_v7_0204_step1/20240219_152637_exp3/iter_11000.pth'
resume=False
