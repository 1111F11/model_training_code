'''
Description: seq 
version: V1
Author: lengjing
Date: 2023-12-11 13:37:52
LastEditors: lengjing
LastEditTime: 2024-01-09 10:29:32
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v6/no_oclude/lidar_centerhead_lanehead_release_v6_0101_step2_ped_up.py
'''

_base_ = [
    '../../../_base_/head_box_lane/exp/exp_seq_0116/lanehead_v6_0125.py',
    '../../../_base_/dataset/exp/exp_seq/dataset_loader_hozon_lidar_camera_lane_seq.py',
    '../../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'], allow_failed_imports=False)

# data_root = 'data/seq_data_obj/trainval_pkl/pkl_obj/pkl_obj_0122/train_test'
# train_pkl = 'train_smallvehicle_3207_cone_888_bigvehicle_419_pedestrian_395_bicyclist_183.pkl'
# val_pkl = 'train_bigvehicle_185_smallvehicle_40.pkl'

# data_root = 'data/seq_data_lane_v2/pkl/pkl_lane/pkl_lane_0124/produce_20231019_seq_data_lane_v2_occlude_7v_resize_HozonDataLaneSeq'
# train_pkl = 'train_normal_2952_stop_line_246.pkl'
# val_pkl = 'train_normal_2952_stop_line_246.pkl'

# data_root = 'data/pickle/combine_pkl/seq/seq_obj_lane'
# train_pkl = 'seq_obj_lane.pkl'
# val_pkl = 'seq_obj_lane.pkl'

data_root = 'data/seq_data_lane_v2/pkl/pkl_lane/pkl_lane_0124/produce_20231019_seq_data_lane_v2_occlude_7v_resize_HozonDataLaneSeq'
train_pkl = 'train_normal_2952_stop_line_246.pkl'
val_pkl = train_pkl

model = dict(
    test_cfg=dict(pts=dict(
        # min_radius=[4, 12, 10, 1, 0.85, 0.175],
        min_radius=[2, 12, 5, 0.2, 0.85, 2.0,2.0]
)))

train_dataloader = dict(
    batch_size=2,
    dataset=dict(
        data_root=data_root,
        ann_file=train_pkl,
        queue_length=7,
    )
)

val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl,
        queue_length=7,
    )
)
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)
optim_wrapper = dict(
    # TODO Add Amp
    optimizer=dict(type='AdamW', lr=2e-5, weight_decay=0.01)) # 6e-4 -> 2e-4 -> 1e-4)
    
total_epochs = 50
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
# load_from='work_dirs/lidar_centerhead_lanehead_release_v6_0101_step2_ped_up/epoch_30.pth'
load_from='work_dirs/lidar_centerhead_lanehead_release_v6_0101_step2_ped_up/epoch_30.pth'
resume=False