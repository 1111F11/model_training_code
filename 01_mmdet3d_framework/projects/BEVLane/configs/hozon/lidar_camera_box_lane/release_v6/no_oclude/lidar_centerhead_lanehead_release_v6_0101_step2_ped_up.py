'''
Description: Lane point output is occlusion filter
version: V6
Author: lengjing
Date: 2023-12-11 13:37:52
LastEditors: lengjing
LastEditTime: 2024-01-09 10:29:32
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v6/no_oclude/lidar_centerhead_lanehead_release_v6_0101_step2_ped_up.py
'''

_base_ = [
    '../../../_base_/head_box_lane/release_v6_1220/centerhead_lanehead_release_v6_1220_circle.py',
    '../../../_base_/dataset/release_v5/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge_v5.py',
    '../../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'], allow_failed_imports=False)

# data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231230_relsease_v6/step4_combine_resample_lane'
# train_pkl = 'step4_obj_lane_lidar.pkl'
# val_pkl = 'train_smallvehicle_9840_cone_5411_bigvehicle_2662_bicyclist_760_bicycle_705.pkl'
# train_pkl = val_pkl

data_root = 'data/seq_data_lane/pkl/pkl_lane/test_seq_data_lane_occlude_7v_resize_HozonDataLaneArrowSplitNoEdge_V3'
train_pkl = 'train_normal_3043_stop_line_606.pkl'
val_pkl = 'train_normal_3043_stop_line_606.pkl'
train_pkl = val_pkl
model = dict(
    test_cfg=dict(pts=dict(
        # min_radius=[4, 12, 10, 1, 0.85, 0.175],
        min_radius=[2, 12, 5, 0.2, 0.85, 2.0,2.0]
)))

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
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)
optim_wrapper = dict(
    # TODO Add Amp
    optimizer=dict(type='AdamW', lr=6e-5, weight_decay=0.01)) # 6e-4 -> 2e-4 -> 1e-4)
    
total_epochs = 30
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
# load_from='work_dirs/lidar_centerhead_lanehead_release_v4_1206_finetune_newdata_lanelr_objdata/epoch_1.pth'
load_from='work_dirs/lidar_centerhead_lanehead_release_v6_1230_step1_circle/epoch_8.pth'
resume=False