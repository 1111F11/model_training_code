'''
Description: Change lidar backbone
version: V5
Author: lengjing
Date: 2023-12-11 13:37:52
LastEditors: lengjing
LastEditTime: 2023-12-14 14:00:03
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v6/occlude/lidar_centerhead_lanehead_release_v6_1212_occlude.py
'''

_base_ = [
    '../../../_base_/head_box_lane/release_v5_1211/centerhead_lanehead_release_v5_1211.py',
    '../../../_base_/dataset/release_v5/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge_v5.py',
    '../../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'], allow_failed_imports=False)

data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231212_exp_occlude/step3_occlusion_filter'
train_pkl = '0_lane_gt_obj_gt_4d_occlusion_filterx5.pkl'
# train_pkl = '0_lane_gt_obj_gt_4d_occlusion_filter_input_empty.pkl'
val_pkl = 'val_smallvehicle_31580_bicyclist_7536_bigvehicle_6009_cone_5991_bicycle_2961.pkl'

# data_root = 'data/multimodal_data/pkl/pkl_obj_1127/2023-08-09_data_4d_occlude_7v_resize_HozonDataObj'
# train_pkl = 'train_bicyclist_12045_smallvehicle_10593_bigvehicle_2242_trafficbarrier_1921_pedestrian_1100_update.pkl'
# val_pkl = 'val_smallvehicle_116_bicyclist_113_trafficbarrier_44_bigvehicle_26_pedestrian_3_update.pkl'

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
sub_lr = 0.1
custom_keys={
   'img_backbone': dict(lr_mult=sub_lr, decay_mult=1.0)
}
# load_from='work_dirs/bevfusion_lane_2d/epoch_24.pth'
optim_wrapper = dict(
    # TODO Add Amp
    optimizer=dict(type='AdamW', lr=6e-4, weight_decay=0.01), # 6e-4 -> 2e-4 -> 1e-4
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
load_from='work_dirs/lidar_centerhead_lanehead_release_v5_1211/epoch_5.pth'
resume=False