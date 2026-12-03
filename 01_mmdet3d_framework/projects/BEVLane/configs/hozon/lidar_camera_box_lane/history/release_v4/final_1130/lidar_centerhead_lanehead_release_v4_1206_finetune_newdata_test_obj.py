'''
Description: Change: lane: change roi , obj: add more conv, dataset: add more common data
version: V4
Author: lengjing
Date: 2023-11-30 14:28:51
LastEditors: lengjing
LastEditTime: 2023-12-07 22:35:00
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v4/final_1130/lidar_centerhead_lanehead_release_v4_1206_finetune_newdata_test_obj.py
'''
_base_ = [
    '../../../_base_/head_box_lane/release_v4_1130/centerhead_lanehead_release_v4_1201.py',
    '../../../_base_/dataset/release_v4/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge.py',
    '../../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)


# data_root = 'data/multimodal_data/trainval_pkl/trainval_pkl_obj/train_obs1205'
# train_pkl = 'val_smallvehicle_7533_cone_1574_bicyclist_1573_bigvehicle_1415_bicycle_843_update.pkl'

# data_root = 'data/pickle/combine_pkl/lidar_vision/obj/obj_vision/dzf_train_20231101_data_occlude_7v_resize_v1_v2_v3_wfix_class9_alldata'
# train_pkl = 'val_smallvehicle_42747_cone_24733_pedestrian_10037_bigvehicle_8186_bicyclist_8178.pkl'

data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231129_lane_obj_infer_v3/20231129_filter_obj_lane'
train_pkl = '0_gt_lane_gt_obj_fix_dump_update.pkl'
val_pkl = train_pkl
# data_root = 'data/hozon/trainval_pkl_obj/train_20231109_data_bevfusion_7v_resize_v5'
# train_pkl = 'val_smallvehicle_31580_bicyclist_7536_bigvehicle_6009_cone_5991_bicycle_2961.pkl'
# val_pkl = train_pkl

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
# load_from='work_dirs/bevfusion_lane_2d/epoch_24.pth'
optim_wrapper = dict(
    # TODO Add Amp
    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.01), # 6e-4 -> 2e-4 -> 1e-4
    paramwise_cfg=dict(custom_keys={
        'img_backbone': dict(lr_mult=0.1),
    }))
    
total_epochs = 10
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

test_evaluator = val_evaluator

find_unused_parameters = False
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
load_from='work_dirs/lidar_centerhead_lanehead_release_v4_1201_finetune/epoch_14.pth'
resume=False