'''
Description: Lane point output is occlusion filter
version: V6
Author: lengjing
Date: 2023-12-11 13:37:52
LastEditors: lengjing
LastEditTime: 2024-01-12 11:12:04
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_sub_v1/lidar_centerhead_only_camera_s1.py
'''

_base_ = [
    '../../_base_/head_box_lane/release_sub_v1/centerhead_release_sub_v1_0112.py',
    '../../_base_/dataset/release_sub_v1/dataset_loader_hozon_lidar_camera_box_lane.py',
    '../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'], allow_failed_imports=False)
             
data_root = 'data/bevfusion_subcategories/bevfusion_dataset_onlycamera_subcategories/hozon_data/trainval_pkl_obj/bevfusion_onlycamera_7v_datr3d_data_alldata_subcategories_v1'
train_pkl = 'train_smallvehicle_5564336_cone_3377418_pedestrian_1275969_emotorbicyclist_1257540_minibus_668934.pkl'
val_pkl = 'val_smallvehicle_56710_cone_33949_emotorbicyclist_12766_pedestrian_12479_minibus_6700.pkl'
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
    optimizer=dict(type='AdamW', lr=4e-4, weight_decay=0.01)) # 6e-4 -> 2e-4 -> 1e-4)
    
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
# load_from='work_dirs/lidar_centerhead_lanehead_release_v6_1230_step1_circle/epoch_8.pth'
resume=False

model = dict(
    type='BEVFusionLane2DConvInfer',
    view_transform=dict(
        type='LSSTransform_CNW_Depth'))