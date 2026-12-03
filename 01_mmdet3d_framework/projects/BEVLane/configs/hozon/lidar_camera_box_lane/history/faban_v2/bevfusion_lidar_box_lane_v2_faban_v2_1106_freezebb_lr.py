'''
Description: 
version: 
Author: lengjing
Date: 2023-11-07 08:23:35
LastEditors: lengjing
LastEditTime: 2023-11-14 17:34:04
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/faban_v2/bevfusion_lidar_box_lane_v2_faban_v2_1106_freezebb_lr.py
'''
_base_ = [
    '../../_base_/head_box_lane/faban_v2/centerhead_lanehead_v3.py',
    '../../_base_/dataset/faban_v2/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_refine_v2.py',
    '../../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

# data_root='data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231106'
# train_pkl='train_lidar_vision_obs1101_4d_class9_lane_hdmap_arrow_split_v102_fix.pkl'
# val_pkl='val_vision_obs1101_4d_class9_lane_arrow_split_v102.pkl'

# data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231107'
# train_pkl = 'train_lidar_vision_obs1101_4d_class9_lane_hdmap_arrow_split_v102_1106.pkl'
# val_pkl = 'val_vision_obs1101_4d_class9_lane_arrow_split_v102.pkl'
# data_root='data/pickle/combine_pkl/lidar_vision/obj/obj_vision/dzf_train_20231101_data_occlude_7v_resize_v1_v2_v3_wfix_class9_alldata'
# train_pkl='val_smallvehicle_42747_cone_24733_pedestrian_10037_bigvehicle_8186_bicyclist_8178.pkl'
# val_pkl=train_pkl

# data_root='data/multimodal_data/trainval_pkl/trainval_pkl_hdmap_4d'
# train_pkl='trainval_pkl_hdmap_arrow_split_v102_trainval_pkl_lane_arrow_split_v102.pkl'
# val_pkl='val_pkl_hdmap_arrow_split_v102_trainval_pkl_lane_arrow_split_v102.pkl'

# data_root= 'data/multimodal_data/pkl/pkl_case/orin_1110_test_data_case_occlude_7v_resize_HozonDataLaneArrowSplit'
# train_pkl='test_orin_1110_test.pkl'
# val_pkl=train_pkl
data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231107'
train_pkl = 'train_lidar_vision_obs1101_4d_class9_lane_hdmap_arrow_split_v102_1106.pkl'
val_pkl = 'val_vision_obs1101_4d_class9_lane_arrow_split_v102.pkl'

train_dataloader = dict(
    batch_size=10,
    dataset=dict(
        data_root=data_root,
        ann_file=train_pkl
    )
)

val_dataloader = dict(
    batch_size=10,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)
test_dataloader = dict(
    batch_size=10,
    dataset=dict(
        data_root=data_root,
        ann_file=val_pkl
    )
)
model = dict(
    train_backbone=False,
    train_bbox_head=False
)
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=3e-8, weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'pts_voxel_encoder': dict(lr_mult=0),
            'pts_middle_encoder': dict(lr_mult=0),
            'pts_backbone': dict(lr_mult=0),
            'fusion_backbone': dict(lr_mult=0),
            'pts_neck': dict(lr_mult=0),
            'img_backbone': dict(lr_mult=0),
            'img_neck': dict(lr_mult=0),
            'view_transform': dict(lr_mult=0),
            'fusion_layer': dict(lr_mult=0),
            'pts_bbox_head': dict(lr_mult=0.0),
        }))
# load_from='work_dirs/bevfusion_lane_2d/epoch_24.pth'
total_epochs = 110
# learning policy
param_scheduler = [
    # dict(
    #     type='LinearLR',
    #     start_factor=1.0 / 3,
    #     begin=0,
    #     end=500,
    #     by_epoch=False),
    dict(
        type='CosineAnnealingLR',
        # TODO Figure out what T_max
        T_max=total_epochs,
        by_epoch=True,
    )
]

find_unused_parameters = True
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
# load_from='work_dirs/bevfusion_lidar_lane_v2_step2/epoch_110.pth'
load_from='work_dirs/bevfusion_lidar_box_lane_v2_faban_v2_1106/epoch_53.pth'
resume=False