'''
Description: Lane point output is occlusion filter
version: V6
Author: lengjing
Date: 2023-12-11 13:37:52
LastEditors: lengjing
LastEditTime: 2023-12-30 09:44:42
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v6/occlude/exp/lidar_centerhead_lanehead_release_v6_1220_occlude_step2_circle_depth_pred.py
'''

_base_ = [
    '../../../../_base_/head_box_lane/release_v6_1220/centerhead_lanehead_release_v6_1220_circle_exp_depth.py',
    '../../../../_base_/dataset/release_v5/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge_v5.py',
    '../../../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'], allow_failed_imports=False)

# data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231212_exp_occlude/step4_occlusion_filter_combine'
# train_pkl = 'step4_combine_lane_obj.pkl'
# val_pkl = 'train_smallvehicle_9840_cone_5411_bigvehicle_2662_bicyclist_760_bicycle_705.pkl'
# train_pkl = val_pkl

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_obj/eval'
# train_pkl = 'bicycle.pkl'
# val_pkl = 'bicycle.pkl'
data_root = 'data/hozon_data/pkl/20220926_82_special_car_data_occlude_7v_resize_HozonDataVisObj'
train_pkl='train_smallvehicle_56182_cone_23459_bicyclist_9082_bigvehicle_5822_pedestrian_4990.pkl'
val_pkl = train_pkl
# data_root = 'data/multimodal_data/test_data/pickle/20231101-005600_3_record_20231220-100321_0-lllun_data_occlude_7v_resize_HozonDataLaneArrowSplitEdge_V3'
# train_pkl = 'test_20231101-005600_3_record_20231220-100321_0-lllun.pkl'
# val_pkl = 'test_20231101-005600_3_record_20231220-100321_0-lllun.pkl'
# data_root = 'data/hozon_data/pkl/20220926_82_special_car_data_occlude_7v_resize_HozonDataVisObj'
# train_pkl = 'val_smallvehicle_677_cone_257_bicyclist_73_pedestrian_64_bigvehicle_52.pkl'
# val_pkl = 'val_smallvehicle_677_cone_257_bicyclist_73_pedestrian_64_bigvehicle_52.pkl'

# data_root = 'data/multimodal_data/pkl/pkl_lane/pkl_bevlane_v3_1211_noroadedge/2023-08-02_data_4d_occlude_7v_resize_HozonDataLaneArrowSplitNoEdge_V3'
# train_pkl = 'train_normal_309_fishbone_7_update.pkl'
# val_pkl = train_pkl

# data_root = 'data/multimodal_data/trainval_pkl/pkl_lane/pkl_bevlane_v3_1211/lane/train_bevlane1211_4d_noroadedge'
# train_pkl = 'val_normal_9398_stop_line_607_fishbone_307_cross_guide_line_10.pkl'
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
sub_lr = 0.1
custom_keys={
   'img_backbone': dict(lr_mult=sub_lr, decay_mult=1.0),
   'pts_voxel_encoder': dict(lr_mult=sub_lr, decay_mult=1.0),
   'pts_middle_encoder': dict(lr_mult=sub_lr, decay_mult=1.0),
   'pts_backbone': dict(lr_mult=sub_lr, decay_mult=1.0),
   'lane_head': dict(lr_mult=sub_lr*0.1, decay_mult=1.0)
}
# load_from='work_dirs/bevfusion_lane_2d/epoch_24.pth'
optim_wrapper = dict(
    # TODO Add Amp
    optimizer=dict(type='AdamW', lr=2e-5, weight_decay=0.01), # 6e-4 -> 2e-4 -> 1e-4
    paramwise_cfg=dict(custom_keys=custom_keys))
    
total_epochs = 20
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
load_from='work_dirs/lidar_centerhead_lanehead_release_v6_1220_occlude_step2/epoch_2.pth'
resume=True