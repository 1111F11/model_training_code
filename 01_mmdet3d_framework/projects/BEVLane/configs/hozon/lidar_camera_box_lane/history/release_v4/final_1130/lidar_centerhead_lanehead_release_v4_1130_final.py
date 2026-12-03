'''
Description: Change: lane: change roi , obj: add more conv, dataset: add more common data
version: V4
Author: lengjing
Date: 2023-11-30 14:28:51
LastEditors: lengjing
LastEditTime: 2023-12-11 11:14:47
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_v4/final_1130/lidar_centerhead_lanehead_release_v4_1130_final.py
'''
_base_ = [
    '../../../_base_/head_box_lane/release_v4_1130/centerhead_lanehead_release_v4_1130.py',
    '../../../_base_/dataset/release_v4/dataset_loader_hozon_lidar_camera_box_lane_lidar_arrow_splitpoint_split_roadedge.py',
    '../../../_base_/optimizer/optimizer_vis.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj'], allow_failed_imports=False)

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_polygon'
# train_pkl = '4d_v102_1113_polygonx5.pkl'
# val_pkl = '4d_v102_1113_polygon.pkl'

# data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231127_lane_infer_obj_v3'
# train_pkl = 'train_lane_hdmap_inference_ob_v103_roadedge_update.pkl'
# val_pkl ='val_lane_hdmap_inference_ob_v103_roadedge_update_occlusion_filter.pkl'

data_root = 'data/pickle/combine_pkl/lidar_vision/obj_bevlane/20231129_lane_obj_infer_v3/20231129_filter_obj_lane'
train_pkl = '0_6_4d_vision_lidar_obj_lane_combine_new.pkl'
val_pkl = 'val_lane_hdmap_inference_ob_v103_roadedge_update.pkl'

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_eval/pkl_bevlane_v103_arrowsplit_roadedge_v3_1125_test/test_bevlane1125_4d_roadedge'
# train_pkl = 'pkl_bevlane_v103_arrowsplit_roadedge_v3_1125_test.pkl'
# val_pkl = 'pkl_bevlane_v103_arrowsplit_roadedge_v3_1125_test.pkl'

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

val_evaluator = dict(
    type='HozonMetric',
    data_root=data_root,
    ann_file=val_pkl,
    backend_args=None)

test_evaluator = val_evaluator

find_unused_parameters = False
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
# load_from='work_dirs/bevfusion_lidar_boxv3_lane_hozon_bevfusion_v2_crop_inter_lidar_obj_lane_4d_1011_crosswalk/epoch_1.pth'
load_from='work_dirs/lidar_centerhead_lanehead_release_v3_1120_final/epoch_24.pth'
resume=False