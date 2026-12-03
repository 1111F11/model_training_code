'''
Description: Add occ data
version: Sub V1
Author: lengjing
Date: 2023-12-11 10:51:46
LastEditors: lengjing
LastEditTime: 2024-01-12 10:36:19
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/_base_/dataset/release_sub_v1/dataset_loader_hozon_lidar_camera_box_lane.py
'''

map_classes_line1 = ['normal', 'fishbone', 'stop_line',  'cross_guide_line']
map_classes1 = map_classes_line1
map_classes_polygon1 = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'no_parking_zone', 'slow_down']
map_classes_edge1 = ['road_edge']


# class_names = [
#    'smallvehicle','bigvehicle','bicycle','bicyclist','pedestrian','tricyclist', 'cone', 'waterhorse','crashbarrels'
# ] # old

class_names = [
     'smallvehicle','bigtruck','middletruck','minitruck','bigbus','middlebus','minibus','bicycle','emotorbicycle','cyclist','emotorbicyclist','pedestrian','tricyclist', 'cone', 'waterhorse','crashbarrels'
] # change 1

metainfo = dict(classes=class_names)
meatinfo_map = dict(classes=map_classes_line1)
point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
lidar_point_cloud_range = [-1.6, -38.4, -3.0, 152.0, 38.4, 5.0] # 
# point_cloud_range_map = [-20.0, -15.0, -3.0, 80.8, 15.0, 5.0] # V3
point_cloud_range_map=[0.0, -15.0, -3.0, 79.2, 15.0, 5.0] # V4

dataset_type='HozonLocalMapDatasetSubV1'
data_root='data/pickle/combine_pkl/lane_obj_lidar'
train_pkl='lane_obj_lidar_v2_train.pkl'
val_pkl = 'lane_obj_lidar_v2_val.pkl'
map_anno='map_anno/map_anno_val.json'

data_prefix = dict(
    pts='',
    CAM_FRONT='',
    CAM_FRONT_LEFT='',
    CAM_FRONT_RIGHT='',
    CAM_BACK='',
    CAM_BACK_RIGHT='',
    CAM_BACK_LEFT='',
    sweeps='')

input_modality = dict(
    use_lidar=True,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)

fixed_ptsnum_per_gt_line = 20 # now only support fixed_pts > 0
fixed_ptsnum_per_pred_line = 20
eval_use_same_gt_sample_num_flag=True
fixed_ptsnum_per_polygon=5

file_client_args = dict(backend='disk')
backend_args = None


train_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFilesV2',
        to_float32=True,
        color_type='color',
        backend_args=backend_args),
    dict(
        type='LoadPointsFromFileV2',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    dict(
        type='LoadAnnotationsLane3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False,
        with_lane_3d=True,
        with_lane_3d_label=True,
        with_seg_3d=True), # Add
    dict(
        type='ImageAug3D',
        final_dim=[480, 800],
        resize_lim=[0.47, 0.625],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[-5.4, 5.4], # change1: [0,0] -> [-5.4, 5.4]
        rand_flip=True,
        is_train=True),
    dict(
        type='MultitaskPhotoMetricDistortion',
        brightness_delta=8,
        contrast_range=(0.95, 1.05),
        saturation_range=(0.95, 1.05)),
    dict(
        type='MultitaskBEVFusionGlobalRotScaleTrans',  # with object 
        scale_ratio_range=[0.95, 1.05],
        rot_range=[-0.392699, 0.392699],
        translation_std=0.0),
    dict(
        type='MultitaskBEVFusionGlobalRotScaleTransWithLane',
        scale_ratio_range=[0.95, 1.05],
        rot_range=[-0.174, 0.174],
        translation_std=0.0),
    dict(type='MultitaskBEVFusionRandomFlip3D'),
    dict(type='PointsRangeFilter', point_cloud_range=lidar_point_cloud_range), # change3: point_cloud_range -> lidar_point_cloud_range
    dict(type='ObjectRangeFilterV2', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilterV2', classes=class_names),
    dict(type='PointShuffleV2'),
    dict(
        type='Pack3DBoxLaneInputs',
        keys=[
            'points', 'img',
            'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes', 'gt_labels',
            'gt_lanes_3d', 'gt_lanes_label', 'gt_lanes_attr',
            'gt_lanes_3d_polygon', 'gt_lanes_label_polygon','gt_lanes_attr_polygon',
            'gt_lanes_3d_splitpoint', 'gt_lanes_label_splitpoint','gt_lanes_attr_splitpoint',
            'gt_lanes_3d_roadedge', 'gt_lanes_label_roadedge','gt_lanes_attr_roadedge',
            'gt_seg_map', 'pts_semantic_mask' # change2: Add seg mask
        ],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans', 'img_aug_matrix',
            'lidar_aug_matrix', 'num_pts_feats', 'task'
        ])
]

val_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFilesV2', to_float32=True,color_type='color'),
    dict(
        type='LoadPointsFromFileV2',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    dict(
        type='LoadAnnotationsLane3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False,
        with_lane_3d=True,
        with_lane_3d_label=True,
        with_seg_3d=True), # Add
    dict(
        type='ImageAug3D',
        final_dim=[480, 800],
        resize_lim=[0.48, 0.48],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[0.0, 0.0],
        rand_flip=False,
        is_train=False),
    dict(type='PointsRangeFilter', point_cloud_range=lidar_point_cloud_range),# change4: point_cloud_range -> lidar_point_cloud_range
    dict(type='ObjectRangeFilterV2', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilterV2', classes=class_names),
    dict(
        type='Pack3DBoxLaneInputs',
        keys=[
            'points', 'img',
            'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes', 'gt_labels',
            'gt_lanes_3d', 'gt_lanes_label', 'gt_lanes_attr',
            'gt_lanes_3d_polygon', 'gt_lanes_label_polygon','gt_lanes_attr_polygon',
            'gt_lanes_3d_splitpoint', 'gt_lanes_label_splitpoint','gt_lanes_attr_splitpoint',
            'gt_lanes_3d_roadedge', 'gt_lanes_label_roadedge','gt_lanes_attr_roadedge',
            'gt_seg_map', 'pts_semantic_mask' # change2: Add seg mask
        ],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans', 'img_aug_matrix',
            'lidar_aug_matrix', 'num_pts_feats'
        ])
]

test_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFilesV2', to_float32=True,color_type='color'),
    dict(
        type='LoadPointsFromFileV2',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    dict(
        type='ImageAug3D',
        final_dim=[480, 800],
        resize_lim=[0.48, 0.48],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[0.0, 0.0],
        rand_flip=False,
        is_train=False),
    dict(
        type='PointsRangeFilter',
        point_cloud_range=lidar_point_cloud_range), 
    dict(
        type='Pack3DBoxLaneInputs',
        keys=[
            'points', 'img',
        ],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans', 'img_aug_matrix',
            'lidar_aug_matrix', 'num_pts_feats'
        ])
]

train_dataloader = dict(
    batch_size=2,
    num_workers=16,
    persistent_workers=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=train_pkl,
        pipeline=train_pipeline,
        metainfo=metainfo,
        metainfo_map=meatinfo_map,
        modality=input_modality,
        test_mode=False,
        data_prefix=data_prefix,
        use_valid_flag=True,
        pc_range=point_cloud_range_map,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        fixed_ptsnum_per_polygon=fixed_ptsnum_per_polygon,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes1,
        map_classes_polygon=map_classes_polygon1,
        box_type_3d='LiDAR'))

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        test_mode=False,
        is_vis_on_test=True,
        data_prefix=data_prefix,
        metainfo=metainfo,
        metainfo_map=meatinfo_map,
        data_root=data_root,
        ann_file=val_pkl,
        map_ann_file=data_root + map_anno,
        pipeline=val_pipeline,  
        pc_range=point_cloud_range_map,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        fixed_ptsnum_per_polygon=fixed_ptsnum_per_polygon,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes1,
        map_classes_polygon=map_classes_polygon1,
        modality=input_modality,
        box_type_3d='LiDAR',
        backend_args=backend_args))

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        test_mode=True,
        is_vis_on_test=False,
        data_prefix=data_prefix,
        metainfo=metainfo,
        metainfo_map=meatinfo_map,
        data_root=data_root,
        ann_file=val_pkl,
        map_ann_file=data_root + map_anno,
        pipeline=test_pipeline,  
        pc_range=point_cloud_range_map,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        fixed_ptsnum_per_polygon=fixed_ptsnum_per_polygon,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes1,
        map_classes_polygon=map_classes_polygon1,
        modality=input_modality,
        box_type_3d='LiDAR',
        backend_args=backend_args))

val_evaluator = dict(
    type='HozonMetric',
    data_root=data_root,
    ann_file=data_root + '/' + val_pkl,
    backend_args=backend_args,
    limit_range=point_cloud_range)

test_evaluator = val_evaluator