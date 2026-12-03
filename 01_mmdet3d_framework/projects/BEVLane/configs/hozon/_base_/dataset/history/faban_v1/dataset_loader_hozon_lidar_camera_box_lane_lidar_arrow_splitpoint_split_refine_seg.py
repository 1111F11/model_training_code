map_classes1 = [
    'normal', 'fishbone', 'stop_line', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'cross_guide_line'
]
map_lane_shape_classes1 = ['single_solid', 'single_dashed', 'double_solid', 'double_dashed', 'double_left_solid', 'double_right_solid', 'colored_three_line','thick_dashed','point_line','reversible_line', 'other']
map_lane_split_classes1 = ['normal','merge_diversion', 'split_diversion']
class_names = [
   'smallvehicle','bigvehicle','bicyclist','pedestrian','tricyclist','cone', 'trafficbarrier','bicycle'
] # 'bicycle'

metainfo = dict(classes=class_names)
meatinfo_map = dict(classes=map_classes1)
point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
# point_cloud_range_map = [-20.0, -15.0, -3.0, 60.0, 15.0, 5.0]
point_cloud_range_map = [-20.0, -15.0, -3.0, 80.8, 15.0, 5.0]
bev_h_lane1 = 80 * 8
bev_w_lane1 = 24 * 8

dataset_type='HozonLocalMapSemanticDataset'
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

file_client_args = dict(backend='disk')
backend_args = None


train_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFilesV2',
        to_float32=True,
        color_type='color',
        backend_args=backend_args),
    # dict(type='PhotoMetricDistortionMultiViewImage'),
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
        with_lane_3d_label=True),
    dict(
        type='ImageAug3D',
        final_dim=[480, 800],
        resize_lim=[0.47, 0.625],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[0.0, 0.0],
        rand_flip=True,
        is_train=True),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilterV2', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilterV2', classes=class_names),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DBoxLaneInputs',
        keys=[
            'points', 'img',
            'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes', 'gt_labels',
            'gt_lanes_3d', 'gt_lanes_type', 'gt_lanes_shape','gt_lanes_color',
            'gt_lanes_split',
            'gt_lanes_3d_arrow', 'gt_lanes_arrow',
            'gt_lanes_3d_splitpoint', 'gt_lanes_splitpoint'
        ],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans', 'img_aug_matrix',
            'lidar_aug_matrix', 'num_pts_feats'
        ])
]

val_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFilesV2', to_float32=True),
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
        with_lane_3d_label=True),
    dict(
        type='ImageAug3D',
        final_dim=[480, 800],
        resize_lim=[0.48, 0.48],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[0.0, 0.0],
        rand_flip=False,
        is_train=False),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilterV2', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilterV2', classes=class_names),
    dict(
        type='Pack3DBoxLaneInputs',
        keys=[
            'points', 'img',
            'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes', 'gt_labels',
            'gt_lanes_3d', 'gt_lanes_type', 'gt_lanes_shape','gt_lanes_color',
            'gt_lanes_split',
            'gt_lanes_3d_arrow', 'gt_lanes_arrow',
            'gt_lanes_3d_splitpoint', 'gt_lanes_splitpoint'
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
    dict(type='BEVLoadMultiViewImageFromFilesV2', to_float32=True),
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
        point_cloud_range=point_cloud_range),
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
    batch_size=8,
    num_workers=14,
    persistent_workers=True,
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
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes1,
        map_lane_shape_classes=map_lane_shape_classes1,
        map_lane_split_classes=map_lane_split_classes1,
        backend_args=backend_args,
        box_type_3d='LiDAR',
        thickness=1,
        angle_class = 36,
        bev_size=(bev_h_lane1,bev_w_lane1)))

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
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
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes1,
        map_lane_shape_classes=map_lane_shape_classes1,
        map_lane_split_classes=map_lane_split_classes1,
        modality=input_modality,
        box_type_3d='LiDAR',
        backend_args=backend_args,
        thickness=1,
        angle_class = 36,
        bev_size=(bev_h_lane1,bev_w_lane1)))

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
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
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes1,
        map_lane_shape_classes=map_lane_shape_classes1,
        map_lane_split_classes=map_lane_split_classes1,
    #  map_lane_color_classes=map_lane_color_classes,
        modality=input_modality,
        # dataset_type=dataset_type,
        # code_size=code_size,
        box_type_3d='LiDAR',
        backend_args=backend_args,
        thickness=1,
        angle_class = 36,
        bev_size=(bev_h_lane1,bev_w_lane1)))

val_evaluator = dict(
    type='HozonMetric',
    data_root=data_root,
    ann_file='',
    backend_args=backend_args)

test_evaluator = val_evaluator