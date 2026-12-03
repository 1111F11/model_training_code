class_names = [
     'smallvehicle','bigtruck','middletruck','minitruck','bigbus','middlebus','minibus','bicycle','emotorbicycle','cyclist','emotorbicyclist','pedestrian','tricyclist', 'cone', 'waterhorse','crashbarrels'
] # change 1

metainfo = dict(classes=class_names)

point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
lidar_point_cloud_range = [-1.6, -38.4, -3.0, 152.0, 38.4, 5.0] # 
point_cloud_range_map=[0.0, -15.0, -3.0, 79.2, 15.0, 5.0] # V4
point_cloud_range_whole = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
post_center_range_whole = [-74.0, -48.4, -13.0, 162.0, 48.4, 15.0]
voxel_size1 = [0.15, 0.15, 8]

dataset_type = 'HozonDataset'
data_root = 'data/hozon/'
# Input modality for nuScenes dataset, this is consistent with the submission
# format which requires the information in input_modality.
input_modality = dict(
    use_lidar=True,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)

data_prefix = dict(
    pts='',
    CAM_FRONT='',
    CAM_FRONT_LEFT='',
    CAM_FRONT_RIGHT='',
    CAM_BACK='',
    CAM_BACK_RIGHT='',
    CAM_BACK_LEFT='',
    sweeps='')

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
    dict(type='LoadAnnotations3D', 
         with_bbox_3d=True,
         with_label_3d=True,
         with_attr_label=False,
         with_seg_3d=True),
    dict(
        type='ImageAug3D',
        final_dim=[480, 800],
        resize_lim=[0.47, 0.625],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[-5.4, 5.4], # change1: [0,0] -> [-5.4, 5.4]
        rand_flip=True,
        is_train=True),
    dict(type='PointsRangeFilter', point_cloud_range=lidar_point_cloud_range), # change3: point_cloud_range -> lidar_point_cloud_range
    # dict(type='ObjectRangeFilterV2', point_cloud_range=point_cloud_range),
    # dict(type='ObjectNameFilterV2', classes=class_names),
    dict(type='PointShuffleV2'),
    dict(
        type='Pack3DDetInputs',
        keys=[
            'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
            'gt_labels', 'gt_seg_map', 'pts_semantic_mask'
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
    dict(type='BEVLoadMultiViewImageFromFilesV2',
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
        dict(type='Pack3DDetInputs',
        keys=['img', 'points', 'gt_bboxes_3d', 'gt_labels_3d'],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'num_pts_feats', 'num_views', 'pts_semantic_mask_path'
        ]))
]

train_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        pipeline=train_pipeline,
        metainfo=metainfo,
        modality=input_modality,
        test_mode=False,
        data_prefix=data_prefix,
        use_valid_flag=True,
        box_type_3d='LiDAR',
        filter_empty_gt=False,
        backend_args=backend_args))

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        pipeline=val_pipeline,
        metainfo=metainfo,
        test_mode=True,
        data_prefix=data_prefix,
        modality=input_modality,
        backend_args=backend_args))

test_dataloader = val_dataloader

val_evaluator = dict(
    type='HozonOCCMetric', # 'HozonMetric',
    data_root=data_root,
    ann_file='',
    save_occ_img=False,
    backend_args=backend_args)
test_evaluator = val_evaluator

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='Det3DLocalVisualizer', vis_backends=vis_backends, name='visualizer')
