# For nuScenes we usually do 10-class detection
# map_classes1 = [
#     'normal', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion'
# ]
# map_classes1 = [
#     'normal', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion'
# ]
map_classes1 = ['normal', 'fishbone', 'stop_lane', 
    'wait_line', 'left_waiting_zone', 'straight_waiting_zone', 'cross_guide_line', 'crosswalk']
class_names = [
   'smallvehicle','bigvehicle','bicyclist','pedestrian','tricyclist','cone', 'trafficbarrier','bicycle'
] # 'bicycle'

# map_classes = ['normal', 'fishbone']
metainfo = dict(classes=class_names)
meatinfo_map = dict(classes=map_classes1)
point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
# point_cloud_range_map = [-20.0, -15.0, -3.0, 60.0, 15.0, 5.0]
point_cloud_range_map = [-20.0, -15.0, -3.0, 80.8, 15.0, 5.0]
dataset_type='HozonLocalMapDataset'
# data_root='data/bevlane/trainval_pkl/'
# train_pkl='train_batch0828_2v_range_bezier_c10/train_0828_0820_0818_0807_0806_0724_n25_7v_update.pkl'
# val_pkl='train_batch0828_2v_range_bezier_c10/train_0828_0820_0818_0807_0806_0724_n25_7v_update.pkl'
# # train_pkl='train.pkl'
# # 
# data_root='data/bevlane/pkl/20230806_remake_data_occlude_7v_resize_HozonDataLane_pc_-100_bezier_True_bezier_Endpointfixed_c_7'
# train_pkl='train_normal_38015_road_edge_19592_fishbone_1543_ignore_731_merge_diversion_75_update.pkl'
# data_root = 'data/pickle/combine_pkl/'
# data_root = 'data/pickle/combine_pkl'
# train_pkl = '20230919_batch0828_noedge.pkl'
# val_pkl = 'bevfusion_dataset_bevlane/train_smallvehicle_1550_cone_675_bigvehicle_606_trafficbarrier_352_pedestrian_33.pkl'
# train_pkl = 'bevfusion_dataset_bevlane/test.pkl'
# # # train_pkl = '20230919_batch0828_noedge_bevobj20230826.pkl'
# val_pkl = 'bevfusion_dataset_bevlane/train_smallvehicle_1550_cone_675_bigvehicle_606_trafficbarrier_352_pedestrian_33.pkl'
# train_pkl = val_pkl
# data_root = 'data/bevfusion_dataset/pkl'
# train_pkl = '20230807_data_occlude_7v_resize_HozonDataObj/train_smallvehicle_1550_cone_675_bigvehicle_606_trafficbarrier_352_pedestrian_33.pkl'
# val_pkl = '20230807_data_occlude_7v_resize_HozonDataObj/val_smallvehicle_20_bigvehicle_9_cone_7.pkl'

# data_root = 'data/bevlane/trainval_pkl/'
# train_pkl = 'train_batch0828_2v_range_bezier_c10/test_update_no_edge.pkl'
# data_root = 'data/hozon/'
# train_pkl = 'pkl/20230807_data_occlude_7v_resize_HozonDataObj/train_smallvehicle_1550_cone_675_bigvehicle_606_trafficbarrier_352_pedestrian_33.pkl'
# val_pkl = train_pkl

# data_root='data/hozon/pkl_bevobj_lane'
# train_pkl='20230826_data_occlude_7v_resize_HozonDataBoxLane/train_smallvehicle_3823_bigvehicle_567_trafficbarrier_164_bicyclist_102_pedestrian_51_update.pkl'
# val_pkl='20230826_data_occlude_7v_resize_HozonDataBoxLane/val_smallvehicle_55_trafficbarrier_11_bigvehicle_1_bicyclist_1_pedestrian_1_update.pkl'

# data_root='data/hozon/pkl_bevobj_lane'
# train_pkl='20230826_data_occlude_7v_resize_HozonDataObjLane_test/train_smallvehicle_3823_normal_2372_bigvehicle_567_road_edge_299_trafficbarrier_164_update.pkl'
# val_pkl='20230826_data_occlude_7v_resize_HozonDataObjLane_test/val_smallvehicle_55_normal_20_trafficbarrier_11_fishbone_5_road_edge_2_update.pkl'


# data_root = 'data/pickle/lidar_pkl'
# # train_pkl = 'hozon_infos_val_cam_update.pkl'
# train_pkl = 'hozon_infos_val_cam_update_test.pkl'
data_root='data/pickle/combine_pkl/lane_obj_lidar'
train_pkl='lane_obj_lidar_v2_train.pkl'
val_pkl = 'lane_obj_lidar_v2_val.pkl'
# train_pkl = 'train_smallvehicle_1550_cone_675_bigvehicle_606_trafficbarrier_352_pedestrian_33.pkl'
# val_pkl='train_smallvehicle_1550_cone_675_bigvehicle_606_trafficbarrier_352_pedestrian_33.pkl'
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
        # map_lane_shape_classes=map_lane_shape_classes,
        # map_lane_color_classes=map_lane_color_classes,
        # dataset_type=dataset_type,
        # code_size=code_size,
        # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
        # and box_type_3d='Depth' in sunrgbd and scannet dataset.
        box_type_3d='LiDAR'))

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
        # map_lane_shape_classes=map_lane_shape_classes,
    #  map_lane_color_classes=map_lane_color_classes,
        modality=input_modality,
        # dataset_type=dataset_type,
        # code_size=code_size,
        box_type_3d='LiDAR',
        backend_args=backend_args))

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
        # map_lane_shape_classes=map_lane_shape_classes,
    #  map_lane_color_classes=map_lane_color_classes,
        modality=input_modality,
        # dataset_type=dataset_type,
        # code_size=code_size,
        box_type_3d='LiDAR',
        backend_args=backend_args))

val_evaluator = dict(
    type='HozonMetric',
    data_root=data_root,
    ann_file='',
    backend_args=backend_args)

test_evaluator = val_evaluator