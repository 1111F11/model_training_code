# For nuScenes we usually do 10-class detection
map_classes = ['normal', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion']
map_lane_shape_classes = ['single_solid', 'single_dashed', 'double_soild', 'double_dashed', 'double_left_soild', 'double_right_soild', 'other']
map_lane_color_classes = ['white', 'yellow', 'other']
# map_classes = ['normal', 'fishbone']
class_names = [
   'smallvehicle','bigvehicle','bicyclist','pedestrian','tricyclist','cone', 'trafficbarrier'
]
metainfo = dict(classes=class_names)
metainfo_map = dict(classes=map_classes)
point_cloud_range = [-40.0, -15.0,-10.0, 80.0, 15.0, 10.0]
dataset_type='HozonLocalMapDataset'
data_root='data/bevlane/trainval_pkl/'
train_pkl='train_batch0828_2v_range_bezier_c10/train_0828_0820_0818_0807_0806_0724_n25_7v_update.pkl'
val_pkl='train_batch0828_2v_range_bezier_c10/train_0828_0820_0818_0807_0806_0724_n25_7v_update.pkl'
# train_pkl='train.pkl'
# 
data_root='data/bevlane/pkl/20230806_remake_data_occlude_7v_resize_HozonDataLane_pc_-100_bezier_True_bezier_Endpointfixed_c_7'
train_pkl='train_normal_38015_road_edge_19592_fishbone_1543_ignore_731_merge_diversion_75_update.pkl'

data_root='data/hozon_dataset/box_lane_pkl'
train_pkl='hozon_dataset_dzf_train_20230919_data_occlude_7v_resize_v1_v2_v3_wfix_val_final.pkl'


val_pkl=train_pkl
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
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)

# data_prefix = dict(
#     pts='samples/LIDAR_TOP',
#     CAM_FRONT='samples/CAM_FRONT',
#     CAM_FRONT_LEFT='samples/CAM_FRONT_LEFT',
#     CAM_FRONT_RIGHT='samples/CAM_FRONT_RIGHT',
#     CAM_BACK='samples/CAM_BACK',
#     CAM_BACK_RIGHT='samples/CAM_BACK_RIGHT',
#     CAM_BACK_LEFT='samples/CAM_BACK_LEFT',
#     sweeps='sweeps/LIDAR_TOP')

bev_h_ = 100
bev_w_ = 400
fixed_ptsnum_per_gt_line = 20 # now only support fixed_pts > 0
fixed_ptsnum_per_pred_line = 20
eval_use_same_gt_sample_num_flag=True

file_client_args = dict(backend='disk')
backend_args = None


train_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFilesBase', to_float32=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(
        type='LoadAnnotationsLane3D',
        with_lane_3d=True,
        with_lane_3d_label=True),
    # dict(type='RandomScaleImageMultiViewImage', scales=[0.5]),
    dict(
        type='ImageAug3D',
        final_dim=[480, 800],
        resize_lim=[0.47, 0.625],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[0.0, 0.0],
        rand_flip=True,
        is_train=True),
    # dict(type='PadMultiViewImage', size_divisor=32),
    dict(
        type='Pack3DLaneInputs',
        keys=[
            # 'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
            # 'gt_labels'
            'points', 'img', 'gt_lanes_3d', 'gt_lanes_type', 'gt_lanes_shape',
            'gt_lanes_color'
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
    dict(type='BEVLoadMultiViewImageFromFilesBase', to_float32=True),
    dict(
        type='ImageAug3D',
        final_dim=[480, 800],
        resize_lim=[0.48, 0.48],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[0.0, 0.0],
        rand_flip=False,
        is_train=False),
    # dict(type='RandomScaleImageMultiViewImage', scales=[0.5]),
    # dict(type='PadMultiViewImage', size_divisor=32),
    dict(
        type='LoadAnnotationsLane3D',
        with_lane_3d=True,
        with_lane_3d_label=True),
    dict(
        type='Pack3DLaneInputs',
        keys=['img', 'points', 'gt_lanes_3d', 'gt_lanes_type', 'gt_lanes_shape',
            'gt_lanes_color'],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'num_pts_feats'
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
        modality=input_modality,
        test_mode=False,
        data_prefix=data_prefix,
        use_valid_flag=True,
        bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes,
        metainfo_map=metainfo_map,
        map_lane_shape_classes=map_lane_shape_classes,
        map_lane_color_classes=map_lane_color_classes,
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
        data_root=data_root,
        ann_file=val_pkl,
        map_ann_file=data_root + map_anno,
        pipeline=test_pipeline,  
        bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes,
        metainfo_map=metainfo_map,
        map_lane_shape_classes=map_lane_shape_classes,
        map_lane_color_classes=map_lane_color_classes,
        modality=input_modality,
        # dataset_type=dataset_type,
        # code_size=code_size,
        box_type_3d='LiDAR',
        backend_args=backend_args))
test_dataloader = val_dataloader

val_evaluator = dict(
    type='NuScenesMetric',
    data_root=data_root,
    ann_file=data_root + 'nuscenes_infos_val.pkl',
    metric='bbox',
    backend_args=backend_args)

test_evaluator = val_evaluator