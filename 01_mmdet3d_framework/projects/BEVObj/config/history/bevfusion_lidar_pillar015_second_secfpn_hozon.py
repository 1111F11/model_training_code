_base_ = [
    '_base_/hozon-3d.py',
    '_base_/bevfusion_lidar_base_pillar015_second_secfpn_nus.py',
    '../../../configs/_base_/schedules/cyclic-40e.py', '../../../configs/_base_/default_runtime.py'
]

input_modality = dict(use_lidar=True, use_camera=False)
# If point cloud range is changed, the models should also change their point
# cloud range accordingly
point_cloud_range = [-64.0, -54.0, -3.0, 152.0, 54.0, 5.0]#[-54.0, -54.0, -3.0, 54.0, 54.0, 5.0]
# Using calibration info convert the Lidar-coordinate point cloud range to the
# ego-coordinate point cloud range could bring a little promotion in nuScenes.
# point_cloud_range = [-51.2, -52, -5.0, 51.2, 50.4, 3.0]
# For nuScenes we usually do 10-class detection
class_names = [
    'smallvehicle','bigvehicle','bicyclist','pedestrian','tricyclist','cone', 'trafficbarrier'
]
data_prefix = dict(
    pts='',
    CAM_FRONT='',
    CAM_FRONT_LEFT='',
    CAM_FRONT_RIGHT='',
    CAM_BACK='',
    CAM_BACK_RIGHT='',
    CAM_BACK_LEFT='',
    sweeps='')
model = dict(
    data_preprocessor=dict(
        voxel_layer=dict(point_cloud_range=point_cloud_range)),
    pts_voxel_encoder=dict(point_cloud_range=point_cloud_range),
    pts_bbox_head=dict(bbox_coder=dict(pc_range=point_cloud_range[:2])),
    # model training and testing settings
    train_cfg=dict(pts=dict(point_cloud_range=point_cloud_range)),
    test_cfg=dict(pts=dict(pc_range=point_cloud_range[:2])))

dataset_type = 'HozonDataset'
data_root = 'data/hozon/'
pkl_folder = 'trainval_pkl_obj/train_20230828_data_bevfusion_7v_resize_v1/'
train_pkl = 'train_smallvehicle_13804_bigvehicle_3601_trafficbarrier_2113_bicyclist_1922_cone_1213.pkl'
val_pkl='val_smallvehicle_124_bigvehicle_50_bicyclist_40_cone_19_pedestrian_15.pkl'
backend_args = None

custom_keys={
   'pts_voxel_encoder': dict(lr_mult=1.0, decay_mult=1.0),
   'pts_middle_encoder': dict(lr_mult=1.0, decay_mult=1.0),
   'pts_backbone': dict(lr_mult=1.0, decay_mult=1.0),
   'pts_neck': dict(lr_mult=1.0, decay_mult=1.0),
}
#load_from="work_dirs/0804_test_7/epoch_20.pth"

train_pipeline = [
    # dict(
    #     type='BEVLoadMultiViewImageFromFiles',
    #     to_float32=True,
    #     color_type='color',
    #     backend_args=backend_args),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    # dict(
    #     type='LoadPointsFromMultiSweeps',
    #     sweeps_num=3,
    #     use_dim=[0, 1, 2, 3, 4],
    #     pad_empty_sweeps=True,
    #     remove_close=True,
    #     backend_args=backend_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(
        type='BEVFusionGlobalRotScaleTrans',
        scale_ratio_range=[0.95, 1.05],
        rot_range=[-0., 0.],
        translation_std=0.0),
    #dict(type='BEVFusionRandomFlip3D'),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=[
            'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
            'gt_labels', 'gt_seg_map'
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
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    # dict(
    #     type='LoadPointsFromMultiSweeps',
    #     sweeps_num=3,
    #     use_dim=[0, 1, 2, 3, 4],
    #     pad_empty_sweeps=True,
    #     remove_close=True,
    #     backend_args=backend_args),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='GlobalRotScaleTrans',
                rot_range=[0, 0],
                scale_ratio_range=[1., 1.],
                translation_std=[0, 0, 0]),
            dict(type='RandomFlip3D')
        ]),
    dict(type='Pack3DDetInputs',
        keys=['img', 'points', 'gt_bboxes_3d', 'gt_labels_3d'],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'num_pts_feats', 'num_views'
        ])
]

train_dataloader = dict(
    _delete_=True,
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CBGSDataset',
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file=pkl_folder+train_pkl,
            pipeline=train_pipeline,
            metainfo=dict(classes=class_names),
            modality=input_modality,
            test_mode=False,
            data_prefix=data_prefix,
            use_valid_flag=True,
            # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
            # and box_type_3d='Depth' in sunrgbd and scannet dataset.
            box_type_3d='LiDAR',
            backend_args=backend_args)))
test_dataloader = dict(
    dataset=dict(pipeline=test_pipeline, metainfo=dict(classes=class_names), data_prefix=data_prefix, modality=input_modality,
                 ann_file=pkl_folder+val_pkl))
val_dataloader = dict(
    dataset=dict(pipeline=test_pipeline, metainfo=dict(classes=class_names), data_prefix=data_prefix, modality=input_modality,
                 ann_file=pkl_folder+val_pkl))
val_evaluator = dict(ann_file=data_root+pkl_folder+val_pkl,
                     limit_range=point_cloud_range)
test_evaluator = dict(ann_file=data_root+pkl_folder+val_pkl,
                      limit_range=point_cloud_range)

train_cfg = dict(val_interval=80)
