_base_ = [
    '_base_/hozon-3d.py',
    '_base_/bevfusion_lidar_base_pillar015_second_secfpn_nus_5_rot.py',
    '_base_/seg-cosine-200e.py',
    '../../../configs/_base_/default_runtime.py'
]

work_dir = './work_dirs/lidar-cam_hozon_cnwfuser_rot_occ_coarse2fine_15w'

input_modality = dict(use_lidar=True, use_camera=True)
# If point cloud range is changed, the models should also change their point
# cloud range accordingly
point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]#[-54.0, -54.0, -3.0, 54.0, 54.0, 5.0]
voxel_size = [0.15, 0.15, 8.0]
# Using calibration info convert the Lidar-coordinate point cloud range to the
# ego-coordinate point cloud range could bring a little promotion in nuScenes.
# point_cloud_range = [-51.2, -52, -5.0, 51.2, 50.4, 3.0]
# For nuScenes we usually do 10-class detection
class_names = [
     'smallvehicle','bigvehicle','bicycle','bicyclist','pedestrian','tricyclist', 'cone', 'waterhorse','crashbarrels'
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
    train_backbone=False,
    data_preprocessor=dict(
        type='FailureTrainingDataPreprocessor',
        drop_rate=0.5,
        pad_size_divisor=32,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False,
        voxel=True,
        voxel_layer=dict(
            max_num_points=20,
            voxel_size=voxel_size,
            max_voxels=(30000, 40000),
            point_cloud_range=point_cloud_range)),
    pts_voxel_encoder=dict(point_cloud_range=point_cloud_range),
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(1, 2, 3),
        frozen_stages=-1,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        #pretrained='ckpts/resnet50-19c8e357.pth'
        ),
    img_neck=dict(
        type='GeneralizedLSSFPN',
        in_channels=[512, 1024, 2048],
        out_channels=256,
        start_level=0,
        num_outs=3,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        upsample_cfg=dict(mode='bilinear', align_corners=False)),
    view_transform=dict(
        type='LSSTransform_CNW',
        in_channels=256,
        out_channels=80,
        final_out_channel=256,
        image_size=[480, 800],
        feature_size=[60, 100],
        xbound=[-64.0, 152.0 ,1.2], # 360
        ybound=[-38.4, 38.4, 1.2],  # 180
        zbound=[-3.0, 5.0, 8.0],
        dbound=[1.0, 155.0, 2.0],
        downsample=1),
    fusion_layer=dict(
        type='CnwFuser2', in_channels=[80, 256], out_channels=256),
    # pts_bbox_head=dict(bbox_coder=dict(pc_range=point_cloud_range[:2])),
    pts_bbox_head=None,  # no box loss
    # seg_head=None,
    seg_head=dict(
        type='BevSegHeadCTF',
        in_channels=128,
        up_strides=[1, 8],
        nclasses=7,
        height_norm=[0.0, 8.0],
        loss_height=dict(type='mmdet.L1Loss', reduction='mean', loss_weight=2.0),
        loss_class=dict(type='CrossEntropyLoss',
                        ignore_index=-1,
                        loss_weight=1.0,
                        class_weight=[1.0, 3.0, 100.0, 0.0001, 8.0, 10000.0, 60.0]),
        loss_weight=[0.15, 0.35, 0.5],
        save_img=False,
        use_dilation=False),
    # model training and testing settings
    train_cfg=dict(pts=dict(point_cloud_range=point_cloud_range)),
    test_cfg=dict(pts=dict(pc_range=point_cloud_range[:2])))

dataset_type = 'HozonDataset'
data_root = 'data/occ_data/'
pkl_folder = 'trainval_pkl_occ/train_20240309/'
train_pkl = 'train_smallvehicle_686862_cone_193865_bicyclist_144990_bigvehicle_143670_bicycle_91395.pkl'
val_pkl='val_smallvehicle_33735_cone_11602_bigvehicle_7504_bicyclist_7433_bicycle_3446.pkl'
backend_args = None
load_from="/nas_fsd/lengjing/code/dl_framework_bevfusion/work_dirs/lidar_centerhead_lanehead_occhead_release_v7_0204_step1/final_weights.pth"

sub_lr = 0.1
custom_keys={
   'pts_voxel_encoder': dict(lr_mult=sub_lr, decay_mult=1.0),
   'pts_middle_encoder': dict(lr_mult=sub_lr, decay_mult=1.0),
   'pts_backbone': dict(lr_mult=sub_lr, decay_mult=1.0),
   'img_backbone': dict(lr_mult=sub_lr, decay_mult=1.0),
   'img_neck': dict(lr_mult=sub_lr, decay_mult=1.0),
   'view_transform.frustum': dict(lr_mult=sub_lr, decay_mult=1.0),
   'view_transform.depthnet': dict(lr_mult=sub_lr, decay_mult=1.0),
   'view_transform.downsample.0': dict(lr_mult=sub_lr*2, decay_mult=1.0),
   'view_transform.downsample.1': dict(lr_mult=sub_lr*2, decay_mult=1.0),
   'view_transform.downsample.3': dict(lr_mult=sub_lr*2, decay_mult=1.0),
   'view_transform.downsample.4': dict(lr_mult=sub_lr*2, decay_mult=1.0),
   #'pts_neck': dict(lr_mult=1.0, decay_mult=1.0),
}

train_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=backend_args),
    dict(
        type='LoadPointsFromFileV2',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    # dict(
    #     type='LoadPointsFromMultiSweeps',
    #     sweeps_num=9,
    #     use_dim=[0, 1, 2, 3, 4],
    #     pad_empty_sweeps=True,
    #     remove_close=True,
    #     backend_args=backend_args),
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
        rot_lim=[0.0, 0.0],
        rand_flip=True,
        is_train=True),
    # dict(
    #     type='BEVFusionGlobalRotScaleTrans',
    #     scale_ratio_range=[0.95, 1.05],
    #     rot_range=[-0.174, 0.174],
    #     translation_std=0.0),
    #dict(type='BEVFusionRandomFlip3D'),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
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
test_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=backend_args),
    dict(
        type='LoadPointsFromFileV2',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    #dict(
    #    type='LoadPointsFromMultiSweeps',
    #    sweeps_num=3,
    #    use_dim=[0, 1, 2, 3, 4],
    #    pad_empty_sweeps=True,
    #    remove_close=True,
    #    backend_args=backend_args),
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
        #point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]),
    dict(type='Pack3DDetInputs',
        keys=['img', 'points', 'gt_bboxes_3d', 'gt_labels_3d'],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'num_pts_feats', 'num_views', 'pts_semantic_mask_path'
        ])
]

train_dataloader = dict(
    _delete_=True,
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='RepeatDataset',
        times=1,
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file=pkl_folder+train_pkl, # 'nuscenes_infos_train.pkl',#
            pipeline=train_pipeline,
            metainfo=dict(classes=class_names),
            modality=input_modality,
            test_mode=False,
            data_prefix=data_prefix,
            use_valid_flag=True,
            filter_empty_gt=False,
            # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
            # and box_type_3d='Depth' in sunrgbd and scannet dataset.
            box_type_3d='LiDAR',
            backend_args=backend_args)))
test_dataloader = dict(
    dataset=dict(pipeline=test_pipeline, metainfo=dict(classes=class_names), data_prefix=data_prefix, modality=input_modality,
                 data_root=data_root, ann_file=pkl_folder+val_pkl))
val_dataloader = dict(
    dataset=dict(pipeline=test_pipeline, metainfo=dict(classes=class_names), data_prefix=data_prefix, modality=input_modality,
                 data_root=data_root, ann_file=pkl_folder+val_pkl))
val_evaluator = dict(ann_file=data_root+pkl_folder+val_pkl,
                     limit_range=point_cloud_range)
test_evaluator = dict(ann_file=data_root+pkl_folder+val_pkl,
                      limit_range=point_cloud_range)

max_epochs = 100
train_cfg = dict(max_epochs=max_epochs, val_interval=40000)
find_unused_parameters=True
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=10),
    checkpoint=dict(type='CheckpointHook', interval=1))


optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.004, weight_decay=1e-08),
    clip_grad=None)

param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=200,
        eta_min=1e-05,
        by_epoch=True,
        begin=0,
        end=200),
]

lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_by_epoch=True,
    warmup_iters=1,
    warmup_ratio=0.1,
    min_lr_ratio=1e-4)
