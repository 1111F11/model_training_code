data_root = 'data/multimodal_data/pkl/pkl_bevlane_arrow_split_v103_noroadedge_1120/2023-08-28_data_4d_occlude_7v_resize_HozonDataLaneArrowSplitNoEdge_V3'
test_pkl = 'train_normal_18858_stop_line_1769_cross_guide_line_29_fishbone_20.pkl'
val_pkl = 'train_normal_18858_stop_line_1769_cross_guide_line_29_fishbone_20.pkl'
work_dir = 'work_dirs/inference/obj/bevfusion_lidar-cam_pillar015_second_secfpn_8xb4-cyclic-20e_hozon_5_cnwfuser_rot/infer_2023-08-28/'

# data_root = 'data/multimodal_data/pkl/pkl_test/pkl_obj_occlude/'
# test_pkl = 'ped_crossing_bad1.pkl'
# val_pkl = test_pkl
# work_dir = data_root

# data_root = 'data/multimodal_data/trainval_pkl/pkl_bevlane_arrow_split_v103_noroadedge_1120/train_bevlane1120_noroadedge'
# val_pkl = 'train_normal_997981_stop_line_60934_fishbone_29557_cross_guide_line_1276.pkl'
# test_pkl = val_pkl
# work_dir = data_root

dataset_type = 'HozonLocalMapDatasetV3'
point_cloud_range = [
    -64.0,
    -38.4,
    -3.0,
    152.0,
    38.4,
    5.0,
]
class_names = [
    'smallvehicle',
    'bigvehicle',
    'bicycle',
    'bicyclist',
    'pedestrian',
    'tricyclist',
    'cone',
    'waterhorse',
    'crashbarrels',
]
metainfo = dict(classes=[
    'car',
    'truck',
    'trailer',
    'bus',
    'construction_vehicle',
    'bicycle',
    'motorcycle',
    'pedestrian',
    'traffic_cone',
    'barrier',
])
# dataset_type = 'HozonDataset'
# data_root = 'data/hozon/'
input_modality = dict(use_lidar=True, use_camera=True)
data_prefix = dict(
    pts='',
    img='',
    sweeps='',
    CAM_FRONT='',
    CAM_FRONT_LEFT='',
    CAM_FRONT_RIGHT='',
    CAM_BACK='',
    CAM_BACK_RIGHT='',
    CAM_BACK_LEFT='')
backend_args = None
train_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=None),
    dict(
        type='LoadPointsFromFileV2',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=None),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False),
    dict(
        type='ImageAug3D',
        final_dim=[
            480,
            800,
        ],
        resize_lim=[
            0.47,
            0.625,
        ],
        bot_pct_lim=[
            0.0,
            0.0,
        ],
        rot_lim=[
            0.0,
            0.0,
        ],
        rand_flip=True,
        is_train=True),
    dict(
        type='BEVFusionGlobalRotScaleTrans',
        scale_ratio_range=[
            0.95,
            1.05,
        ],
        rot_range=[
            -0.174,
            0.174,
        ],
        translation_std=0.0),
    dict(
        type='PointsRangeFilter',
        point_cloud_range=[
            -64.0,
            -38.4,
            -3.0,
            152.0,
            38.4,
            5.0,
        ]),
    dict(
        type='ObjectRangeFilter',
        point_cloud_range=[
            -64.0,
            -38.4,
            -3.0,
            152.0,
            38.4,
            5.0,
        ]),
    dict(
        type='ObjectNameFilter',
        classes=[
            'smallvehicle',
            'bigvehicle',
            'bicycle',
            'bicyclist',
            'pedestrian',
            'tricyclist',
            'cone',
            'waterhorse',
            'crashbarrels',
        ]),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=[
            'points',
            'img',
            'gt_bboxes_3d',
            'gt_labels_3d',
            'gt_bboxes',
            'gt_labels',
            'gt_seg_map',
        ],
        meta_keys=[
            'cam2img',
            'ori_cam2img',
            'lidar2cam',
            'lidar2img',
            'cam2lidar',
            'ori_lidar2img',
            'img_aug_matrix',
            'box_type_3d',
            'sample_idx',
            'lidar_path',
            'img_path',
            'transformation_3d_flow',
            'pcd_rotation',
            'pcd_scale_factor',
            'pcd_trans',
            'img_aug_matrix',
            'lidar_aug_matrix',
            'num_pts_feats',
        ]),
]
test_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=None),
    dict(
        type='LoadPointsFromFileV2',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=None),
    dict(
        type='ImageAug3D',
        final_dim=[
            480,
            800,
        ],
        resize_lim=[
            0.48,
            0.48,
        ],
        bot_pct_lim=[
            0.0,
            0.0,
        ],
        rot_lim=[
            0.0,
            0.0,
        ],
        rand_flip=False,
        is_train=False),
    dict(
        type='PointsRangeFilter',
        point_cloud_range=[
            -64.0,
            -38.4,
            -3.0,
            152.0,
            38.4,
            5.0,
        ]),
    dict(
        type='Pack3DDetInputs',
        keys=[
            'img',
            'points',
            'gt_bboxes_3d',
            'gt_labels_3d',
        ],
        meta_keys=[
            'cam2img',
            'ori_cam2img',
            'lidar2cam',
            'lidar2img',
            'cam2lidar',
            'ori_lidar2img',
            'img_aug_matrix',
            'box_type_3d',
            'sample_idx',
            'lidar_path',
            'img_path',
            'num_pts_feats',
            'num_views',
        ]),
]
eval_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        backend_args=None),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=10,
        test_mode=True,
        backend_args=None),
    dict(type='Pack3DDetInputs', keys=[
        'points',
    ]),
]

map_classes_line1 = ['normal', 'fishbone', 'stop_line',  'cross_guide_line']
map_classes1 = map_classes_line1
map_classes_polygon1 = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'no_parking_zone', 'slow_down']
map_classes_edge1 = ['road_edge']

class_names = [
#    'smallvehicle','bigvehicle','bicyclist','pedestrian','tricyclist','cone', 'trafficbarrier','bicycle'
   'smallvehicle','bigvehicle','bicycle','bicyclist','pedestrian','tricyclist', 'cone', 'waterhorse','crashbarrels'
] # 'bicycle'
# map_classes = ['normal', 'fishbone']
metainfo = dict(classes=class_names)
meatinfo_map = dict(classes=map_classes_line1)
point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
# point_cloud_range_map = [-20.0, -15.0, -3.0, 60.0, 15.0, 5.0]
point_cloud_range_map = [-20.0, -15.0, -3.0, 80.8, 15.0, 5.0]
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
            'gt_lanes_3d', 'gt_lanes_label', 'gt_lanes_attr',
            'gt_lanes_3d_polygon', 'gt_lanes_label_polygon','gt_lanes_attr_polygon',
            'gt_lanes_3d_splitpoint', 'gt_lanes_label_splitpoint','gt_lanes_attr_splitpoint',
            'gt_lanes_3d_roadedge', 'gt_lanes_label_roadedge','gt_lanes_attr_roadedge'
        ],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans', 'img_aug_matrix',
            'lidar_aug_matrix', 'num_pts_feats'
        ])
]

val_dataloader = dict(
    batch_size=4,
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
    data_root='data/hozon/',
    ann_file=
    'data/hozon/trainval_pkl_obj/train_20231109_data_bevfusion_7v_resize_v5/val_smallvehicle_31580_bicyclist_7536_bigvehicle_6009_cone_5991_bicycle_2961.pkl',
    backend_args=None,
    limit_range=[
        -64.0,
        -38.4,
        -3.0,
        152.0,
        38.4,
        5.0,
    ])
test_evaluator = dict(
    type='HozonMetric',
    data_root='data/hozon/',
    ann_file=
    'data/hozon/trainval_pkl_obj/train_20231109_data_bevfusion_7v_resize_v5/val_smallvehicle_31580_bicyclist_7536_bigvehicle_6009_cone_5991_bicycle_2961.pkl',
    backend_args=None,
    limit_range=[
        -64.0,
        -38.4,
        -3.0,
        152.0,
        38.4,
        5.0,
    ])
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    type='Det3DLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ],
    name='visualizer')
custom_imports = dict(
    imports=[
        'projects.BEVFusion.bevfusion',
        'projects.BEVLane.lane',
        'projects.BEVOcc.bevocc',
    ],
    allow_failed_imports=False)
post_center_range = [
    -70.0,
    -45.0,
    -10.0,
    164.0,
    45.0,
    10.0,
]
voxel_size = [
    0.15,
    0.15,
    8.0,
]
model = dict(
    type='BevFusion2D',
    data_preprocessor=dict(
        type='FailureTrainingDataPreprocessor',
        pad_size_divisor=32,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        std=[
            58.395,
            57.12,
            57.375,
        ],
        bgr_to_rgb=False,
        voxel=True,
        voxel_layer=dict(
            max_num_points=20,
            voxel_size=[
                0.15,
                0.15,
                8.0,
            ],
            max_voxels=(
                30000,
                40000,
            ),
            point_cloud_range=[
                -64.0,
                -38.4,
                -3.0,
                152.0,
                38.4,
                5.0,
            ]),
        drop_rate=0.5),
    pts_voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=4,
        feat_channels=[
            64,
        ],
        with_distance=False,
        voxel_size=[
            0.15,
            0.15,
            8.0,
        ],
        norm_cfg=dict(type='BN1d', eps=0.001, momentum=0.01),
        legacy=False,
        point_cloud_range=[
            -64.0,
            -38.4,
            -3.0,
            152.0,
            38.4,
            5.0,
        ]),
    pts_middle_encoder=dict(
        type='PointPillarsScatter', in_channels=64, output_shape=(
            512,
            1440,
        )),
    pts_backbone=dict(
        type='SECOND_sapp',
        in_channels=64,
        out_channels=[
            64,
            128,
            256,
            288,
        ],
        layer_nums=[
            3,
            5,
            5,
            2,
        ],
        layer_strides=[
            2,
            2,
            2,
            4,
        ],
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)),
    fusion_backbone=dict(
        type='SECOND',
        in_channels=256,
        out_channels=[
            128,
            256,
            384,
        ],
        layer_nums=[
            3,
            3,
            3,
        ],
        layer_strides=[
            1,
            2,
            2,
        ],
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)),
    pts_neck=dict(
        type='FPN_hozon',
        in_channels=[
            384,
            256,
            128,
        ],
        out_channels=[
            256,
            128,
            128,
        ],
        upsample_strides=[
            2,
            2,
            1,
        ],
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True),
    pts_bbox_head=dict(
        type='CenterHeadRes8',
        in_channels=128,
        tasks=[
            dict(num_class=1, class_names=[
                'smallvehicle',
            ]),
            dict(num_class=1, class_names=[
                'bigvehicle',
            ]),
            dict(
                num_class=3,
                class_names=[
                    'bicyclist',
                    'tricyclist',
                    'bicycle',
                ]),
            dict(num_class=1, class_names=[
                'pedestrian',
            ]),
            dict(num_class=1, class_names=[
                'cone',
            ]),
            dict(num_class=2, class_names=[
                'waterhorse',
                'crashbarrels',
            ]),
        ],
        common_heads=dict(
            reg=(
                2,
                2,
            ),
            height=(
                1,
                2,
            ),
            dim=(
                3,
                2,
            ),
            rot_lb=(
                8,
                2,
            ),
            rot_off=(
                16,
                2,
            ),
            vel=(
                2,
                2,
            )),
        share_conv_channel=64,
        bbox_coder=dict(
            type='CenterPointAlpha8BBoxCoder',
            post_center_range=[
                -70.0,
                -45.0,
                -10.0,
                164.0,
                45.0,
                10.0,
            ],
            max_num=500,
            score_threshold=0.1,
            out_size_factor=8,
            voxel_size=[
                0.15,
                0.15,
            ],
            code_size=9,
            pc_range=[
                -64.0,
                -38.4,
            ]),
        separate_head=dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean'),
        loss_bbox=dict(
            type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
        norm_bbox=True),
    train_cfg=dict(
        pts=dict(
            grid_size=[
                1440,
                512,
                1,
            ],
            voxel_size=[
                0.15,
                0.15,
                8.0,
            ],
            out_size_factor=8,
            dense_reg=1,
            gaussian_overlap=0.1,
            max_objs=500,
            min_radius=2,
            code_weights=[
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.0,
                0.0,
            ],
            point_cloud_range=[
                -64.0,
                -38.4,
                -3.0,
                152.0,
                38.4,
                5.0,
            ])),
    test_cfg=dict(
        pts=dict(
            post_center_limit_range=[
                -70.0,
                -45.0,
                -10.0,
                164.0,
                45.0,
                10.0,
            ],
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[
                2.0,
                4.0,
                0.8,
                0.5,
                0.8,
                0.2,
                2.0,
            ],
            score_threshold=0.1,
            pc_range=[
                -64.0,
                -38.4,
            ],
            out_size_factor=8,
            voxel_size=[
                0.15,
                0.15,
            ],
            nms_type='rotate',
            pre_max_size=1000,
            post_max_size=83,
            nms_thr=0.2)),
    train_backbone=True,
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(
            1,
            2,
            3,
        ),
        frozen_stages=-1,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        norm_eval=False,
        style='pytorch'),
    img_neck=dict(
        type='GeneralizedLSSFPN',
        in_channels=[
            512,
            1024,
            2048,
        ],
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
        image_size=[
            480,
            800,
        ],
        feature_size=[
            60,
            100,
        ],
        xbound=[
            -64.0,
            152.0,
            1.2,
        ],
        ybound=[
            -38.4,
            38.4,
            1.2,
        ],
        zbound=[
            -3.0,
            5.0,
            8.0,
        ],
        dbound=[
            1.0,
            155.0,
            2.0,
        ],
        downsample=1),
    fusion_layer=dict(
        type='CnwFuser2', in_channels=[
            80,
            256,
        ], out_channels=256))
lr = 0.0001
max_epochs = 70
turn_point = 2
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=0.0001, betas=(
            0.95,
            0.99,
        ), weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2))
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=2,
        eta_min=0.001,
        begin=0,
        end=2,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingLR',
        T_max=68,
        eta_min=1e-09,
        begin=2,
        end=70,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=2,
        eta_min=0.8947368421052632,
        begin=0,
        end=2,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=68,
        eta_min=1,
        begin=2,
        end=70,
        by_epoch=True,
        convert_to_iter_based=True),
]
train_cfg = dict(by_epoch=True, max_epochs=70, val_interval=4000)
val_cfg = dict()
test_cfg = dict()
auto_scale_lr = dict(enable=False, base_batch_size=48)
default_scope = 'mmdet3d'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'))
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = 'work_dirs/1113_pillar_lidar-cam_forzen_backbone_cnwfuser_rot_aug_compare/epoch_70.pth'
resume = False
pkl_folder = 'trainval_pkl_obj/train_20231109_data_bevfusion_7v_resize_v5/'
train_pkl = 'train_smallvehicle_597409_bicyclist_140792_cone_118001_bigvehicle_117573_bicycle_54096.pkl'
val_pkl = 'val_smallvehicle_31580_bicyclist_7536_bigvehicle_6009_cone_5991_bicycle_2961.pkl'
sub_lr = 0.1
custom_keys = dict({
    'pts_voxel_encoder':
    dict(lr_mult=0.1, decay_mult=1.0),
    'pts_middle_encoder':
    dict(lr_mult=0.1, decay_mult=1.0),
    'pts_backbone':
    dict(lr_mult=0.1, decay_mult=1.0),
    'img_backbone':
    dict(lr_mult=0.1, decay_mult=1.0),
    'img_neck':
    dict(lr_mult=0.1, decay_mult=1.0),
    'view_transform.frustum':
    dict(lr_mult=0.1, decay_mult=1.0),
    'view_transform.depthnet':
    dict(lr_mult=0.1, decay_mult=1.0),
    'view_transform.downsample.0':
    dict(lr_mult=0.2, decay_mult=1.0),
    'view_transform.downsample.1':
    dict(lr_mult=0.2, decay_mult=1.0),
    'view_transform.downsample.3':
    dict(lr_mult=0.2, decay_mult=1.0),
    'view_transform.downsample.4':
    dict(lr_mult=0.2, decay_mult=1.0)
})
find_unused_parameters = True
launcher = 'none'
