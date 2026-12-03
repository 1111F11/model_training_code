custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj'], allow_failed_imports=False)

post_center_range = [-70.0, -45.0, -10.0, 164.0, 45., 10.0]#[-64, -64, -10.0, 64, 64, 10.0]
voxel_size = [0.15, 0.15, 8.0]#[0.2, 0.2, 8]
# feat_size : 720 , 720, 1
model = dict(
    type='BevFusion2D',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        pad_size_divisor=32,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False,
        voxel=True,
        voxel_layer=dict(
            max_num_points=32,
            voxel_size=voxel_size,
            max_voxels=(30000, 40000))),
    pts_voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=4,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,#(0.2, 0.2, 8),
        norm_cfg=dict(type='BN1d', eps=1e-3, momentum=0.01),
        legacy=False),
    pts_middle_encoder=dict(
        type='PointPillarsScatter', in_channels=64, output_shape=(512, 1024)),
        #type='PointPillarsScatter', in_channels=64, output_shape=(512, 512)),
    pts_backbone=dict(
        type='SECOND_sapp',
        in_channels=64,
        out_channels=[64, 128, 256, 288],
        layer_nums=[3, 5, 5, 2],
        layer_strides=[2, 2, 2, 4],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)),
    fusion_backbone=dict(
        type='SECOND',
        in_channels=256,
        out_channels=[128, 256, 384],
        layer_nums=[3, 3, 3],
        layer_strides=[1, 2, 2],
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)),
    pts_neck=dict(
        type='FPN_hozon',
        in_channels=[384, 256, 128],
        out_channels=[256, 128, 128],
        upsample_strides=[2, 2, 1],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True),
    pts_bbox_head=dict(
        type='CenterHeadRes8',
        in_channels=128,#sum([128, 128, 128]),
        tasks=[
            dict(num_class=1, class_names=['smallvehicle']),
            dict(num_class=3, class_names=['bigtruck','middletruck','minitruck']),
            dict(num_class=3, class_names=['bigbus','middlebus','minibus']),
            dict(num_class=5, class_names=['bicycle','emotorbicycle','cyclist','emotorbicyclist','tricyclist']),
            dict(num_class=1, class_names=['pedestrian']),
            dict(num_class=1, class_names=['cone']),
            dict(num_class=1, class_names=['waterhorse']),
            dict(num_class=1, class_names=['crashbarrels']) ############['cone'],['crashbarrels']这2类heading拍死为0度 ---centerpoint_head.py 430行记得修改
        ],
        common_heads=dict(
            reg=(2, 4), height=(1, 2), dim=(3, 2), rot_lb=(8, 4), rot_off=(16, 4), vel=(2, 2)),
        share_conv_channel=64,
        num_heatmap_convs=4,
        bbox_coder=dict(
            type='CenterPointAlpha8BBoxCoder',
            post_center_range=post_center_range,
            max_num=500,
            score_threshold=0.1,
            out_size_factor=8,
            voxel_size=voxel_size[:2],
            code_size=9),
        separate_head=dict(type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean', loss_weight=2.0),
        loss_bbox=dict(type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
        loss_rot_cls= dict( type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=500.0),
        loss_rot_offset = dict( type='mmdet.SmoothL1Loss', beta=1.0 / 9.0, loss_weight=10.0),      
        norm_bbox=True),
    # model training and testing settings
    train_cfg=dict(
        pts=dict(
            #grid_size=[512, 512, 1],
            grid_size=[1440, 512, 1],
            voxel_size=voxel_size,
            out_size_factor=8,
            dense_reg=1,
            gaussian_overlap=0.1,
            max_objs=500,
            min_radius=1,
            code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])),
    test_cfg=dict(
        pts=dict(
            post_center_limit_range=post_center_range,
            max_per_img=500,
            max_pool_nms=False,
            #min_radius=[4, 12, 10, 1, 0.85, 0.175],
            min_radius=[2.0, 4.0, 0.8, 0.5, 0.8, 0.2, 2.0],
            score_threshold=0.1,
            pc_range=[-54.0, -54.0],
            #pc_range=point_cloud_range[:2],
            out_size_factor=8,
            voxel_size=voxel_size[:2],
            nms_type='rotate',
            pre_max_size=1000,
            post_max_size=83,
            nms_thr=0.1)))
