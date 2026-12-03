custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

post_center_range = [-40.0, -72.0, -10.0, 40.0, 164.0, 10.0] #[-80, -70, -10.0, 180, 70, 10.0]
voxel_size = [0.0375, 0.15, 8.0]#[0.2, 0.2, 8]
# feat_size : 1440 , 1600, 1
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
            max_num_points=20,
            voxel_size=voxel_size,
            max_voxels=(30000, 40000))),
    pts_voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=5,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,#(0.2, 0.2, 8),
        norm_cfg=dict(type='BN1d', eps=1e-3, momentum=0.01),
        legacy=False),
    pts_middle_encoder=dict(
        type='PointPillarsScatter', in_channels=64, output_shape=(1440, 1600)),
        #type='PointPillarsScatter', in_channels=64, output_shape=(512, 512)),
    pts_backbone=dict(
        type='SECOND_sapp',
        in_channels=64,
        out_channels=[64, 128, 256, 288],
        layer_nums=[3, 5, 5, 2],
        layer_strides=[2, 2, 2, 5],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)),
    fusion_backbone=dict(
        type='SECOND',
        in_channels=256,
        out_channels=[128, 256],
        layer_nums=[3, 3],
        layer_strides=[1, 2],
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)),
    pts_neck=dict(
        type='SECONDFPN',
        in_channels=[128, 256],
        out_channels=[128, 128],
        # upsample_strides=[2, 4],
        upsample_strides=[1, 2],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True),
    pts_bbox_head=dict(
        type='CenterHead',
        in_channels=256,#sum([128, 128, 128]),
        tasks=[
            dict(num_class=1, class_names=['car']),
            dict(num_class=2, class_names=['truck', 'construction_vehicle']),
            dict(num_class=2, class_names=['bus', 'trailer']),
            dict(num_class=1, class_names=['barrier']),
            dict(num_class=2, class_names=['motorcycle', 'bicycle']),
            dict(num_class=2, class_names=['pedestrian', 'traffic_cone']),
        ],
        common_heads=dict(
            reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
        share_conv_channel=64,
        bbox_coder=dict(
            type='CenterPointBBoxCoder',
            post_center_range=post_center_range,
            max_num=500,
            score_threshold=0.1,
            out_size_factor=8,
            voxel_size=voxel_size[:2],
            code_size=9),
        separate_head=dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean'),
        loss_bbox=dict(
            type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
        norm_bbox=True),
    # model training and testing settings
    train_cfg=dict(
        pts=dict(
            #grid_size=[512, 512, 1],
            grid_size=[1600, 1440, 1],
            voxel_size=voxel_size,
            out_size_factor=8,
            dense_reg=1,
            gaussian_overlap=0.1,
            max_objs=500,
            min_radius=2,
            code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])),
    test_cfg=dict(
        pts=dict(
            post_center_limit_range=post_center_range,
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[4, 12, 10, 1, 0.85, 0.175],
            score_threshold=0.1,
            #pc_range=[-51.2, -51.2],
            pc_range=[-62.0, -54.0],
            out_size_factor=8,
            voxel_size=voxel_size[:2],
            nms_type='rotate',
            pre_max_size=1000,
            post_max_size=83,
            nms_thr=0.2)))

    # pts_bbox_head=dict(
    #     type='TransFusionHead',
    #     num_proposals=200,
    #     auxiliary=True,
    #     in_channels=128*3, #512,
    #     hidden_channel=128,
    #     num_classes=10,
    #     nms_kernel_size=3,
    #     bn_momentum=0.1,
    #     num_decoder_layers=1,
    #     decoder_layer=dict(
    #         type='TransformerDecoderLayer',
    #         self_attn_cfg=dict(embed_dims=128, num_heads=8, dropout=0.1),
    #         cross_attn_cfg=dict(embed_dims=128, num_heads=8, dropout=0.1),
    #         ffn_cfg=dict(
    #             embed_dims=128,
    #             feedforward_channels=256,
    #             num_fcs=2,
    #             ffn_drop=0.1,
    #             act_cfg=dict(type='ReLU', inplace=True),
    #         ),
    #         norm_cfg=dict(type='LN'),
    #         pos_encoding_cfg=dict(input_channel=2, num_pos_feats=128)),
    # train_cfg=dict(
    #     dataset='nuScenes',
    #     point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
    #     grid_size=[512, 512, 1],
    #     voxel_size=[0.2, 0.2, 8.],
    #     out_size_factor=4,
    #     gaussian_overlap=0.1,
    #     min_radius=2,
    #     pos_weight=-1,
    #     #code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2],
    #     code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    #     assigner=dict(
    #         type='HungarianAssigner3D',
    #         iou_calculator=dict(type='BboxOverlaps3D', coordinate='lidar'),
    #         cls_cost=dict(
    #             type='mmdet.FocalLossCost',
    #             gamma=2.0,
    #             alpha=0.25,
    #             weight=0.15),
    #         reg_cost=dict(type='BBoxBEVL1Cost', weight=0.25),
    #         iou_cost=dict(type='IoU3DCost', weight=0.25))),
    # test_cfg=dict(
    #     dataset='nuScenes',
    #     grid_size=[512, 512, 1],
    #     out_size_factor=4,
    #     voxel_size=[0.2, 0.2],
    #     pc_range=[-54.0, -54.0],
    #     nms_type=None),
    # common_heads=dict(
    #     center=[2, 2], height=[1, 2], dim=[3, 2], rot=[2, 2], vel=[2, 2]),
    #     #center=[2, 2], height=[1, 2], dim=[3, 2], rot=[2, 2]),
    # bbox_coder=dict(
    #     type='TransFusionBBoxCoder',
    #     pc_range=[-51.2, -51.2],
    #     post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
    #     score_threshold=0.0,
    #     out_size_factor=8,
    #     voxel_size=[0.2, 0.2],
    #     code_size=10),
    # loss_cls=dict(
    #     type='mmdet.FocalLoss',
    #     use_sigmoid=True,
    #     gamma=2.0,
    #     alpha=0.25,
    #     reduction='mean',
    #     loss_weight=1.0),
    # loss_heatmap=dict(
    #     type='mmdet.GaussianFocalLoss', reduction='mean', loss_weight=2.0),
    # loss_bbox=dict(
    #     type='mmdet.L1Loss', reduction='mean', loss_weight=0.25)))

