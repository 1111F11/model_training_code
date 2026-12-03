'''
Description: Change voxel size to 0.8
version: V6 exp
Author: lengjing
Date: 2023-12-11 10:32:39
LastEditors: lengjing
LastEditTime: 2023-12-27 18:22:02
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/_base_/frontend_lidar_camera/exp/exp_voxel_1227/frontend_lidar_cam_base_bevfusion_v5_vox01_1227.py
'''

# If point cloud range is changed, the models should also change their point
# cloud range accordingly
# xbound=[-64.0, 152.0 ,1.2] # org: h 180
# ybound=[-38.4, 38.4, 1.2] # org: w 64
# voxel_size = [0.15, 0.15, 8.0] # org: 0.15
# xbound=[-64.0, 152.0 ,0.8] # change1: voxel_size : 0.8 -> 1,2, h:180 -> 270
xbound=[-50.0, 142.0 ,0.8] # change1: voxel_size : 0.8 -> 1,2, h:180 -> 240
ybound=[-38.4, 38.4, 0.8] # change2: voxel_size : 0.8 -> 1,2, w: 64 -> 96
zbound=[-3.0, 5.0, 8.0]
dbound=[1.0, 155.0, 2.0]
voxel_size = [0.1, 0.1, 8.0] # change3: voxel_size : 0.15 -> 0.1

# point_cloud_range1 = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0] # org
point_cloud_range1 =[-50.0,-38.4, -3.0, 142.0, 38.4, 5.0] # change1
# lidar_point_cloud_range1 = [-1.6, -38.4, -3.0, 152.0, 38.4, 5.0] # org
lidar_point_cloud_range1 = [-1.6, -38.4, -3.0, 142.0, 38.4, 5.0] # change2
model = dict(
    type='BEVFusionLane2DConv',
    lidar_padding_size = 180-128,
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        pad_size_divisor=32,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False,
        voxel=True,
        voxel_layer=dict(
            max_num_points=32, # change1:20 -> 32
            voxel_size=voxel_size,
            max_voxels=(30000, 40000),
            point_cloud_range=lidar_point_cloud_range1)), # change2:point_cloud_range -> lidar_point_cloud_range
    pts_voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=4,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,#(0.1, 0.1, 8),
        norm_cfg=dict(type='BN1d', eps=1e-3, momentum=0.01),
        legacy=False,
        point_cloud_range=lidar_point_cloud_range1),# change3:point_cloud_range -> lidar_point_cloud_range
    pts_middle_encoder=dict(
        # type='PointPillarsScatter', in_channels=64, output_shape=(512, 1024)), #org:(512, 1440) -> (512, 1024)
        type='PointPillarsScatter', in_channels=64, output_shape=(768,1436)), #change4:(512, 1440) -> (512, 1024) -> (768,1436)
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
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        pretrained='ckpts/resnet50-19c8e357.pth'),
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
        xbound=xbound, # 360
        ybound=ybound,  # 180
        zbound=zbound,
        dbound=dbound,
        downsample=1),
    fusion_layer=dict(
        type='CnwFuser2', in_channels=[256, 256], out_channels=256, kernel_size=1)
    )