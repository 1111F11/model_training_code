
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVOcc.bevocc'], allow_failed_imports=False)

point_cloud_range1 = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
voxel_size = [0.15, 0.15, 8.0]#[0.2, 0.2, 8]

_dim_ = 256
_num_levels_ = 1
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
            point_cloud_range=point_cloud_range1,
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
        type='PointPillarsScatter', in_channels=64, output_shape=(512, 1440)),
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
        upsample_strides=[2, 2, 2],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True))