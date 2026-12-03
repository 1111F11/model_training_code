# If point cloud range is changed, the models should also change their point
# cloud range accordingly
# xbound=[-64.0, 152.0 ,0.6]
# ybound=[-38.4, 38.4, 0.6]
# zbound=[-3.0, 5.0, 8.0]
# dbound=[1.0, 155.0, 2.0]
xbound=[-51.2, 51.2, 0.8]
ybound=[-51.2, 51.2, 0.8]
zbound=[-10.0, 10.0, 20.0]
dbound=[1.0, 60.0, 1.0]
model = dict(
    type='BEVFusionLane',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        pad_size_divisor=32,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False,
        voxel=False),
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        pretrained='ckpts/resnet50-19c8e357.pth'),
    img_neck=dict(
        type='mmdet3d.SECONDFPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=[128, 128, 128, 128],
        upsample_strides=[0.25, 0.5, 1, 2] ,
        # norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True),
    view_transform=dict(
        type='LSSTransform',
        in_channels=512,
        out_channels=64,
        image_size=[480, 800],
        feature_size=[30, 50],
        xbound=xbound, # 360
        ybound=ybound,  # 180
        zbound=zbound,
        dbound=dbound,
        downsample=1),
    pts_backbone=dict(
        type='GeneralizedResNet',
        in_channels=64,
        blocks=[
            [2, 128, 2],
            [2, 256, 2],
            [2, 512, 1]]),
    pts_neck=dict(
        type='LSSFPN',
        in_indices=[-1, 0],
        in_channels=[512, 128],
        out_channels=256,
        scale_factor=2),)