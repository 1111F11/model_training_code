# If point cloud range is changed, the models should also change their point
# cloud range accordingly
xbound=[-64.0, 152.0 ,0.6]
ybound=[-38.4, 38.4, 0.6]
zbound=[-3.0, 5.0, 8.0]
dbound=[1.0, 155.0, 2.0]
_dim_=256
_num_levels_=4
model = dict(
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
        out_indices=(3,),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        pretrained='ckpts/resnet50-19c8e357.pth'),
    img_neck=dict(
        type='mmdet.FPN',
        in_channels=[2048],
        out_channels=_dim_,
        start_level=0,
        add_extra_convs='on_output',
        num_outs=_num_levels_,
        relu_before_extra_convs=True),
    view_transform=dict(
        type='LSSTransform',
        in_channels=256,
        out_channels=80,
        image_size=[480, 800],
        feature_size=[15, 25],
        xbound=xbound, # 360
        ybound=ybound,  # 180
        zbound=zbound,
        dbound=dbound,
        downsample=2),
    fusion_layer=dict(
        type='ConvFuserCameraOnly', in_channels=80, out_channels=128))