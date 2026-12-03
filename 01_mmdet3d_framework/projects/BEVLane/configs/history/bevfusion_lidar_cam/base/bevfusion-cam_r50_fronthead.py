
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion'], allow_failed_imports=False)

point_cloud_range1 = [-15.0, -30.0,-10.0, 15.0, 30.0, 10.0]
voxel_size = [0.15, 0.15, 20.0]
dbound=[1.0, 35.0, 0.5]
# post_center_range=[-20, -35, -20, -35, 20, 35, 20, 35]

_dim_ = 256
_num_levels_ = 1
model = dict(
    type='BEVFusionLane',
    use_grid_mask=False,
    video_test_mode=False,
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False),
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(3,),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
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
        in_channels=_dim_,
        out_channels=_dim_,
        image_size=[480, 800],
        feature_size=[15,25],
        xbound=[point_cloud_range1[0], point_cloud_range1[3], voxel_size[0]],
        ybound=[point_cloud_range1[1], point_cloud_range1[4], voxel_size[1]],
        zbound=[point_cloud_range1[2], point_cloud_range1[5], voxel_size[2]],
        dbound=dbound,
        downsample=2))