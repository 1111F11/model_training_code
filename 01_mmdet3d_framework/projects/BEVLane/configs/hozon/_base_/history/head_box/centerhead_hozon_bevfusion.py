# _base_ = [
    # '../frontend_camera_bevfusion/dataset_loader_hozon_camera_box.py']
    # '../dataset/dataset_loader_hozon_camera_box.py']
custom_imports = dict(imports=['projects.BEVLane.lane'])
# post_center_range = [-10.0, -45.0, -10.0, 164.0, 45., 10.0]#[-64, -64, -10.0, 64, 64, 10.0]
post_center_range1 = [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0]
# voxel_size = [0.15, 0.15, 8.0]#[0.2, 0.2, 8]
# voxel_size = [0.1, 0.1, 0.2]
voxel_size1 = [0.1, 0.1, 0.2]
point_cloud_range1 = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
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
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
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
        scale_factor=2),
    pts_bbox_head=dict(
        type='CenterHead',
        in_channels=256,#sum([128, 128, 128]),
        tasks=[
            dict(num_class=1, class_names=['smallvehicle']),
            dict(num_class=1, class_names=['bigvehicle']),
            dict(num_class=2, class_names=['bicyclist', 'tricyclist']),
            dict(num_class=2, class_names=['pedestrian', 'cone']),
            dict(num_class=1, class_names=['trafficbarrier'])
        ],
        common_heads=dict(
            reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
        share_conv_channel=64,
        bbox_coder=dict(
            type='CenterPointBBoxCoder',
            post_center_range=post_center_range1,
            pc_range=point_cloud_range1,
            max_num=500,
            score_threshold=0.1,
            out_size_factor=8,
            voxel_size=voxel_size1[:2],
            code_size=9),
        separate_head=dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean'),
        loss_bbox=dict(
            type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
        norm_bbox=True,
    # model training and testing settings
        train_cfg=dict(
            # pts=dict(
            grid_size=[1024, 1024, 1],
            point_cloud_range=point_cloud_range1,
            voxel_size=voxel_size1,
            out_size_factor=8,
            dense_reg=1,
            gaussian_overlap=0.1,
            max_objs=500,
            min_radius=2,
            code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]),
        test_cfg=dict(
        # pts=dict(
            post_center_limit_range=post_center_range1,
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[4, 12, 10, 1, 0.85, 0.175],
            # min_radius=[2.0, 4.0, 0.8, 0.5, 0.8, 0.2, 2.0],
            score_threshold=0.1,
            pc_range=[-54.0, -54.0],
            #pc_range=point_cloud_range[:2],
            out_size_factor=8,
            voxel_size=voxel_size1[:2],
            nms_type='rotate',
            pre_max_size=1000,
            post_max_size=83,
            nms_thr=0.2))
)
