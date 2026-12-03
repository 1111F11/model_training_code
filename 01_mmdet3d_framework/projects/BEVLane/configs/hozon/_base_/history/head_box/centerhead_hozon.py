_base_ = ['../frontend_camera_bevfusion/frontend_cam_base_bevfusion.py']
custom_imports = dict(imports=['projects.BEVFusion.bevfusion'])
post_center_range = [-10.0, -45.0, -10.0, 164.0, 45., 10.0]#[-64, -64, -10.0, 64, 64, 10.0]
voxel_size = [0.15, 0.15, 8.0]#[0.2, 0.2, 8]
model = dict(
    pts_bbox_head=dict(
        type='CenterHead',
        in_channels=128,#sum([128, 128, 128]),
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
            post_center_range=post_center_range,
            max_num=500,
            score_threshold=0.1,
            out_size_factor=4,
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
            grid_size=[1440, 512, 1],
            voxel_size=voxel_size,
            out_size_factor=4,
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
            #min_radius=[4, 12, 10, 1, 0.85, 0.175],
            min_radius=[2.0, 4.0, 0.8, 0.5, 0.8, 0.2, 2.0],
            score_threshold=0.1,
            pc_range=[-54.0, -54.0],
            #pc_range=point_cloud_range[:2],
            out_size_factor=4,
            voxel_size=voxel_size[:2],
            nms_type='rotate',
            pre_max_size=1000,
            post_max_size=83,
            nms_thr=0.2)))