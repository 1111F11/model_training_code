_base_ = [
    '../bevfusion_lidar-cam_lane_base/bevfusion_lidar-cam_lane_nusc_fullatten_voxel0075_base.py'
]

post_center_range=[-28.2, -61.2, -10.0, 28.2, 61.2, 10.0]
voxel_size = [0.075, 0.075, 0.2]
# point_cloud_range = [-18, -54.0, -5.0, 18, 54, 3.0]
point_cloud_range = [-18, -54.0, -5.0, 18, 54, 3.0]
bev_h_ = 180
bev_w_ = 60
segmap_h_ = 200
segmap_w_ = 64
in_channels=512
hidden_channel=256
# For nuScenes we usually do 10-class detection
dataset_type = 'NuScenesSemanticDataset'
map_lane_type_classes = ['divider', 'ped_crossing','boundary']
num_map_lane_type_classes = len(map_lane_type_classes)
num_map_classes = len(map_lane_type_classes)
norm_cfg = dict(type='SyncBN', requires_grad=True)

model = dict(
    bbox_head=dict(
        loss_cls=dict(loss_weight=1.0),
        loss_heatmap=dict(
            type='mmdet.GaussianFocalLoss', loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.L1Loss',loss_weight=0.25)),
        train_cfg=dict(
            assigner=dict(
                cls_cost=dict(weight=0.15),
                reg_cost=dict(type='BBoxBEVL1Cost', weight=0.25),
                iou_cost=dict(type='IoU3DCost', weight=0.25))),
    lane_head=dict(
        bev_h=bev_h_,
        bev_w=bev_w_,
        bbox_coder=dict(
            post_center_range=post_center_range,
            pc_range=point_cloud_range),
        loss_cls=dict(loss_weight=8.0),
        loss_pts=dict(type='mmdet.L1Loss', loss_weight=40.0),
         train_cfg=dict(
            assigner=dict(
                cls_cost=dict(type='mmdet.FocalLossCost', weight=8.0),
                pts_cost=dict(type='OrderedPtsL1Cost', weight=40)))),
    seg_head=dict(
        type='HDMapNetHead',
        bev_h=bev_h_,
        bev_w=bev_w_,
        segmap_size=(segmap_h_, segmap_w_),
        use_lidar=True,
        hidden_channel=hidden_channel,
        bias=True,
        out_channels=num_map_classes,
        embedded_dim = 16,
        direction_dim = 36,
        in_channels=in_channels,
        in_index=3,
        channels=512,
        dropout_ratio=0.1,
        num_classes=num_map_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[
            dict(type='SimpleLoss', loss_name='loss_semantic', pos_weight=1.0),
            dict(type='DiscriminativeLoss',loss_name='loss_embedded', embed_dim=16, delta_v=0.5, delta_d=3.0),
            dict(type='BCELoss', loss_name='loss_direction', reduction='none')
        ]))

train_dataloader = dict(
    batch_size=1,
    dataset=dict(
        dataset=dict(
            type=dataset_type,
            pc_range=point_cloud_range,
            bev_size=(bev_h_,bev_w_)))
)

val_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        pc_range=point_cloud_range,
        bev_size=(bev_h_,bev_w_)))


optim_wrapper = dict(
    # TODO Add Amp
    # type='AmpOptimWrapper',
    # loss_scale='dynamic',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={
        'img_backbone': dict(lr_mult=0.1),
    }),
    clip_grad=dict(max_norm=35, norm_type=2))

num_epochs = 50

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0 / 3,
        begin=0,
        end=500,
        by_epoch=False),
    dict(
        type='CosineAnnealingLR',
        # TODO Figure out what T_max
        T_max=num_epochs,
        by_epoch=True,
    )
]
train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=num_epochs)
find_unused_parameters = True
load_from='work_dirs/bevfusion_lidar-cam_lane_base_step2_lanehead_boxhead_seghead/epoch_9.pth'