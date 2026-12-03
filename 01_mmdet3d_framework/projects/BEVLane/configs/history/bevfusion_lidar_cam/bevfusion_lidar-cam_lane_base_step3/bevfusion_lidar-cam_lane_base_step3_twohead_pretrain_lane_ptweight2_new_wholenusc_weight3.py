_base_ = [
    '../bevfusion_lidar-cam_lane_base/bevfusion_lidar-cam_lane_nusc_fullatten_voxel0075_base.py'
]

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
        loss_cls=dict(loss_weight=24.0),
        loss_pts=dict(type='mmdet.L1Loss', loss_weight=80.0),
         train_cfg=dict(
            assigner=dict(
                cls_cost=dict(type='mmdet.FocalLossCost', weight=24.0),
                pts_cost=dict(type='OrderedPtsL1Cost', weight=80)))))

train_dataloader = dict(
    batch_size=4)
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
load_from='work_dirs/bevfusion_lidar-cam_lane_base_step3_twohead_pretrain_lane_ptweight2_new/epoch_50.pth'
# load_from='work_dirs/bevfusion_lidar-cam_lane_base_step2_boxhead/epoch_5.pth'
# load_from='combine.pth'