_base_ = [
    '../../_base/bevfusion_lidar-cam_r50_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py'
]

model = dict(
    img_backbone=dict(
        frozen_stages=1)
    )
optim_wrapper = dict(
    # TODO Add Amp
    # type='AmpOptimWrapper',
    # loss_scale='dynamic',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={
        'img_backbone': dict(lr_mult=0.1),
    }),
    clip_grad=dict(max_norm=35, norm_type=2))

num_epochs = 100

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
load_from='work_dirs/bevfusion_lidar-cam_lane_nusc_fullatten_voxel0075_base_nohead/epoch_16.pth'
