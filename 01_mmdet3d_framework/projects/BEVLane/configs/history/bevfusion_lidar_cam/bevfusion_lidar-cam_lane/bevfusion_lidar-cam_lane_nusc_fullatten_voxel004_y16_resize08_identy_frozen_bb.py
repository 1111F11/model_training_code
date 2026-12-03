_base_ = [
    './bevfusion_lidar-cam_lane_nusc_fullatten_voxel004_y16_resize08_identy.py',
]

model = dict(
    img_backbone=dict(
        frozen_stages=3))
train_dataloader = dict(
    batch_size=2)
optim_wrapper = dict(
    # TODO Add Amp
    # type='AmpOptimWrapper',
    # loss_scale='dynamic',
    optimizer=dict(type='AdamW', lr=2e-5, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={
        'img_backbone': dict(lr_mult=0.01),
    }),
    clip_grad=dict(max_norm=35, norm_type=2))

find_unused_parameters = True
load_from='work_dirs/bevfusion_lidar-cam_lane_nusc_fullatten_voxel004_y16_resize08_identy/epoch_23.pth'