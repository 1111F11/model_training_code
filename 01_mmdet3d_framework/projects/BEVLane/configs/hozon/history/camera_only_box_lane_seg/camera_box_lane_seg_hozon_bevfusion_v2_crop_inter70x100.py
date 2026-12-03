_base_ = [
    '../_base_/head_box_lane_seg/centerhead_lanehead_hdmaphead_hozon_bevfusion_v2_crop_inter70x100.py',
    '../_base_/dataset/dataset_loader_hozon_camera_box_lane_seg.py',
    '../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane'], allow_failed_imports=False)
bev_h_map=70
bev_w_map=100
train_dataloader = dict(
    batch_size=16,
    dataset=dict(bev_size=(bev_h_map,bev_w_map))
)

val_dataloader = dict(
    batch_size=1,
    dataset=dict(bev_size=(bev_h_map,bev_w_map))
)
# load_from='work_dirs/bevfusion_lane_2d/epoch_24.pth'
total_epochs = 50
# learning policy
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
        T_max=total_epochs,
        by_epoch=True,
    )
]
find_unused_parameters = True
train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))
load_from='work_dirs/camera_box_lane_seg_hozon_bevfusion_v2_crop_inter70x100/epoch_30.pth'