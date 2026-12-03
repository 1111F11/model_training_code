_base_ = [
    '../_base_/head_box_lane/boxhead_lanehead_pertrmul_hozon_camera_voxel06_torch.py',
    '../_base_/dataset/dataset_loader_hozon_camera_box_lane.py',
    '../_base_/optimizer/optimizer.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVOcc.bevocc',
             'projects.BEVLane.lane'], allow_failed_imports=False)

bev_h_lane = 100
bev_w_lane = 50
# point_cloud_range_lane=[-20.0, -15.0, -3.0, 40.0, 15.0, 5.0]
point_cloud_range_lane=[0.0, -15.0, -3.0, 60.0, 15.0, 5.0]

bev_h_whole = 200
bev_w_whole = 100
point_cloud_range_whole = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        pc_range=point_cloud_range_lane,
        bev_size=(bev_h_lane, bev_w_lane)))

val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        pc_range=point_cloud_range_lane,
        bev_size=(bev_h_lane, bev_w_lane)))

# load_from='work_dirs/bevfusion_lane_2d/epoch_24.pth'
total_epochs = 400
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

train_cfg = dict(by_epoch=True, max_epochs=total_epochs, val_interval=total_epochs)
resume_from='work_dirs/bevfusion_box_lane_hozon_camera_petrmul_100x50_torch/epoch_80.pth'
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=20))