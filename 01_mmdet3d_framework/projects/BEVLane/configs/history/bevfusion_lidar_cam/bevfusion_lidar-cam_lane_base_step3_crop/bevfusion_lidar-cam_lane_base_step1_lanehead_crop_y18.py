_base_ = [
    '../bevfusion_lidar-cam_lane_base/bevfusion_lidar-cam_lane_nusc_fullatten_voxel0075_base_noboxhead.py'
]
# point_cloud_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
post_center_range=[-28.2, -61.2, -10.0, 28.2, 61.2, 10.0]
voxel_size = [0.075, 0.075, 0.2]
point_cloud_range = [-18, -54.0, -5.0, 18, 54, 3.0]
bev_h_ = 180
bev_w_ = 60
model = dict(
    type='BEVFusionLane',
    lane_head=dict(
        type='MapTRHead',
        use_lidar=True,
        bev_h=bev_h_,
        bev_w=bev_w_,
        bbox_coder=dict(
            post_center_range=post_center_range,
            pc_range=point_cloud_range)))

train_dataloader = dict(
    batch_size=6,
    num_workers=14,
    dataset=dict(
        dataset=dict(
            bev_size=(bev_h_, bev_w_),
            pc_range=point_cloud_range)))

val_dataloader = dict(
    dataset=dict(
        bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range))
find_unused_parameters = True
#load_from='work_dirs/bevfusion_lidar-cam_lane_base_step1_lanehead_crop/epoch_40.pth'
