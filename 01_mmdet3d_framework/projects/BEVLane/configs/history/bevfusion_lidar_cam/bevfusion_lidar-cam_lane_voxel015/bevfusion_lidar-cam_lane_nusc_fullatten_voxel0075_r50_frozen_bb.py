_base_ = [
    './bevfusion_lidar-cam_lane_nusc_fullatten_voxel015_r50.py',
]

model = dict(
    img_backbone=dict(
        frozen_stages=3)
    )
find_unused_parameters = True
# load_from='work_dirs/bevfusion_lidar-cam_lane_nusc_fullatten_voxel0075_y16_objloss0/epoch_8.pth'