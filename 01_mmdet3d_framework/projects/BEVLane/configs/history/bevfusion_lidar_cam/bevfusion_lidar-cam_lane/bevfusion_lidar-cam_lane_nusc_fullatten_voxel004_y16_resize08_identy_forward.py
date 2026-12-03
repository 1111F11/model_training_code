_base_ = [
    './bevfusion_lidar-cam_lane_nusc_fullatten_voxel004_y16_resize08_identy.py',
]
point_cloud_range = [-16.0, -54.0, -5.0, 16.0, 54.0, 3.0] #(x,y,z)
bev_h_ = 360 #300
bev_w_ = 200 #360
model = dict(
    bbox_head=dict(
        train_cfg=dict(
            assigner=dict(
                cls_cost=dict(weight=0),
                reg_cost=dict(weight=0),
                iou_cost=dict(weight=0))),
        loss_cls=dict(loss_weight=0),
        loss_heatmap=dict(loss_weight=0),
        loss_bbox=dict(loss_weight=0.0)
    ))