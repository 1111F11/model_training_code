_base_ = [
    './bevfusion_lidar-cam_lane_nusc_fullatten_voxel0075_y16_r50.py',
]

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