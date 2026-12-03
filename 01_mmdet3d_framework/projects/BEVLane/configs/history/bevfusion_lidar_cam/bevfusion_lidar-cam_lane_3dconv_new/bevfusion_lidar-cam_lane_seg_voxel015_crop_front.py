_base_ = [
    './bevfusion_lidar-cam_lane_voxel015.py',
]
# post_center_range = [-40.0, -72.0, -10.0, 40.0, 164.0, 10.0] #[-80, -70, -10.0, 180, 70, 10.0]
# point_cloud_range = [-30.0, -62.0, -3.0, 30.0, 154.0, 5.0]#[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

post_center_range = [-40.0, -72.0, -10.0, 40.0, 164.0, 10.0] #[-80, -70, -10.0, 180, 70, 10.0]
point_cloud_range = [-15.0, 0.0, -3.0, 15.0, 72.0, 5.0]#[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

voxel_size = [0.0375, 0.15, 8.0]#[0.2, 0.2, 8]
# For nuScenes we usually do 10-class detection
dataset_type = 'NuScenesSemanticDataset'
map_lane_type_classes = ['divider', 'ped_crossing','boundary']
num_map_lane_type_classes = len(map_lane_type_classes)
num_map_classes = len(map_lane_type_classes)

bev_h_ = 60
bev_w_ = 100
segmap_h_ = 80
segmap_w_ = 96
in_channels=512
hidden_channel=256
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
    batch_size=2,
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

# load_from='work_dirs/bevfusion_lidar-cam_lane_nusc_fullatten/epoch_15.pth'
