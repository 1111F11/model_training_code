_base_ = [
    '../bevfusion_lidar-cam_lane/bevfusion_lidar-cam_lane_nusc_fullatten_voxel004_y16_resize08_identy_objloss0.py',
]
custom_imports = dict(imports=['projects.BEVLane.lane'])

# For nuScenes we usually do 10-class detection
dataset_type = 'NuScenesSemanticDataset'
map_lane_type_classes = ['divider', 'ped_crossing','boundary']
num_map_lane_type_classes = len(map_lane_type_classes)
num_map_classes = len(map_lane_type_classes)

segmap_h_ = 400
segmap_w_ = 200
bev_h_ = 360 #300
bev_w_ = 200 #360
in_channels=512
hidden_channel=256
norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    seg_head=dict(
        type='HDMapNetHead',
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
            thickness=1))
)

val_dataloader = dict(
    dataset=dict(
        type=dataset_type))

# load_from='work_dirs/bevfusion_lidar-cam_lane_nusc_fullatten_voxel004_y16_resize08_identy_objloss0/epoch_8.pth'
# resume='work_dirs/bevfusion_lidar-cam_lane_seg_nusc_fullatten_voxel0075/epoch_8.pth'