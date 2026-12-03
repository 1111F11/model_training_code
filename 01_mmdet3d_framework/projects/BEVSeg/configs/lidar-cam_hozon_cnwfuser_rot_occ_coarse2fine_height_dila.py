custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'],
             allow_failed_imports=False)

_base_ = [
    '_base_/frontend_lidar_cam_base_bevfusion_v5.py',
    '_base_/hozon-3d.py',
    '../../../configs/_base_/default_runtime.py'
]

point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
lidar_point_cloud_range = [-1.6, -38.4, -3.0, 152.0, 38.4, 5.0] # 
point_cloud_range_map=[0.0, -15.0, -3.0, 79.2, 15.0, 5.0] # V4
point_cloud_range_whole = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
post_center_range_whole = [-74.0, -48.4, -13.0, 162.0, 48.4, 15.0]
voxel_size = [0.15, 0.15, 8.0]
voxel_size1 = [0.15, 0.15, 8]
grid_size = [1440, 512, 1]

model = dict(
    train_backbone=False,
    pts_bbox_head=None,  # no box loss
    seg_head=dict(
        type='BevSegHeadCTFHeight',
        in_channels=128,
        up_strides=[1, 8],
        nclasses=7,
        height_norm=[-3.0, 5.0],
        loss_height=dict(type='mmdet.L1Loss', reduction='none', loss_weight=2.0),
        # loss_height=dict(type='bceloss', loss_weight=2.0),
        loss_class=dict(type='CrossEntropyLoss',
                        ignore_index=-1,
                        loss_weight=1.0,
                        class_weight=[1.0, 3.0, 10.0, 0.0001, 5.0, 10.0, 10.0]),
                        # class_weight=[1.0, 3.0, 100.0, 0.0001, 8.0, 100.0, 60.0]),
        loss_weight=[0.5, 1, 10],
        save_img=False,
        use_dilation=True,
        output_path="output",
        pc_range=point_cloud_range_whole,
        voxel_size=voxel_size1),
    train_cfg=dict(pts=dict(
        grid_size=grid_size,
        point_cloud_range=point_cloud_range_whole,
        voxel_size=voxel_size1,
        out_size_factor=8,
        dense_reg=1,
        gaussian_overlap=0.1,
        max_objs=500,
        min_radius=1, 
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])),
    test_cfg=dict(pts=dict(
        post_center_limit_range=post_center_range_whole,
        max_per_img=500,
        max_pool_nms=False,
        # min_radius=[4, 12, 10, 1, 0.85, 0.175],
        min_radius=[4, 12, 5, 0.2, 0.2, 0.2,2.0,2.0],# change to 8 classes
        score_threshold=0.1,
        pc_range=point_cloud_range_whole[:2],
        out_size_factor=8,
        voxel_size=voxel_size1[:2],
        nms_type='circle',
        pre_max_size=1000,
        post_max_size=83,
        nms_thr=0.2)))


dataset_type = 'HozonDataset'
data_root = 'data/occ_data/'
train_pkl = 'trainval_pkl_occ/train_20240412/train_smallvehicle_491025_cone_143829_bigvehicle_129454_bicyclist_76561_bicycle_48265.pkl'
val_pkl = 'trainval_pkl_occ/train_20240412/val_smallvehicle_26853_cone_9015_bigvehicle_7587_bicyclist_4337_bicycle_2479.pkl'
backend_args = None
load_from="/vePFS_test/vepfs_fsd/songwenhui/backbone/lidar_centerhead_lanehead_occhead_lidar_camera_0119/fused_20240402_2305.pth"
work_dir = './work_dirs/lidar-cam_hozon_cnwfuser_rot_occ_coarse2fine_height_dila_new_e50'
max_epochs = 50

train_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        data_root=data_root,
        ann_file=train_pkl))

val_dataloader = dict(
    dataset=dict(
            data_root=data_root,
            ann_file=val_pkl
        )
    )
test_dataloader = val_dataloader

val_evaluator = dict(ann_file=data_root+val_pkl,
                     limit_range=point_cloud_range,
                     save_occ_img=True,
                     occ_eval_score=[0.2, 0.2, 0.2, 0.2, 0.2, 0.95, 0.2, 0.2, 0.2, 0.2, 0.2])
test_evaluator = val_evaluator

train_cfg = dict(by_epoch=True, max_epochs=max_epochs, val_interval=max_epochs+1)
val_cfg = dict()
test_cfg = dict()
find_unused_parameters=True

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=10),
    checkpoint=dict(type='CheckpointHook', interval=1))


optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.004, weight_decay=1e-08),
    clip_grad=None)

param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=max_epochs,
        eta_min=1e-06,
        by_epoch=True,
        begin=0,
        end=max_epochs),
]

resume=False