_base_ = [
    '../../frontend_lidar_camera/frontend_lidar_cam_base_bevfusion_v2.py']
custom_imports = dict(
    imports=['projects.BEVLane.lane'])
# post_center_range = [-10.0, -45.0, -10.0, 164.0, 45., 10.0]#[-64, -64, -10.0, 64, 64, 10.0]

point_cloud_range_whole = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
post_center_range_whole = [-74.0, -48.4, -13.0, 162.0, 48.4, 15.0]
dbound=[1.0, 155.0, 2.0]
voxel_size1 = [0.15, 0.15, 8]
scale_factor = 8
grid_size=[1440,512,1]

dbound=[1.0, 155.0, 2.0]
map_classes = ['normal', 'fishbone', 'stop_line', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'cross_guide_line']
map_lane_shape_classes = ['single_solid', 'single_dashed', 'double_solid', 'double_dashed', 'double_left_solid', 'double_right_solid', 'colored_three_line','thick_dashed','point_line','reversible_line', 'other']
map_lane_color_classes = ['white', 'yellow', 'blue', 'orange', 'red','other']
map_lane_arrow_classes = ['zhixingjiantou', 'zhixinghuozuozhuan', 'zhixinghuoyouzhuan', 'zhixinghuodiaotou', 'zuozhuan', 
                            'zuozhuanhuodiaotou', 'zuowanhuoxiangzuoheliu', 'youzhuan', 'youwanhuoxiangyouheliu','zuoyouzhuanwan',
                            'diaotou', 'jinzhibiaoji', 'jinzhizuowanbiaoji', 'jinzhiyouwanbiaoji', 'jinzhidiaotoubiaoji',
                            'zhixinghuozuozhuanhuoyouzhuan', 'zhixinghuodiaotouhuozuozhuan', 'youzhuanhuodiaotou', 'renxinghengdaoyugaobiaoshi']
map_lane_split_classes = ['normal','merge_diversion', 'split_diversion']
map_lane_splitpoint_classes = ['split_point', 'merge_point']
# map_classes1 = ['normal', 'fishbone']
fixed_ptsnum_per_gt_line1 = 20 # now only support fixed_pts > 0
fixed_ptsnum_per_pred_line1 = 20
num_map_classes = len(map_classes)
num_classes_shape = len(map_lane_shape_classes)
num_classes_color = len(map_lane_color_classes)
num_classes_arrow = len(map_lane_arrow_classes)
num_classes_split = len(map_lane_split_classes)
num_classes_splitpoint = len(map_lane_splitpoint_classes)
in_channels=128
_dim_ = 256
_pos_dim_ = _dim_//2
_ffn_dim_ = _dim_*2
bev_h_lane = 84 # 70
bev_w_lane = 25
queue_length = 1 # each sequence contains `queue_length` frames.
num_heads=4
num_layers=3

grid_conf = {
    'xbound': [point_cloud_range_whole[0], point_cloud_range_whole[3], voxel_size1[0]*scale_factor],
    'ybound': [point_cloud_range_whole[1], point_cloud_range_whole[4], voxel_size1[1]*scale_factor],
    'zbound': [point_cloud_range_whole[2], point_cloud_range_whole[5], voxel_size1[2]],
    'dbound': dbound,
}

# point_cloud_range_lane=[-20.0, -15.0, -3.0, 64.0, 15.0, 5.0]
point_cloud_range_lane=[-20.0, -15.0, -3.0, 80.8, 15.0, 5.0]
dbound_lane = [1.0, 81.0, 0.5]
scale_factor_lane=8
lane_grid_conf = {
    'xbound': [point_cloud_range_lane[0], point_cloud_range_lane[3], voxel_size1[0]*scale_factor_lane],
    'ybound': [point_cloud_range_lane[1], point_cloud_range_lane[4], voxel_size1[1]*scale_factor_lane],
    'zbound': [point_cloud_range_lane[2], point_cloud_range_lane[5], voxel_size1[2]],
    'dbound': dbound_lane,
}
num_vec=50
num_vec_arrow=10
num_vec_splitpoint=20

mask_num_dict ={
    'lane': num_vec,
    'arrow': num_vec_arrow,
    'splitpoint': num_vec_splitpoint
}

num_map_classes_dict ={
    'lane': num_map_classes,
    'arrow': num_classes_arrow,
    'splitpoint': num_classes_splitpoint
}
norm_cfg = dict(type='SyncBN', requires_grad=True)
segmap_h_ = 80 # 
segmap_w_ = 24 # 
scale_factor_map_h=8
scale_factor_map_w=8
bev_h_map=segmap_h_*scale_factor_map_w #
bev_w_map=segmap_w_*scale_factor_map_w # 25x4->100
model = dict(
    type='BEVFusionLane2DConv',
    seg_head=dict(
        type='HDMapNetHeadV2',
        bev_h=bev_h_map,
        bev_w=bev_w_map,
        segmap_size=(segmap_h_, segmap_w_),
        use_lidar=False,
        hidden_channel=_dim_,
        bias=True,
        out_channels=num_map_classes,
        out_channels_shape=num_classes_shape,
        out_channels_split=num_classes_split,
        embedded_dim = 16,
        direction_dim = 36,
        in_channels=in_channels,
        in_index=3,
        channels=512,
        dropout_ratio=0.1,
        num_classes=num_map_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        grid_conf=grid_conf,
        senmantic_conf=lane_grid_conf,
        pc_use_2d=True,
        crop_feat=True,
        upsample_scale=scale_factor_map_w,
        loss_decode=[
            dict(type='SimpleLoss', loss_name='loss_semantic', pos_weight=1.0, loss_weight=100.0),
            dict(type='SimpleLoss', loss_name='loss_semantic_shape', pos_weight=1.0, loss_weight=0.0),
            dict(type='SimpleLoss', loss_name='loss_semantic_split', pos_weight=1.0, loss_weight=0.0)
        ])
)