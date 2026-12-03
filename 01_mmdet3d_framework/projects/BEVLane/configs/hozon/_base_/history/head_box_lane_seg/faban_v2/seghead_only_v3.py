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
# line
map_classes_line = ['normal', 'fishbone', 'stop_line',  'cross_guide_line']
shape_type = ['single_solid', 'single_dashed', 'double_solid', 'double_dashed', 'double_left_solid', 'double_right_solid', 'colored_three_line','thick_dashed','point_line','reversible_line', 'other']
color_type = ['white', 'yellow', 'blue', 'orange', 'red','other']
split_type = ['normal','merge_diversion', 'split_diversion']
line_attrs_dict={
    'shape_type': shape_type,
    'color_type': color_type,
    'split_type': split_type
}
# polygon
# map_classes_polygon = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone']
map_classes_polygon = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'no_parking_zone', 'slow_down']
arrow_type = ['zhixingjiantou', 'zhixinghuozuozhuan', 'zhixinghuoyouzhuan', 'zhixinghuodiaotou', 'zuozhuan', 
                'zuozhuanhuodiaotou', 'zuowanhuoxiangzuoheliu', 'youzhuan', 'youwanhuoxiangyouheliu','zuoyouzhuanwan',
                'diaotou', 'jinzhibiaoji', 'jinzhizuowanbiaoji', 'jinzhiyouwanbiaoji', 'jinzhidiaotoubiaoji',
                'zhixinghuozuozhuanhuoyouzhuan', 'zhixinghuodiaotouhuozuozhuan', 'youzhuanhuodiaotou', 'renxinghengdaoyugaobiaoshi']
polygon_attrs_dict={
    'arrow_type': arrow_type
}
# point
map_classes_point = ['split_point', 'merge_point']
point_type = ['split_point', 'merge_point']
# point_attrs_dict=None
point_attrs_dict={
    'point_type': point_type
}
attrs_dict = {
    'line': line_attrs_dict,
    'polygon': polygon_attrs_dict,
    'point': point_attrs_dict
}

attr_classes_dict = {
    'line': [len(shape_type), len(color_type), len(split_type)],
    'polygon': [len(arrow_type)],
    'point': [len(point_type)]
}
# vec num and class num
num_vec=50
num_vec_polygon=20
num_vec_point=10

num_vec_dict ={
    'line': num_vec,
    'polygon': num_vec_polygon,
    'point': num_vec_point
}

num_map_classes_dict ={
    'line': len(map_classes_line),
    'polygon': len(map_classes_polygon),
    'point': len(map_classes_point)
}

fixed_ptsnum_per_gt_line1 = 20 # now only support fixed_pts > 0
fixed_ptsnum_per_pred_line1 = 20

num_pts_per_vec_dict = {
    'line': fixed_ptsnum_per_gt_line1,
    'polygon': 5,
    'point': 1
}
num_pts_per_gt_vec_dict = num_pts_per_vec_dict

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
        out_channels=len(map_classes_line),
        out_channels_shape=len(shape_type),
        out_channels_split=len(split_type),
        embedded_dim = 16,
        direction_dim = 36,
        in_channels=in_channels,
        in_index=3,
        channels=512,
        dropout_ratio=0.1,
        num_classes=len(map_classes_line),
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
            dict(type='SimpleLoss', loss_name='loss_semantic_split', pos_weight=1.0, loss_weight=0.0),
            dict(type='DiscriminativeLoss',loss_name='loss_embedded', embed_dim=16, delta_v=0.5, delta_d=3.0),
            dict(type='BCELoss', loss_name='loss_direction', reduction='none')
        ])
)
