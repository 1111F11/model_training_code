'''
Description: Change voxel size to 0.8
version: V6 exp 
Author: lengjing
Date: 2023-12-11 11:13:20
LastEditors: lengjing
LastEditTime: 2023-12-29 09:27:42
FilePath: /dl_framework_bevfusion/projects/BEVLane/configs/hozon/_base_/head_box_lane/exp/exp_voxel_1227/centerhead_release_v6_exp_vox01_1227_nms_circle.py
'''
_base_ = [
    '../../../frontend_lidar_camera/exp/exp_voxel_1227/frontend_lidar_cam_base_bevfusion_v5_vox01_1227.py']
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVLane.lane',
             'projects.BEVObj.bevobj',
             'projects.BEVSeg.bevseg'], allow_failed_imports=False)
# post_center_range = [-10.0, -45.0, -10.0, 164.0, 45., 10.0]#[-64, -64, -10.0, 64, 64, 10.0]

# point_cloud_range_whole = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0] # org
point_cloud_range_whole =[-50.0,-38.4, -3.0, 142.0, 38.4, 5.0] # change1
post_center_range_whole = [-74.0, -48.4, -13.0, 162.0, 48.4, 15.0]
dbound=[1.0, 142.0, 2.0]
# voxel_size1 = [0.15, 0.15, 8] # org
voxel_size1 = [0.1, 0.1, 8.0] # change1: voxel_size : 0.15 -> 0.1
scale_factor = 8
# grid_size=[1440,512,1]  # org
grid_size=[1920, 768,1] # change2:[1440,512,1] -> [240x8,96x8,1]
dbound=[1.0, 142.0, 2.0]
# --------------------------- line -----------------------------------
map_classes_line = ['normal', 'fishbone', 'stop_line',  'cross_guide_line']
shape_type = ['single_solid', 'single_dashed', 'double_solid', 'double_dashed', 'double_left_solid', 'double_right_solid', 'colored_three_line','thick_dashed','point_line','reversible_line', 'other']
color_type = ['white', 'yellow', 'blue', 'orange', 'red','other']
split_type = ['normal','merge_diversion', 'split_diversion']
line_attrs_dict={
    'shape_type': shape_type,
    'color_type': color_type,
    'split_type': split_type
}
# --------------------------- polygon ---------------------------------------------------------
# map_classes_polygon = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone']
map_classes_polygon = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'no_parking_zone', 'slow_down']
arrow_type = ['zhixingjiantou', 'zhixinghuozuozhuan', 'zhixinghuoyouzhuan', 'zhixinghuodiaotou', 'zuozhuan', 
                'zuozhuanhuodiaotou', 'zuowanhuoxiangzuoheliu', 'youzhuan', 'youwanhuoxiangyouheliu','zuoyouzhuanwan',
                'diaotou', 'jinzhibiaoji', 'jinzhizuowanbiaoji', 'jinzhiyouwanbiaoji', 'jinzhidiaotoubiaoji',
                'zhixinghuozuozhuanhuoyouzhuan', 'zhixinghuodiaotouhuozuozhuan', 'youzhuanhuodiaotou', 'renxinghengdaoyugaobiaoshi']
polygon_attrs_dict={
    'arrow_type': arrow_type
}
#--------------------------- point -------------------------------------------------------------
map_classes_point = ['split_point', 'merge_point']
point_type = ['split_point', 'merge_point']
# point_attrs_dict=None
point_attrs_dict={
    'point_type': point_type
}

#--------------------------- edge --------------------------------------------------------------
map_classes_edge = ['road_edge']
edge_type=['maluyan', 'pingdiluyan', 'zhuitong', 'shuima', 'weilan']
edge_attrs_dict={
    'edge_type': edge_type
}
#--------------------------------------------------------------------------------------------------
attrs_dict = {
    'line': line_attrs_dict,
    'polygon': polygon_attrs_dict,
    'point': point_attrs_dict,
    'edge': edge_attrs_dict
}

attr_classes_dict = {
    'line': [len(shape_type), len(color_type), len(split_type)],
    'polygon': [len(arrow_type)],
    'point': [len(point_type)],
    'edge': [len(edge_type)]
}
#--------------------------------------------------------------------------------------------------
# vec num and class num
num_vec=50
num_vec_polygon=30
num_vec_point=10
num_vec_edge=10

num_vec_dict ={
    'line': num_vec,
    'polygon': num_vec_polygon,
    'point': num_vec_point,
    'edge': num_vec_edge
}

num_map_classes_dict ={
    'line': len(map_classes_line),
    'polygon': len(map_classes_polygon),
    'point': len(map_classes_point),
    'edge': len(map_classes_edge)
}

fixed_ptsnum_per_gt_line1 = 20 # now only support fixed_pts > 0
fixed_ptsnum_per_pred_line1 = 20

num_pts_per_vec_dict = {
    'line': fixed_ptsnum_per_gt_line1,
    'polygon': 5,
    'point': 1,
    'edge':fixed_ptsnum_per_gt_line1
}
num_pts_per_gt_vec_dict = num_pts_per_vec_dict
#--------------------------------------------------------------------------------------------------
in_channels=128
_dim_ = 256
_pos_dim_ = _dim_//2
_ffn_dim_ = _dim_*2
bev_h_lane = 66 # 79.2/(8*0.15)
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

# point_cloud_range_lane=[-20.0, -15.0, -3.0, 80.8, 15.0, 5.0] # V3
point_cloud_range_lane=[0.0, -15.0, -3.0, 79.2, 15.0, 5.0] # V4
dbound_lane = [1.0, 81.0, 0.5]
scale_factor_lane=8
lane_grid_conf = {
    'xbound': [point_cloud_range_lane[0], point_cloud_range_lane[3], voxel_size1[0]*scale_factor_lane],
    'ybound': [point_cloud_range_lane[1], point_cloud_range_lane[4], voxel_size1[1]*scale_factor_lane],
    'zbound': [point_cloud_range_lane[2], point_cloud_range_lane[5], voxel_size1[2]],
    'dbound': dbound_lane,
}


model = dict(
    type='BEVFusionLane2DConv',
    pts_bbox_head=dict(
        type='CenterHeadRes8',
        in_channels=128,#sum([128, 128, 128]),
        tasks=[
            dict(num_class=1, class_names=['smallvehicle']),
            dict(num_class=1, class_names=['bigvehicle']),
            dict(num_class=3, class_names=['bicyclist', 'tricyclist', 'bicycle']),
            dict(num_class=1, class_names=['pedestrian']),
            dict(num_class=1, class_names=['cone']),
            dict(num_class=1, class_names=['waterhorse']),
            dict(num_class=1, class_names=['crashbarrels']) # change1: split
        ],
        common_heads=dict(
            reg=(2, 4), height=(1, 2), dim=(3, 2), rot_lb=(8, 4), rot_off=(16, 4), vel=(2, 2)), # rot_lb=(8, 2) -> rot_lb=(8, 3)
        share_conv_channel=64,
        num_heatmap_convs=4, # 2->4
        bbox_coder=dict(
            type='CenterPointAlpha8BBoxCoder',
            pc_range=point_cloud_range_whole,
            post_center_range=post_center_range_whole,
            max_num=500,
            score_threshold=0.1,
            out_size_factor=8,
            voxel_size=voxel_size1[:2],
            code_size=9),
        separate_head=dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean', loss_weight=2.0),
        loss_bbox=dict(
            type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
        loss_rot_cls= dict(
            type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=500.0),
        loss_rot_offset= dict(
            type='mmdet.SmoothL1Loss', beta=1.0 / 9.0, loss_weight=10.0),
        norm_bbox=True),
    train_cfg=dict(pts=dict(
        grid_size=grid_size,
        point_cloud_range=point_cloud_range_whole,
        voxel_size=voxel_size1,
        out_size_factor=8,
        dense_reg=1,
        gaussian_overlap=0.1,
        max_objs=500,
        min_radius=1, # change2: min_radius 2->1
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])),
    test_cfg=dict(pts=dict(
        post_center_limit_range=post_center_range_whole,
        max_per_img=500,
        max_pool_nms=False,
        # min_radius=[4, 12, 10, 1, 0.85, 0.175],
        min_radius=[4, 12, 5, 0.2, 0.85, 2.0,2.0],#self.test_cfg['min_radius'][task_id]
        score_threshold=0.1,
        pc_range=point_cloud_range_whole[:2],
        out_size_factor=8,
        voxel_size=voxel_size1[:2],
        nms_type='circle',
        pre_max_size=1000,
        post_max_size=83,
        nms_thr=0.2)),
)
