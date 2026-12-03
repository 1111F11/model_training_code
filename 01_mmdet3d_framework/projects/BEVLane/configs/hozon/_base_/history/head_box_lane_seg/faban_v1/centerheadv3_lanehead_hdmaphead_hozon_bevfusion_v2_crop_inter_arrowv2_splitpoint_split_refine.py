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
    pts_bbox_head=dict(
        type='CenterHeadV3',
        in_channels=in_channels,#sum([128, 128, 128]),
        tasks=[
            dict(num_class=1, class_names=['smallvehicle']),
            dict(num_class=1, class_names=['bigvehicle']),
            dict(num_class=2, class_names=['bicyclist', 'tricyclist']),
            dict(num_class=2, class_names=['pedestrian', 'cone']),
            dict(num_class=1, class_names=['trafficbarrier'])
        ],
        common_heads=dict(
            reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
        share_conv_channel=64,
        bbox_coder=dict(
            type='CenterPointBBoxCoder',
            post_center_range=post_center_range_whole,
            pc_range=point_cloud_range_whole,
            max_num=500,
            score_threshold=0.1,
            out_size_factor=8,
            voxel_size=voxel_size1[:2],
            code_size=9),
        separate_head=dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean'),
        loss_bbox=dict(
            type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
        norm_bbox=True),
    train_cfg=dict(pts=dict(
        grid_size=grid_size,
        point_cloud_range=point_cloud_range_whole,
        voxel_size=voxel_size1,
        out_size_factor=8,
        dense_reg=1,
        gaussian_overlap=0.1,
        max_objs=500,
        min_radius=2,
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2])),
    test_cfg=dict(pts=dict(
        post_center_limit_range=post_center_range_whole,
        max_per_img=500,
        max_pool_nms=False,
        min_radius=[4, 12, 10, 1, 0.85, 0.175],
        # min_radius=[2.0, 4.0, 0.8, 0.5, 0.8, 0.2, 2.0],
        score_threshold=0.1,
        pc_range=point_cloud_range_whole[:2],
        out_size_factor=8,
        voxel_size=voxel_size1[:2],
        nms_type='rotate',
        pre_max_size=1000,
        post_max_size=83,
        nms_thr=0.2)),
     lane_head=dict(
        type='MapTRHeadBaseV2HozonArrowV2SplitV2',
        bev_h=bev_h_lane,
        bev_w=bev_w_lane,
        num_query=900,
        num_vec=num_vec,
        num_vec_arrow=num_vec_arrow,
        num_vec_splitpoint=num_vec_splitpoint,
        num_pts_per_vec=fixed_ptsnum_per_pred_line1, # one bbox
        num_pts_per_gt_vec=fixed_ptsnum_per_gt_line1,
        num_pts_per_vec_arrow=4,
        num_pts_per_vec_splitpoint=1,
        dir_interval=1,
        query_embed_type='instance_pts',
        transform_method='minmax',
        gt_shift_pts_pattern='v2',
        num_classes=num_map_classes,
        num_classes_shape=num_classes_shape,
        num_classes_color=num_classes_color,
        num_classes_arrow=num_classes_arrow,
        num_classes_split=num_classes_split,
        num_classes_splitpoint=num_classes_splitpoint,
        in_channels=in_channels,
        sync_cls_avg_factor=True,
        with_box_refine=True,
        as_two_stage=False,
        code_size=2,
        code_weights=[1.0, 1.0, 1.0, 1.0],
        grid_conf=grid_conf,
        lane_grid_conf=lane_grid_conf,
        pc_use_2d=True,
        inter_point=True,
        crop_feat=True,
        transformer=dict(
            type='MapTRPerceptionTransformerBaseV2',
            embed_dims=_dim_,
            decoder=dict(
                type='MapTRDecoder',
                num_layers=num_layers,
                return_intermediate=True,
                transformerlayers=dict(
                    type='DetrTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=_dim_,
                            num_heads=num_heads,
                            dropout=0.1),
                         dict(
                            type='PETRMultiheadAttention',
                            embed_dims=_dim_,
                            num_heads=num_heads,
                            attn_drop=0.1,
                            dropout_layer=dict(type='Dropout', drop_prob=0.1)),
                    ],

                    feedforward_channels=_ffn_dim_,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')))),
        bbox_coder=dict(
            type='MapTRNMSFreeCoderAttributeArrowSplit',
            post_center_range=post_center_range_whole,
            pc_range=point_cloud_range_whole,
            max_num=mask_num_dict,
            voxel_size=voxel_size1,
            num_classes=num_map_classes_dict),
        positional_encoding=dict(
            type='mmdet.LearnedPositionalEncoding',
            num_feats=_pos_dim_,
            row_num_embed=bev_h_lane,
            col_num_embed=bev_w_lane,
            ),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
         loss_cls_shape=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_cls_color=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_cls_split=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='mmdet.L1Loss', loss_weight=0.0),
        loss_iou=dict(type='mmdet.GIoULoss', loss_weight=0.0),
        loss_pts=dict(type='PtsL1Loss', loss_weight=5.0),
        loss_dir=dict(type='PtsDirCosLoss', loss_weight=0.005),
        train_cfg=dict(
                assigner=dict(
                    type='MapTRAssigner',
                    cls_cost=dict(type='mmdet.FocalLossCost', weight=2.0),
                    reg_cost=dict(type='BevLane_1_BBoxL1Cost', weight=0.0, box_format='xywh'),
                    # reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
                    # iou_cost=dict(type='IoUCost', weight=1.0), # Fake cost. This is just to make it compatible with DETR head.
                    iou_cost=dict(type='BevLane_1_IoUCost', iou_mode='giou', weight=0.0),
                    pts_cost=dict(type='OrderedPtsL1Cost', 
                            weight=5),
                    pc_range=point_cloud_range_whole))),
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
            dict(type='SimpleLoss', loss_name='loss_semantic', pos_weight=1.0),
            dict(type='SimpleLoss', loss_name='loss_semantic_shape', pos_weight=1.0),
            dict(type='SimpleLoss', loss_name='loss_semantic_split', pos_weight=1.0),
            dict(type='DiscriminativeLoss',loss_name='loss_embedded', embed_dim=16, delta_v=0.5, delta_d=3.0),
            dict(type='BCELoss', loss_name='loss_direction', reduction='none')
        ])
)