E2etlr_img_scale = (1440, 480)
E2etlr_crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
E2eTlr_data_root = './data/Hozon_Dataset/'
E2etlr_label_name = 'label_data_tlr_orin_night/0528_and_0530_night.json'
E2etlr_label_name_list = [
    'label_data_tlr_orin/combine_9.4_mdc&orin&case&special_5.23.json',
    'label_data_tlr_orin/orin_label_9.4_0320_0517_0522_0523_0520_0521_0524.json',
    'label_data_tlr_orin/orin_label_9.4_0507_0508_0509_0510_0511_0513_0514_0515_0516.json',
    'label_data_tlr_orin_night/0528_and_0530_night.json',
    'label_data_tlr_orin_night/0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json'
]
extract_frame_model = ['interval_continuous_frame_extraction', 12, True]
SeqNum = 12
LMultiView = 2
img_norm_cfg = dict(mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
E2etlr_train_pipeline = [
    dict(
        type='HozonE2eTlrLoadSequenceInfo',
        to_float32=True,
        color_type='color',
        Frame_View_nums=[12, 2],
        crop_size=[[0, 960, 480, 3360], [360, 1000, 960, 2880]],
        img_scale=(1440, 480),
        img_norm_cfg=dict(
            mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)),
    dict(type='HozonE2eTlrFormatBundle'),
    dict(
        type='Collect',
        keys=['img', 'gt_labels'],
        meta_keys=('filename', 'ori_shape', 'img_shape'))
]
E2etlr_test_pipeline = [
    dict(
        type='HozonE2eTlrLoadSequenceInfoTest',
        to_float32=True,
        color_type='color',
        Frame_View_nums=[12, 2],
        crop_size=[[0, 960, 480, 3360], [360, 1000, 960, 2880]],
        img_scale=(1440, 480),
        img_norm_cfg=dict(
            mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)),
    dict(type='HozonE2eTlrImageToTensor', keys=['img']),
    dict(type='Collect', keys=['img'], meta_keys=('filename', 'img_shape'))
]
Tlr2d_data_root = './data/Hozon_Dataset/tlr2d_data'
Tlr2d_train_data_name = 'val_tlr2d_balance_5.10_small.json'
Tlr2d_test_data_name = 'val_tlr2d_balance_5.10_small.json'
Tlr2d_train_data_name_list = [
    'train_tlr2d_0507_0429_add_0508_night.json',
    'train_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json'
]
Tlr2d_test_data_name_list = [
    'val_tlr2d_0507_0429_add_0508_night.json',
    'val_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json'
]
TlrSeqNum = 1
TlrLMultiView = 1
Tlr2d_train_sequence_num = 1
tlr2d_crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
tlr2d_img_scale_info = dict(
    tlr2d_img_scale_range=[(960, 320), (1440, 480)],
    tlr2d_img_scale_ratio=0.7,
    tlr2d_prefered_scale=(1440, 480))
tl2d_img_scale = (1440, 480)
tlr2d_train_pipeline = [
    dict(
        type='HozonTlr2dLoadSequenceInfo',
        to_float32=True,
        color_type='color',
        Frame_View_nums=[1, 1],
        crop_size=[[0, 960, 480, 3360], [360, 1000, 960, 2880]],
        img_scale_info=dict(
            tlr2d_img_scale_range=[(960, 320), (1440, 480)],
            tlr2d_img_scale_ratio=0.7,
            tlr2d_prefered_scale=(1440, 480)),
        img_norm_cfg=dict(
            mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False),
        pad_size=16),
    dict(type='HozonE2eTlr2dSequenceFormatBundle'),
    dict(
        type='Collect',
        keys=[
            'img', 'gt_bboxes', 'gt_labels', 'gt_colors', 'gt_shapes',
            'gt_sub_flags'
        ],
        meta_keys=('filename', 'ori_shape', 'scale_factor', 'pad_shape',
                   'img_shape'))
]
tlr2d_test_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1440, 480),
        flip=False,
        transforms=[
            dict(
                type='HozonCrop',
                crop_size=[[0, 960, 480, 3360], [360, 1000, 960, 2880]],
                crop_type='absolute',
                allow_negative_crop=True,
                bbox_clip_border=True,
                filter_infos=[
                    'gt_labels', 'gt_colors', 'gt_shapes', 'gt_sub_flags'
                ]),
            dict(type='Resize', keep_ratio=False),
            dict(
                type='Normalize',
                mean=[134, 135, 141],
                std=[51, 45, 52],
                to_rgb=False),
            dict(type='HozonE2eTlr2dImageToTensor', keys=['img']),
            dict(
                type='Collect',
                keys=['img'],
                meta_keys=('filename', 'ori_filename', 'scale_factor',
                           'pad_shape', 'bbox_offset', 'img_shape'))
        ])
]
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=20,
    train=dict(
        type='HozonE2eTlrDatasetMutilTaskMutilClassv1',
        tlr2d_info=dict(
            data_root='./data/Hozon_Dataset/tlr2d_data',
            Tlr2d_train_data_name='val_tlr2d_balance_5.10_small.json',
            Tlr2d_test_data_name='val_tlr2d_balance_5.10_small.json',
            Tlr2d_train_data_name_list=[
                'train_tlr2d_0507_0429_add_0508_night.json',
                'train_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json'
            ],
            Tlr2d_test_data_name_list=[
                'val_tlr2d_0507_0429_add_0508_night.json',
                'val_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json'
            ],
            pipeline=[
                dict(
                    type='HozonTlr2dLoadSequenceInfo',
                    to_float32=True,
                    color_type='color',
                    Frame_View_nums=[1, 1],
                    crop_size=[[0, 960, 480, 3360], [360, 1000, 960, 2880]],
                    img_scale_info=dict(
                        tlr2d_img_scale_range=[(960, 320), (1440, 480)],
                        tlr2d_img_scale_ratio=0.7,
                        tlr2d_prefered_scale=(1440, 480)),
                    img_norm_cfg=dict(
                        mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False),
                    pad_size=16),
                dict(type='HozonE2eTlr2dSequenceFormatBundle'),
                dict(
                    type='Collect',
                    keys=[
                        'img', 'gt_bboxes', 'gt_labels', 'gt_colors',
                        'gt_shapes', 'gt_sub_flags'
                    ],
                    meta_keys=('filename', 'ori_shape', 'scale_factor',
                               'pad_shape', 'img_shape'))
            ],
            Tlr2d_train_sequence_num=1,
            task_flag=0,
            img_prefix=None),
        e2etlr_info=dict(
            ann_file=
            './data/Hozon_Dataset/label_data_tlr_orin_night/0528_and_0530_night.json',
            data_root='./data/Hozon_Dataset/',
            mutil_ann_files=[
                'label_data_tlr_orin/combine_9.4_mdc&orin&case&special_5.23.json',
                'label_data_tlr_orin/orin_label_9.4_0320_0517_0522_0523_0520_0521_0524.json',
                'label_data_tlr_orin/orin_label_9.4_0507_0508_0509_0510_0511_0513_0514_0515_0516.json',
                'label_data_tlr_orin_night/0528_and_0530_night.json',
                'label_data_tlr_orin_night/0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json'
            ],
            pipeline=[
                dict(
                    type='HozonE2eTlrLoadSequenceInfo',
                    to_float32=True,
                    color_type='color',
                    Frame_View_nums=[12, 2],
                    crop_size=[[0, 960, 480, 3360], [360, 1000, 960, 2880]],
                    img_scale=(1440, 480),
                    img_norm_cfg=dict(
                        mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)),
                dict(type='HozonE2eTlrFormatBundle'),
                dict(
                    type='Collect',
                    keys=['img', 'gt_labels'],
                    meta_keys=('filename', 'ori_shape', 'img_shape'))
            ],
            extract_frame_model=[
                'interval_continuous_frame_extraction', 12, True
            ],
            task_flag=1,
            img_prefix=None),
        test_mode=False),
    val=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type='HozonE2eDataset2dMutilClass',
                data_root='./data/Hozon_Dataset/tlr2d_data',
                Tlr2d_train_data_name='val_tlr2d_balance_5.10_small.json',
                Tlr2d_test_data_name='val_tlr2d_balance_5.10_small.json',
                Tlr2d_train_data_name_list=[
                    'train_tlr2d_0507_0429_add_0508_night.json',
                    'train_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json'
                ],
                Tlr2d_test_data_name_list=[
                    'val_tlr2d_0507_0429_add_0508_night.json',
                    'val_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json'
                ],
                pipeline=[
                    dict(
                        type='LoadImageFromFile',
                        to_float32=True,
                        color_type='color'),
                    dict(
                        type='MultiScaleFlipAug',
                        img_scale=(1440, 480),
                        flip=False,
                        transforms=[
                            dict(
                                type='HozonCrop',
                                crop_size=[[0, 960, 480, 3360],
                                           [360, 1000, 960, 2880]],
                                crop_type='absolute',
                                allow_negative_crop=True,
                                bbox_clip_border=True,
                                filter_infos=[
                                    'gt_labels', 'gt_colors', 'gt_shapes',
                                    'gt_sub_flags'
                                ]),
                            dict(type='Resize', keep_ratio=False),
                            dict(
                                type='Normalize',
                                mean=[134, 135, 141],
                                std=[51, 45, 52],
                                to_rgb=False),
                            dict(
                                type='HozonE2eTlr2dImageToTensor',
                                keys=['img']),
                            dict(
                                type='Collect',
                                keys=['img'],
                                meta_keys=('filename', 'ori_filename',
                                           'scale_factor', 'pad_shape',
                                           'bbox_offset', 'img_shape'))
                        ])
                ],
                test_mode=True,
                task_flag=0,
                img_prefix=None),
            dict(
                type='HozonE2eTlrDatasetE2ev1',
                ann_file=
                './data/Hozon_Dataset/label_data_tlr_orin_night/0528_and_0530_night.json',
                data_root='./data/Hozon_Dataset/',
                extract_frame_model=[
                    'interval_continuous_frame_extraction', 12, True
                ],
                test_mode=True,
                img_prefix=None,
                pipeline=[
                    dict(
                        type='HozonE2eTlrLoadSequenceInfoTest',
                        to_float32=True,
                        color_type='color',
                        Frame_View_nums=[12, 2],
                        crop_size=[[0, 960, 480, 3360], [360, 1000, 960,
                                                         2880]],
                        img_scale=(1440, 480),
                        img_norm_cfg=dict(
                            mean=[134, 135, 141],
                            std=[51, 45, 52],
                            to_rgb=False)),
                    dict(type='HozonE2eTlrImageToTensor', keys=['img']),
                    dict(
                        type='Collect',
                        keys=['img'],
                        meta_keys=('filename', 'img_shape'))
                ],
                task_flag=1)
        ]),
    test=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type='HozonE2eDataset2dMutilClass',
                data_root='./data/Hozon_Dataset/tlr2d_data',
                Tlr2d_train_data_name='val_tlr2d_balance_5.10_small.json',
                Tlr2d_test_data_name='val_tlr2d_balance_5.10_small.json',
                Tlr2d_train_data_name_list=[
                    'train_tlr2d_0507_0429_add_0508_night.json',
                    'train_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json'
                ],
                Tlr2d_test_data_name_list=[
                    'val_tlr2d_0507_0429_add_0508_night.json',
                    'val_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json'
                ],
                pipeline=[
                    dict(
                        type='LoadImageFromFile',
                        to_float32=True,
                        color_type='color'),
                    dict(
                        type='MultiScaleFlipAug',
                        img_scale=(1440, 480),
                        flip=False,
                        transforms=[
                            dict(
                                type='HozonCrop',
                                crop_size=[[0, 960, 480, 3360],
                                           [360, 1000, 960, 2880]],
                                crop_type='absolute',
                                allow_negative_crop=True,
                                bbox_clip_border=True,
                                filter_infos=[
                                    'gt_labels', 'gt_colors', 'gt_shapes',
                                    'gt_sub_flags'
                                ]),
                            dict(type='Resize', keep_ratio=False),
                            dict(
                                type='Normalize',
                                mean=[134, 135, 141],
                                std=[51, 45, 52],
                                to_rgb=False),
                            dict(
                                type='HozonE2eTlr2dImageToTensor',
                                keys=['img']),
                            dict(
                                type='Collect',
                                keys=['img'],
                                meta_keys=('filename', 'ori_filename',
                                           'scale_factor', 'pad_shape',
                                           'bbox_offset', 'img_shape'))
                        ])
                ],
                test_mode=True,
                task_flag=0,
                img_prefix=None),
            dict(
                type='HozonE2eTlrDatasetE2ev1',
                ann_file=
                './data/Hozon_Dataset/label_data_tlr_orin_night/0528_and_0530_night.json',
                data_root='./data/Hozon_Dataset/',
                extract_frame_model=[
                    'interval_continuous_frame_extraction', 12, True
                ],
                test_mode=True,
                img_prefix=None,
                pipeline=[
                    dict(
                        type='HozonE2eTlrLoadSequenceInfoTest',
                        to_float32=True,
                        color_type='color',
                        Frame_View_nums=[12, 2],
                        crop_size=[[0, 960, 480, 3360], [360, 1000, 960,
                                                         2880]],
                        img_scale=(1440, 480),
                        img_norm_cfg=dict(
                            mean=[134, 135, 141],
                            std=[51, 45, 52],
                            to_rgb=False)),
                    dict(type='HozonE2eTlrImageToTensor', keys=['img']),
                    dict(
                        type='Collect',
                        keys=['img'],
                        meta_keys=('filename', 'img_shape'))
                ],
                task_flag=1)
        ]))
find_unused_parameters = True
plugin = True
plugin_dir = 'projects_2d/mmdet2d_plugin/'
checkpoint_config = dict(interval=5)
log_config = dict(
    interval=10,
    hooks=[dict(type='TextLoggerHook'),
           dict(type='TensorboardLoggerHook')])
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './train_model/tlr_sequence_e2emutilclass_7.12'
load_from = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/Tlr_Sequence/train_model/tlr_sequence_e2emutilclass_6.28/latest.pth'
resume_from = None
workflow = [('train', 1)]
custom_hooks = [dict(type='NumClassCheckHook')]
opencv_num_threads = 0
mp_start_method = 'fork'
auto_scale_lr = dict(enable=False, base_batch_size=20)
norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='TlrMutilHeadSequenceRandomMutilClass',
    backbone=dict(
        type='HonZonVisionResNet',
        depth=14,
        num_stages=3,
        out_indices=(1, 2),
        dilations=(1, 1, 1),
        strides=(1, 2, 2),
        drop_ratios=None,
        drop_blocksize=3,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    neck=dict(
        type='ElementBasePAFPN',
        in_channels=[128, 256],
        out_channels=256,
        num_csp_blocks=1),
    task_heads=[
        dict(
            type='Hozontlrhead2dmutilclassv1',
            num_classes=4,
            in_channels=256,
            feat_channels=256,
            strides=[8, 16],
            stacked_convs=1,
            loss_cls=dict(
                type='CrossEntropyLoss',
                use_sigmoid=True,
                reduction='sum',
                loss_weight=1.0),
            loss_bbox=dict(
                type='IoULoss',
                mode='square',
                eps=1e-16,
                reduction='sum',
                loss_weight=5.0),
            loss_obj=dict(
                type='CrossEntropyLoss',
                use_sigmoid=True,
                reduction='sum',
                loss_weight=2.0),
            loss_shape=dict(
                type='CrossEntropyLoss',
                use_sigmoid=True,
                reduction='sum',
                loss_weight=2.0),
            loss_color=dict(
                type='CrossEntropyLoss',
                use_sigmoid=True,
                reduction='sum',
                loss_weight=2.0),
            task_name='tlr2d',
            task_flag=0),
        dict(
            type='Hozontlrheade2erandomv1',
            down_conv_channles=[256, 512, 256],
            decoder_mlp_channles=[256, 1024],
            remove_mutl_face=True,
            num_classes=[2, 4, 4, 4, 5],
            E2eEncoder=dict(
                type='E2eTlrEncoderRestraint',
                num_query=2,
                embed_dim=256,
                num_heads=8,
                temporal_atten_config=dict(type='TemporalAttention'),
                spatial_atten_config=dict(
                    type='tcav1', win_h_num=5, win_w_num=15, topk=15)),
            loss_cls_bc=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                reduction='sum',
                loss_weight=10.0),
            loss_cls_ta=dict(
                type='FocalLoss',
                use_sigmoid=True,
                reduction='sum',
                gamma=2.0,
                alpha=0.25,
                loss_weight=10.0),
            loss_cls_lf=dict(
                type='FocalLoss',
                use_sigmoid=True,
                reduction='sum',
                gamma=2.0,
                alpha=0.25,
                loss_weight=10.0),
            loss_cls_st=dict(
                type='FocalLoss',
                use_sigmoid=True,
                reduction='sum',
                gamma=2.0,
                alpha=0.25,
                loss_weight=10.0),
            loss_cls_ri=dict(
                type='FocalLoss',
                use_sigmoid=True,
                reduction='sum',
                gamma=2.0,
                alpha=0.25,
                loss_weight=10.0),
            use_focal_loss=True,
            label_smoothing_value=False,
            task_name='e2etlr',
            task_flag=1,
            loss_compute_index=[3, 1, 0.95])
    ],
    train_cfg=dict(assigner=dict(type='SimOTAAssigner', center_radius=2.5)),
    test_cfg=dict(
        score_tlr_thr=0.45, nms=dict(type='nms', iou_threshold=0.65)),
    pretrained_model_path=
    './train_model/tlr_sequence_e2emutilclass_6.28/latest.pth',
    pretrained_model_type=['backbone', 'neck', 'task_heads.0', 'task_heads.1'],
    share_weight_flag=False,
    utils_checkpoint=False,
    eval_index=[3, 1, 1])
max_epochs = 50
runner = dict(type='Vison2dEpochBasedRunner', max_epochs=50)
optimizer = dict(type='AdamW', lr=0.0001, weight_decay=0.05)
optimizer_config = dict(grad_clip=None)
lr_decay_step = 5
step_value = [5, 10, 15, 20, 25, 30, 35, 40, 45]
lr_config = dict(
    policy='step',
    gamma=0.5,
    by_epoch=True,
    step=[5, 10, 15, 20, 25, 30, 35, 40, 45],
    warmup='linear',
    warmup_by_epoch=True,
    warmup_ratio=1e-06,
    warmup_iters=2)
interval = 50
evaluation = dict(
    interval=50,
    metrice2etlr=dict(
        save_test_path=None, save_test_name=None, threshold=0.85),
    metrictlr2d=dict(
        scale_ranges=[(0, 32), (32, 64), (64, 128), (128, 256), (256, 512),
                      (512, 1240), (0, 1240)],
        iou_thr=0.7,
        save_test_path=None,
        save_test_name=None,
        save_model_pred_result=None,
        crop_sizes=[[0, 960, 480, 3360], [360, 1000, 960, 2880]]),
    train_records=[
        './train_model/tlr_sequence_e2emutilclass_7.12/train_record_tlr.json',
        50
    ])
auto_resume = False
gpu_ids = range(0, 48)
