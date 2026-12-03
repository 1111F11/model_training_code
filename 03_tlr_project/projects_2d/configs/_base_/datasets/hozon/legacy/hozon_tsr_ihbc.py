##################################data ####################################
img_scale = [(672,224),(1248,416)]
crop_size = [0,1280,0,3840] # 71crop 73crop h0,h1,w1,w2

# dataset settings
Tsr_data_root = 'data/TSR_1~11_13_remove_10/'
Tsr_speed_5_data_root = 'data/virtual_data/Tsr_speed_5/'
Tsr_speed_15_data_root = 'data/virtual_data/Tsr_speed_15/'
Tsr_speed_20_data_root = 'data/virtual_data/Tsr_speed_20/'
Tsr_speed_90_data_root = 'data/virtual_data/Tsr_speed_90/'
Tsr_speed_120_data_root = 'data/virtual_data/Tsr_speed_120/'
Ihbc_data_root = '/nas_fsd/wsy_data/code/TSR/dl-framework-2d/data/IHBC_002346/'
Tsr_train_txt_file = 'train.txt'
Ihbc_camera71_train_txt_file = '71_camera_train.txt'
Ihbc_camera73_train_txt_file = '73_camera_train.txt'
val_txt_file = 'val.txt'

img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)

Tsr_train_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(type='HozonTsrPoleLoadAnnotations', proh_directions = True, proh_objects =True, limit_speeds = True, attr_flags = True),
    dict(type='HozonCrop', 
        crop_size=crop_size,
        crop_type='absolute',
        allow_negative_crop=False,
        recompute_bbox=False,
        bbox_clip_border=True),
    dict(
        type='HozonTsrPoleResize',
        img_scale=img_scale,
        prefered_scale_ratio=0.7,
        prefered_scale=(960, 320),
        keep_ratio = False,
        ),
    dict(type='Pad', size_divisor=32),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='HozonTsrPoleFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_proh_directions',
         'gt_proh_objects', 'gt_limit_speeds', 'gt_attr_flags'],
         meta_keys=('filename', 'ori_filename','crop_size','scale_factor', 'pad_shape', 'img_shape', 'task_flag'))
]

Ihbc_train_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(type='HozonIhbcLoadAnnotations', sences = True),
    dict(type='HozonCrop', 
        crop_size=crop_size,
        crop_type='absolute',
        allow_negative_crop=False,
        recompute_bbox=False,
        bbox_clip_border=True),
    dict(
        type='HozonIhbcResize',
        img_scale=img_scale,
        prefered_scale_ratio=0.7,
        prefered_scale=(960, 320),
        keep_ratio = False,
        ),
    dict(type='Pad', size_divisor=32),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='HozonTsrPoleFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_sences'],
         meta_keys=('filename', 'ori_filename','crop_size','scale_factor', 'pad_shape', 'img_shape', 'task_flag'))
]

test_pipeline = [
    dict(type='LoadImageFromFile',to_float32=True, color_type='color'),
    dict(
     type='MultiScaleFlipAug',
        img_scale=(960,320),
        flip=False,
        transforms=[
            dict(type='HozonCrop', 
                crop_size=crop_size,
                crop_type='absolute',
                allow_negative_crop=False,
                recompute_bbox=False,
                bbox_clip_border=True),
            dict(type='Resize', keep_ratio=False),
            dict(type='Normalize', **img_norm_cfg),
            # dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'], meta_keys=('filename', 'ori_filename', 'scale_factor', 'pad_shape', 'bbox_offset', 'img_shape'))
        ])
]

# Use RepeatDataset to speed up training
data = dict(
    samples_per_gpu=28,
    workers_per_gpu=30,
    train=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type="HozonTsrDataset",
                ann_file=Tsr_data_root + Tsr_train_txt_file,
                data_root=Tsr_data_root,
                pipeline=Tsr_train_pipeline,
                task_flag=0,
                img_prefix=None,
                ),
            dict(
                type="HozonTsrDataset",
                ann_file=Tsr_speed_5_data_root + Tsr_train_txt_file,
                data_root=Tsr_speed_5_data_root,
                pipeline=Tsr_train_pipeline,
                task_flag=0,
                img_prefix=None,
                ),
             dict(
                type="HozonTsrDataset",
                ann_file=Tsr_speed_15_data_root + Tsr_train_txt_file,
                data_root=Tsr_speed_15_data_root,
                pipeline=Tsr_train_pipeline,
                task_flag=0,
                img_prefix=None,
                ),
                 dict(
                type="HozonTsrDataset",
                ann_file=Tsr_speed_20_data_root + Tsr_train_txt_file,
                data_root=Tsr_speed_20_data_root,
                pipeline=Tsr_train_pipeline,
                task_flag=0,
                img_prefix=None,
                ),
             dict(
                type="HozonTsrDataset",
                ann_file=Tsr_speed_90_data_root + Tsr_train_txt_file,
                data_root=Tsr_speed_90_data_root,
                pipeline=Tsr_train_pipeline,
                task_flag=0,
                img_prefix=None,
                ),
             dict(
                type="HozonTsrDataset",
                ann_file=Tsr_speed_120_data_root + Tsr_train_txt_file,
                data_root=Tsr_speed_120_data_root,
                pipeline=Tsr_train_pipeline,
                task_flag=0,
                img_prefix=None,
                ),
            # dict(
            #     type="HozonIhbcDataset",
            #     ann_file=Ihbc_data_root + Ihbc_camera71_train_txt_file,
            #     data_root=Ihbc_data_root,
            #     pipeline=Ihbc_train_pipeline,
            #     task_flag=1,
            #     img_prefix=None,
            #     ),
            # dict(
            #     type="HozonIhbcDataset",
            #     ann_file=Ihbc_data_root + Ihbc_camera73_train_txt_file,
            #     data_root=Ihbc_data_root,
            #     pipeline=Ihbc_train_pipeline,
            #     task_flag=2,
            #     img_prefix=None,
            #     ),
        ]     
    ),
    val=dict(
        type='ConcatDataset',
        pipeline=test_pipeline,
        datasets=[  
            dict(
                type="HozonTsrDataset",
                ann_file=Tsr_data_root + val_txt_file,
                data_root=Tsr_data_root,
                img_prefix=None,
                task_flag=0,
                pipeline=test_pipeline
            )
        ] 
    ),
    test=dict(
        type='ConcatDataset',
        pipeline=test_pipeline,
        datasets=[
            dict(
                type="HozonTsrDataset",
                ann_file=Tsr_data_root + val_txt_file,
                data_root=Tsr_data_root,
                test_mode=True,
                img_prefix=None,
                pipeline=test_pipeline,
                task_flag=0),
        ]
    )
)
