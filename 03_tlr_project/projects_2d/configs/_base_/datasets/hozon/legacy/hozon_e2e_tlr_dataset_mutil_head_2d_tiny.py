##################################data ####################################

####  tlr2d parameter ####
img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
Tlr2d_data_root = './data/Hozon_Dataset/VOCdevkit/VOC2004'
Tlr2d_train_data_name = 'trainval_e2e.txt'
Tlr2d_test_data_name = 'test_e2e.txt'
# Tlr2d_train_data_name = 'test_small.txt'
# Tlr2d_test_data_name = 'test_small.txt'
tlr2d_crop_size = [0, 640, 0, 1920]
tlr2d_img_scale = [(960,320),(1440, 480)]
tlr2d_input_size = (1920,640) # 提前crop了 因此需要变动
tlr2d_train_pipeline = [
    dict(type='HozonE2eTlr2dLoadInfo', to_float32=True, color_type='color'),
    dict(type='HozonCrop', 
        crop_size=tlr2d_crop_size,
        crop_type='absolute',
        allow_negative_crop=False,
        recompute_bbox=False,
        bbox_clip_border=True),
    dict(
        type='HozonTsrPoleResize',
        img_scale=tlr2d_img_scale,
        prefered_scale_ratio=0.7,
        prefered_scale=(1440, 480),
        keep_ratio = False,
        ),
    dict(type='Pad', size_divisor=16),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='HozonE2eTlr2dFormatBundle'),
    dict(type='Collect', keys=['imgs', 'gt_bboxes', 'gt_labels', 'gt_colors', 'gt_shapes'],
         meta_keys=('filename',  'ori_shape', 'crop_size', 'scale_factor', 'pad_shape', 'img_shape', 'img_shape', 'task_flag'))
]

tlr2d_test_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(
     type='MultiScaleFlipAug',
        img_scale=(1440, 480),
        flip=False,
        transforms=[
            dict(type='HozonCrop', 
                crop_size=tlr2d_crop_size,
                crop_type='absolute',
                allow_negative_crop=False,
                recompute_bbox=False,
                bbox_clip_border=True),
            dict(type='Resize', keep_ratio=False),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='HozonE2eTlr2dImageToTensor', keys=['imgs']),
            dict(type='Collect', keys=['imgs'], meta_keys=('filename', 'ori_filename', 'scale_factor', 'pad_shape', 'bbox_offset', 'img_shape'))
        ])
]

# Use RepeatDataset to speed up training
data = dict(
    samples_per_gpu=10,
    workers_per_gpu=20,
    train=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type="HozonE2eDataset2d",
                data_root=Tlr2d_data_root,
                Tlr2d_train_data_name=Tlr2d_train_data_name,
                Tlr2d_test_data_name=Tlr2d_test_data_name,
                input_size=tlr2d_input_size,
                pipeline=tlr2d_train_pipeline,
                task_flag=0,
                img_prefix=None
            )
        ]
    ),
    val=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type="HozonE2eDataset2d",
                data_root=Tlr2d_data_root,
                Tlr2d_train_data_name=Tlr2d_train_data_name,
                Tlr2d_test_data_name=Tlr2d_test_data_name,
                input_size=tlr2d_input_size,
                pipeline=tlr2d_test_pipeline,
                test_mode=True,
                task_flag=0,
                img_prefix=None
            )
        ]
    ),
    test=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type="HozonE2eDataset2d",
                data_root=Tlr2d_data_root,
                Tlr2d_train_data_name=Tlr2d_train_data_name,
                Tlr2d_test_data_name=Tlr2d_test_data_name,
                input_size=tlr2d_input_size,
                pipeline=tlr2d_test_pipeline,
                test_mode=True,
                task_flag=0,
                img_prefix=None
            )
        ]
    )
)

