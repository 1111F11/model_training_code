##################################data ####################################

####  tlr2d parameter ####
img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
Tlr2d_data_root = './data/Hozon_Dataset/tlr2d_data'
# Tlr2d_train_data_name = 'train_tlr2d_balance_base_data_samll.json'
# Tlr2d_test_data_name = 'train_tlr2d_balance_base_data_samll.json'
# Tlr2d_train_data_name = 'train_tlr2d_balance_4.11_add_special_parking_highway_4.2.json'
Tlr2d_train_data_name = 'train_tlr2d_4.11_add_special_parking_highway_4.2_add_4.17.json'
Tlr2d_test_data_name = 'val_tlr2d_balance_base_data_add_4.11.json'
tlr2d_crop_size = [[0, 1280, 0, 3840], [0, 1280, 0, 3840]]
tlr2d_img_scale = [(1920,640),(2880, 960)]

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
        prefered_scale=(2880, 960),
        keep_ratio = False,
        ),
    dict(type='Pad', size_divisor=32),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='HozonE2eTlr2dFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_colors', 'gt_shapes'],
         meta_keys=('filename',  'ori_shape', 'crop_size', 'scale_factor', 'pad_shape', 'img_shape', 'img_shape'))
]

tlr2d_test_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(
     type='MultiScaleFlipAug',
        img_scale=(2880, 960),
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
            dict(type='HozonE2eTlr2dImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'], meta_keys=('filename', 'ori_filename', 'scale_factor', 'pad_shape', 'bbox_offset', 'img_shape'))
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
                pipeline=tlr2d_test_pipeline,
                test_mode=True,
                task_flag=0,
                img_prefix=None
            )
        ]
    )
)

