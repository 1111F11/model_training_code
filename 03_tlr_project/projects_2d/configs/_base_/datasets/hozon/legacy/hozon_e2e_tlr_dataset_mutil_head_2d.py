##################################data ####################################

####  e2etlr parameter ####
img_scale = (1920,640)
crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]],
E2eTlr_data_root = './data/Hozon_Dataset/labeled_data_tlr/'
# label_name = 'model_data_distribution_small.json'
label_name = 'model_data_distribution.json'
extract_frame_model = ['interval_continuous_frame_extraction', 5, False] # 抽帧类型，帧数, 数据均衡flag
SeqNum = 5
LMultiView = 2
img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
E2etlr_train_pipeline = [
    dict(type='HozonE2eTlrLoadSequenceInfo', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView],
         crop_size = crop_size, img_scale = img_scale, img_norm_cfg = img_norm_cfg),
    dict(type='HozonE2eTlrFormatBundle'),
    dict(type='Collect', keys=['imgs', 'gt_labels'],
         meta_keys=('filename',  'ori_shape', 'img_shape', 'task_flag'))
]
E2etlr_test_pipeline = [
    dict(type='HozonE2eTlrLoadSequenceInfoTest', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView],
         crop_size = crop_size, img_scale = img_scale, img_norm_cfg = img_norm_cfg),
    dict(type='HozonE2eTlrImageToTensor', keys=['imgs']),
    dict(type='Collect', keys=['imgs'], meta_keys=('filename', 'img_shape'))
]

####  tlr2d parameter ####
Tlr2d_data_root = './data/Hozon_Dataset/VOCdevkit/VOC2004'
Tlr2d_train_data_name = 'trainval_e2e.txt'
Tlr2d_test_data_name = 'test_e2e.txt'
# Tlr2d_train_data_name = 'test_small.txt'
# Tlr2d_test_data_name = 'test_small.txt'
tlr2d_crop_size = [0, 640, 0, 1920]
tlr2d_img_scale = [(1536,512),(2304,768)]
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
        prefered_scale=(1920, 640),
        keep_ratio = False,
        ),
    dict(type='Pad', size_divisor=32),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='HozonE2eTlr2dFormatBundle'),
    dict(type='Collect', keys=['imgs', 'gt_bboxes', 'gt_labels', 'gt_colors', 'gt_shapes'],
         meta_keys=('filename',  'ori_shape', 'crop_size', 'scale_factor', 'pad_shape', 'img_shape', 'img_shape', 'task_flag'))
]

tlr2d_test_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(
     type='MultiScaleFlipAug',
        img_scale=(1920, 640),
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

