##################################data ####################################

####  e2etlr parameter ####
img_scale = (1440, 480)
crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]],
E2eTlr_data_root = './data/Hozon_Dataset/labeled_data_tlr/'
# label_name = 'model_data_distribution_small.json'
label_name = 'model_data_distribution_2024.1.5.json'
extract_frame_model = ['interval_continuous_frame_extraction', 5, True] # 抽帧类型，帧数, 数据均衡flag
SeqNum = 5
LMultiView = 2
img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
E2etlr_train_pipeline = [
    dict(type='HozonE2eTlrLoadSequenceInfo', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView],
         crop_size = crop_size, img_scale = img_scale, img_norm_cfg = img_norm_cfg),
    dict(type='HozonE2eTlrFormatBundle'),
    dict(type='Collect', keys=['imgs', 'gt_labels'],
         meta_keys=('filename',  'ori_shape', 'img_shape'))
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
SeqNum2d = 8
LMultiView2d = 1
Tlr2d_train_sequence_num = SeqNum2d * LMultiView2d
tlr2d_crop_size = [[0, 640, 0, 1920], [0, 640, 0, 1920]]
tlr2d_img_scale_info = dict(tlr2d_img_scale_range = [(960,320),(1440, 480)], tlr2d_img_scale_ratio = 0.7, tlr2d_prefered_scale = (1440, 480))
tlr2d_input_size = (1920,640) # 提前crop了 因此需要变动

tlr2d_train_pipeline = [
    dict(type='HozonTlr2dLoadSequenceInfo', to_float32=True, color_type='color', Frame_View_nums = [SeqNum2d, LMultiView2d],
    crop_size = False, img_scale_info = tlr2d_img_scale_info, img_norm_cfg = img_norm_cfg, pad_size=16),
    dict(type='HozonE2eTlr2dSequenceFormatBundle'),
    dict(type='Collect', keys=['imgs', 'gt_bboxes', 'gt_labels', 'gt_colors', 'gt_shapes'],
         meta_keys=('filename',  'ori_shape', 'scale_factor', 'pad_shape', 'img_shape'))
]

tlr2d_test_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(
     type='MultiScaleFlipAug',
        img_scale=(1920, 640),
        flip=False,
        transforms=[
            dict(type='HozonCrop', 
                crop_size=tlr2d_crop_size[0],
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
    workers_per_gpu=10,
    train=dict(
        type='HozonE2eTlrDatasetMutilTaskv1',
        tlr2d_info = dict(
            data_root=Tlr2d_data_root,
            Tlr2d_train_data_name=Tlr2d_train_data_name,
            Tlr2d_test_data_name=Tlr2d_test_data_name,
            input_size=tlr2d_input_size,
            pipeline=tlr2d_train_pipeline,
            Tlr2d_train_sequence_num = Tlr2d_train_sequence_num,
            task_flag=0,
            img_prefix=None
        ),
        e2etlr_info = dict(
            ann_file=E2eTlr_data_root + label_name,
            data_root=E2eTlr_data_root,
            pipeline=E2etlr_train_pipeline,
            extract_frame_model = extract_frame_model,
            task_flag=1,
            img_prefix=None
        ),
        test_mode=False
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
            ),
            dict(
                type="HozonE2eTlrDataset12_04",
                ann_file=E2eTlr_data_root + label_name,
                data_root=E2eTlr_data_root,
                extract_frame_model = extract_frame_model,
                test_mode=True,
                img_prefix=None,
                task_flag=1,
                pipeline=E2etlr_test_pipeline
            ),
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
            ),
            dict(
                type="HozonE2eTlrDataset12_04",
                ann_file=E2eTlr_data_root + label_name,
                data_root=E2eTlr_data_root,
                extract_frame_model = extract_frame_model,
                test_mode=True,
                img_prefix=None,
                pipeline=E2etlr_test_pipeline,
                task_flag=1
            )
        ]
    )
)