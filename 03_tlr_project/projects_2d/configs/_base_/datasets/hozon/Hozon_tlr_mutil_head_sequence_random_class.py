##################################data ####################################

####  e2etlr parameter ####
E2etlr_img_scale = (1440, 480)
E2etlr_crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
E2eTlr_data_root = './data/Hozon_Dataset/'
# E2etlr_label_name =  'label_data_tlr_orin/model_data_distribution_small.json'
E2etlr_label_name =  'label_data_tlr_orin/combine_mdc&orin&case&special_5.23.json'

extract_frame_model = ['interval_continuous_frame_extraction', 10, True] # 抽帧类型，帧数, 数据均衡flag
E2eSeqNum = 10
E2eMultiView = 2
img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
E2etlr_train_pipeline = [
    dict(type='HozonE2eTlrLoadSequenceInfo', to_float32=True, color_type='color', Frame_View_nums = [E2eSeqNum, E2eMultiView],
         crop_size = E2etlr_crop_size, img_scale = E2etlr_img_scale, img_norm_cfg = img_norm_cfg),
    dict(type='HozonE2eTlrFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_labels'],
         meta_keys=('filename',  'ori_shape', 'img_shape'))
]
E2etlr_test_pipeline = [
    dict(type='HozonE2eTlrLoadSequenceInfoTest', to_float32=True, color_type='color', Frame_View_nums = [E2eSeqNum, E2eMultiView],
         crop_size = E2etlr_crop_size, img_scale = E2etlr_img_scale, img_norm_cfg = img_norm_cfg),
    dict(type='HozonE2eTlrImageToTensor', keys=['img']),
    dict(type='Collect', keys=['img'], meta_keys=('filename', 'img_shape'))
]


####  tlr2d parameter ####
img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
Tlr2d_data_root = './data/Hozon_Dataset/tlr2d_data'
# Tlr2d_train_data_name = 'val_tlr2d_balance_5.10_small.json'
# Tlr2d_test_data_name = 'val_tlr2d_balance_5.10_small.json'
Tlr2d_train_data_name = 'train_tlr2d_0506special_add_0507_0429.json'
Tlr2d_test_data_name = 'val_tlr2d_0506special_add_0507_0429.json'
# Tlr2d_train_data_name = 'train_tlr2d_balance_4.11_add_special_parking_highway_4.2.json'
# Tlr2d_test_data_name = 'val_tlr2d_balance_base_data_add_4.11.json'
Tlr2dSeqNum = 1
Tlr2dMultiView = 1
Tlr2d_train_sequence_num = Tlr2dSeqNum * Tlr2dMultiView
tlr2d_crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
tlr2d_img_scale_info = dict(tlr2d_img_scale_range=[(960,320),(1440, 480)], tlr2d_img_scale_ratio = 0.7,
                            tlr2d_prefered_scale = (1440, 480))
tl2d_img_scale = (1440, 480)
tlr2d_train_pipeline = [
    dict(type='HozonTlr2dLoadSequenceInfo', to_float32=True, color_type='color', Frame_View_nums = [Tlr2dSeqNum, Tlr2dMultiView],
        crop_size = tlr2d_crop_size, img_scale_info = tlr2d_img_scale_info, img_norm_cfg = img_norm_cfg, pad_size=16),
    dict(type='HozonE2eTlr2dSequenceFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_colors', 'gt_shapes', 'gt_sub_flags'],
         meta_keys=('filename',  'ori_shape', 'scale_factor', 'pad_shape', 'img_shape'))
]

tlr2d_test_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(
     type='MultiScaleFlipAug',
        img_scale=tl2d_img_scale,
        flip=False,
        transforms=[
            dict(type='HozonCrop', 
                crop_size=tlr2d_crop_size,
                crop_type='absolute',
                allow_negative_crop=True,
                bbox_clip_border=True,
                filter_infos = ['gt_labels', 'gt_colors', 'gt_shapes', 'gt_sub_flags']),
            dict(type='Resize', keep_ratio=False),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='HozonE2eTlr2dImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'], meta_keys=('filename', 'ori_filename', 'scale_factor', 'pad_shape', 'bbox_offset', 'img_shape'))
        ])
]

# Use RepeatDataset to speed up training
data = dict(
    samples_per_gpu=10,
    workers_per_gpu=10,
    train=dict(
        type='HozonE2eTlrDatasetMutilTaskMutilClass',
        tlr2d_info = dict(
            data_root=Tlr2d_data_root,
            Tlr2d_train_data_name=Tlr2d_train_data_name,
            Tlr2d_test_data_name=Tlr2d_test_data_name,
            pipeline=tlr2d_train_pipeline,
            Tlr2d_train_sequence_num=Tlr2d_train_sequence_num,
            task_flag=0,
            img_prefix=None
        ),
        e2etlr_info = dict(
            ann_file=E2eTlr_data_root + E2etlr_label_name,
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
                type="HozonE2eDataset2dMutilClass",
                data_root=Tlr2d_data_root,
                Tlr2d_train_data_name=Tlr2d_train_data_name,
                Tlr2d_test_data_name=Tlr2d_test_data_name,
                pipeline=tlr2d_test_pipeline,
                test_mode=True,
                task_flag=0,
                img_prefix=None
            ),
            dict(
                type="HozonE2eTlrDatasetE2e",
                ann_file=E2eTlr_data_root + E2etlr_label_name,
                data_root=E2eTlr_data_root,
                extract_frame_model = extract_frame_model,
                test_mode=True,
                img_prefix=None,
                pipeline=E2etlr_test_pipeline,
                task_flag=1
            ),
        ]
    ),
    test=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type="HozonE2eDataset2dMutilClass",
                data_root=Tlr2d_data_root,
                Tlr2d_train_data_name=Tlr2d_train_data_name,
                Tlr2d_test_data_name=Tlr2d_test_data_name,
                pipeline=tlr2d_test_pipeline,
                test_mode=True,
                task_flag=0,
                img_prefix=None
            ),
            dict(
                type="HozonE2eTlrDatasetE2e",
                ann_file=E2eTlr_data_root + E2etlr_label_name,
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

