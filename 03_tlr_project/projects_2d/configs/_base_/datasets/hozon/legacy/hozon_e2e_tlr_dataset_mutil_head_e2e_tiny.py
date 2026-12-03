##################################data ####################################

####  e2etlr parameter ####
img_scale = (1440, 480)
crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]],
E2eTlr_data_root = './data/Hozon_Dataset/labeled_data_tlr/'
# label_name = 'model_data_distribution_small.json'
# label_name = 'model_data_distribution.json'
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
         meta_keys=('filename',  'ori_shape', 'img_shape', 'task_flag'))
]
test_pipeline = [
    dict(type='HozonE2eTlrLoadSequenceInfoTest', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView],
         crop_size = crop_size, img_scale = img_scale, img_norm_cfg = img_norm_cfg),
    dict(type='HozonE2eTlrImageToTensor', keys=['imgs']),
    dict(type='Collect', keys=['imgs'], meta_keys=('filename', 'img_shape'))
]

# Use RepeatDataset to speed up training
data = dict(
    samples_per_gpu=10,
    workers_per_gpu=20,
    train=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type="HozonE2eTlrDataset12_04",
                ann_file=E2eTlr_data_root + label_name,
                data_root=E2eTlr_data_root,
                pipeline=E2etlr_train_pipeline,
                extract_frame_model = extract_frame_model,
                task_flag=1,
                img_prefix=None
            )
        ]
    ),
    val=dict(
        type='ConcatDataset',
        datasets=[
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

