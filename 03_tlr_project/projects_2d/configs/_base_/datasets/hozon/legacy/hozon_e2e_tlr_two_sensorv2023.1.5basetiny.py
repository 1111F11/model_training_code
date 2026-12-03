##################################data ####################################
# img_scale = (960,320)
# img_scale = (1920,640)
img_scale = (1440, 480)
# crop_size = [[0, 1280, 0, 3840], [0, 1280, 0, 3840]],
crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]],

# [name: "fisheye_front", left_offset: 960, top_offset: 360, crop_width: 1920, crop_height: 640, resize_width: 1920 ,resize_height: 640]
# [name: "front", left_offset: 480, top_offset: 0, crop_width: 2880, crop_height: 960, resize_width: 1920 ,resize_height: 640]

# dataset settings
E2eTlr_data_root = './data/Hozon_Dataset/labeled_data_tlr/'
# label_name = 'model_data_distribution.json'
label_name = 'model_data_distribution_2024.1.5.json'

# label_name = ['Continuous_data_tlr_1_label.json', 'e2e_tlr_empty_tlr_3_label.json', "Continuous_data_tlr_EP40-0S-41_20230723_114443_merge.json", "e2e_tlr_empty_tlr_9_label.json"]
# label_name = ['Continuous_data_tlr_1_label_small.json', 'e2e_tlr_empty_tlr_3_label_small.json', "Continuous_data_tlr_EP40-0S-41_20230723_114443_merge_small.json", "e2e_tlr_empty_tlr_9_label_small.json"]
# extract_frame_model = ['continuous_frame_extraction', 10, 1000] # 抽帧类型，帧数，毫秒数 如：一秒取10帧
# extract_frame_model = ['m_second_frame_extraction', 5, 1000] # 跳跃取10帧
extract_frame_model = ['interval_continuous_frame_extraction', 5, True] # 抽帧类型，帧数 如：连续取10帧
# extract_frame_model = ['interval_continuous_frame_extraction_v1', 5, 1000] # 抽帧类型，帧数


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

# 1920 640
test_pipeline = [
    dict(type='HozonE2eTlrLoadSequenceInfoTest', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView],
         crop_size = crop_size, img_scale = img_scale, img_norm_cfg = img_norm_cfg),
    dict(type='HozonE2eTlrImageToTensor', keys=['imgs']),
    dict(type='Collect', keys=['imgs'], meta_keys=('filename', 'img_shape'))
]

# Use RepeatDataset to speed up training
data = dict(
    samples_per_gpu=10,
    workers_per_gpu=16,
    train=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type="HozonE2eTlrDataset12_04",
                ann_file=E2eTlr_data_root + label_name,
                data_root=E2eTlr_data_root,
                pipeline=E2etlr_train_pipeline,
                extract_frame_model = extract_frame_model,
                task_flag=0,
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
                task_flag=0,
                pipeline=test_pipeline
            )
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
                pipeline=test_pipeline,
                task_flag=0
            )
        ]
    )
)

