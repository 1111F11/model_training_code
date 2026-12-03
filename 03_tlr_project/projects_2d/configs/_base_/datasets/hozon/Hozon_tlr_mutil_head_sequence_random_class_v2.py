##################################data ####################################

####  e2etlr parameter ####
E2etlr_img_scale = (1440, 480)
E2etlr_crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
E2eTlr_data_root = './data/Hozon_Dataset'
# E2etlr_label_name_list = ['label_data_tlr_orin/combine_9.4_mdc&orin&case&special_5.23.json', 'label_data_tlr_orin/orin_label_9.4_0320_0517_0522_0523_0520_0521_0524.json', \
#     'label_data_tlr_orin/orin_label_9.4_0507_0508_0509_0510_0511_0513_0514_0515_0516.json', 'label_data_tlr_orin_night/0528_and_0530_night.json', \
#     'label_data_tlr_orin_night/0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json']
# E2etlr_label_name_list = ['label_data_tlr_orin_tigger/20240819_tigger_cqy.json', ]
E2etlr_label_name_list = ['label_data_tlr_orin_night/0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json', 'label_data_tlr_orin_night/special_0528_and_0530_night.json',\
    'label_data_tlr_orin_night/special_0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json']

# E2etlr_label_name_list = ['label_data_tlr_orin_night/special_0528_and_0530_night.json', 'label_data_tlr_orin_night/special_0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json']
# E2etlr_label_name_list = ['label_data_tlr_orin_night/special_0528_and_0530_night.json', ]
    
# E2etlr_label_name_list = ['label_data_tlr_orin/model_data_distribution_small_cqy.json']
# E2etlr_label_name_list = ['label_data_tlr_orin_night/special_0528_and_0530_night.json', \
#     'label_data_tlr_orin_night/0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json', \
#     'label_data_tlr_orin_night/0722_0724_0726_night.json', \
#     'label_data_tlr_orin_night/0802_0731_0730_0729_night.json', \
#     'label_data_tlr_orin_night/special_0528_and_0530_night.json', \
#     'label_data_tlr_orin_night/special_0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json', \
#     'label_data_tlr_orin/combine_9.4_mdc&orin&case&special_5.23.json', \
#     'label_data_tlr_orin/orin_label_9.4_0320_0517_0522_0523_0520_0521_0524.json',\
#     'label_data_tlr_orin/orin_label_9.4_0507_0508_0509_0510_0511_0513_0514_0515_0516.json', \
#     'label_data_tlr_orin/special_combine_9.4_mdc&orin&case&special_5.23.json',\
#     'label_data_tlr_orin/special_orin_label_9.4_0320_0517_0522_0523_0520_0521_0524.json', \
#     'label_data_tlr_orin/special_orin_label_9.4_0507_0508_0509_0510_0511_0513_0514_0515_0516.json', \
#     'label_data_tlr_orin/speical_empty_5.28.json',\
#     'label_data_tlr_orin_spl/0709_0711_0715_0718_spl.json', 'label_data_tlr_orin_spl/0722_0724_0726_spl.json', \
#     'label_data_tlr_orin_badcase/20240829_badcase.json', \
#     'label_data_tlr_orin_tigger/20240809_tigger.json',\
#     'label_data_tlr_orin_tigger/20240819_tigger.json',
#     ]
# E2etlr_label_name_list = ['label_data_tlr_orin/model_data_distribution_small.json', ]

extract_frame_model = ['interval_continuous_frame_extraction', 12, True] # 抽帧类型，帧数, 数据均衡flag
SeqNum = 12
LMultiView = 2
Tlre2e_train_sequence_num = SeqNum * LMultiView
img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
e2e_2d_tlr_flag = True

E2etlr_train_pipeline = [
    dict(type='HozonE2e2dTlrLoadSequenceInfo', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView],
         crop_size = E2etlr_crop_size, img_scale = E2etlr_img_scale, img_norm_cfg = img_norm_cfg, e2e_2d_tlr_flag = e2e_2d_tlr_flag),
    dict(type='HozonE2e2dTlrFormatBundle', keys=['gt_labels', 'gt_bboxes', 'gt_labels_2d', 'gt_colors', 'gt_shapes', 'gt_sub_flags', 'bbox_offset', 'gt_flags']),
    dict(type='Collect', keys=['img', 'gt_labels', 'gt_bboxes', 'gt_labels_2d', 'gt_colors', 'gt_shapes', 'gt_sub_flags', 'gt_flags'],
         meta_keys=('filename',  'ori_shape', 'img_shape'))
]
E2etlr_test_pipeline = [
    dict(type='HozonE2eTlrLoadSequenceInfoTest', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView],
         crop_size = E2etlr_crop_size, img_scale = E2etlr_img_scale, img_norm_cfg = img_norm_cfg),
    dict(type='HozonE2eTlrImageToTensor', keys=['img']),
    dict(type='Collect', keys=['img'], meta_keys=('filename', 'img_shape', 'ori_shape', 'bbox_offset', 'scale_factor'))
]

####  tlr2d parameter ####
img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)
Tlr2d_data_root = './data/Hozon_Dataset/tlr2d_data'
# Tlr2d_train_data_name_list = ['val_tlr2d_balance_5.10_small.json', ]
# Tlr2d_test_data_name_list = ['val_tlr2d_balance_5.10_small.json', ]
Tlr2d_train_data_name_list = ['train_tlr2d_0507_0429_add_0508_night.json', 'train_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json', 'train_tlr2d_tlr2d_5.8_6.3_6.13_6.18.json']
Tlr2d_test_data_name_list = ['val_tlr2d_0507_0429_add_0508_night.json', 'val_tlr2d_0515_0517_0527_0614_0618_0625_0621_night.json', 'val_tlr2d_tlr2d_5.8_6.3_6.13_6.18.json']

TlrSeqNum = 1
TlrLMultiView = 1
Tlr2d_train_sequence_num = TlrSeqNum * TlrLMultiView
tlr2d_crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
# E2etlr_crop_size = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
tlr2d_img_scale_info = dict(tlr2d_img_scale_range=[(960,320),(1440, 480)], tlr2d_img_scale_ratio = 0.7,
                            tlr2d_prefered_scale = (1440, 480))
                            
tl2d_img_scale = (1440, 480)
tlr2d_train_pipeline = [
    dict(type='HozonTlr2dLoadSequenceInfo', to_float32=True, color_type='color', Frame_View_nums = [TlrSeqNum, TlrLMultiView],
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
    persistent_workers=True,
    prefetch_factor=20,
    pin_memory=True,
    train=dict(
        type='HozonE2eTlrDatasetMutilTaskMutilClassv2',
        tlr2d_info = dict(
            data_root=Tlr2d_data_root,
            Tlr2d_train_data_name=None, # 占位符，没用
            Tlr2d_test_data_name=None, # 占位符，没用
            Tlr2d_train_data_name_list=Tlr2d_train_data_name_list,
            Tlr2d_test_data_name_list=Tlr2d_test_data_name_list,
            pipeline=tlr2d_train_pipeline,
            Tlr2d_train_sequence_num=Tlr2d_train_sequence_num,
            task_flag=0,
            img_prefix=None
        ),
        e2etlr_info = dict(
            ann_file=E2eTlr_data_root, # 占位符，没用
            data_root=E2eTlr_data_root,
            mutil_ann_files= E2etlr_label_name_list,
            pipeline=E2etlr_train_pipeline,
            extract_frame_model = extract_frame_model,
            task_flag=1,
            img_prefix=None,
            exist_choice_balance_json=True,
            SeqNum=SeqNum,
            LMultiView=LMultiView,
            e2e_2d_tlr_flag=True
        ),
        test_mode=False
    ),
    val=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type="HozonE2eDataset2dMutilClass",
                data_root=Tlr2d_data_root,
                Tlr2d_train_data_name=None, # 占位符，没用
                Tlr2d_test_data_name=None, # 占位符，没用
                Tlr2d_train_data_name_list=Tlr2d_train_data_name_list,
                Tlr2d_test_data_name_list=Tlr2d_test_data_name_list,
                pipeline=tlr2d_test_pipeline,
                test_mode=True,
                task_flag=0,
                img_prefix=None
            ),
            dict(
                type="HozonE2eTlrDatasetE2ev1",
                ann_file=E2eTlr_data_root, # 占位符，没用
                data_root=E2eTlr_data_root,
                mutil_ann_files= E2etlr_label_name_list,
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
                Tlr2d_train_data_name=None, # 占位符，没用
                Tlr2d_test_data_name=None, # 占位符，没用
                Tlr2d_train_data_name_list=Tlr2d_train_data_name_list,
                Tlr2d_test_data_name_list=Tlr2d_test_data_name_list,
                pipeline=tlr2d_test_pipeline,
                test_mode=True,
                task_flag=0,
                img_prefix=None
            ),
            dict(
                type="HozonE2eTlrDatasetE2ev1",
                ann_file=E2eTlr_data_root, # 占位符，没用
                data_root=E2eTlr_data_root, 
                mutil_ann_files= E2etlr_label_name_list,
                extract_frame_model = extract_frame_model,
                test_mode=True,
                img_prefix=None,
                pipeline=E2etlr_test_pipeline,
                task_flag=1
            )
        ]
    )
)

