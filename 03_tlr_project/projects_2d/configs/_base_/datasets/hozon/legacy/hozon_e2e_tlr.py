##################################data ####################################
img_scale = (960,320)

# dataset settings
E2eTlr_data_root = ['./data/Hozon_Dataset/frame_first/', './data/Hozon_Dataset/data_collect_08_18/', './data/Hozon_Dataset/data_collect_08_18/']
image_folder = ['frames', 'frame_08_18', 'frame_08_18']
label_folder = ['train_1_second_10_frame_v3.json', '1_second_10_frame_v3.json', '1_second_10_frame_v3_samll.json']
data_mode = ['Single_view_mixed_train', 'Two_view_train']

SeqNum = 10
LMultiView = 1

img_norm_cfg = dict(
    mean=[134, 135, 141], std=[51, 45, 52], to_rgb=False)

E2etlr_train_pipeline = [
    dict(type='HozonE2eTlrLoadImageFromFile', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView]),
    dict(type='HozonE2eTlrLoadAnnotations', gt_labels=True),
    dict(
        type='HozonE2eTlrResize',
        img_scale=img_scale,
        ),
    dict(type='HozonE2eTlrNormalize', **img_norm_cfg),
    dict(type='HozonE2eTlrFormatBundle'),
    dict(type='Collect', keys=['imgs', 'gt_labels'],
         meta_keys=('filename', 'scale_factor', 'pad_shape', 'ori_shape', 'img_norm_cfg', 'img_shape', 'task_flag'))
]

test_pipeline = [
    dict(type='HozonE2eTlrLoadImageFromFile', to_float32=True, color_type='color', Frame_View_nums = [SeqNum, LMultiView]),
    dict(
        type='HozonE2eTlrResize',
        img_scale=img_scale,
        ),
    dict(type='HozonE2eTlrNormalize', **img_norm_cfg),
    dict(type='HozonE2eTlrImageToTensor', keys=['imgs']),
    dict(type='Collect', keys=['imgs'], meta_keys=('filename', 'scale_factor', 'pad_shape', 'img_shape'))
]

# Use RepeatDataset to speed up training
data = dict(
    samples_per_gpu=10,
    workers_per_gpu=20,
    train=dict(
            type = "HozonE2eTlrDataset",
            ann_file = E2eTlr_data_root[0] + label_folder[0],
            image_file = E2eTlr_data_root[0] + image_folder[0],
            data_root = E2eTlr_data_root[0],
            pipeline = E2etlr_train_pipeline,
            data_mode = data_mode[0],
            task_flag = 0,
            img_prefix = None
            ),
    val=dict(
            type = "HozonE2eTlrDataset",
            ann_file = E2eTlr_data_root[1] + label_folder[1],
            image_file = E2eTlr_data_root[1] + image_folder[1],
            data_root = E2eTlr_data_root[1],
            data_mode = data_mode[0],
            test_mode = True,
            img_prefix = None,
            task_flag = 0,
            pipeline = test_pipeline
            ),
    test=dict(
            type = "HozonE2eTlrDataset",
            ann_file = E2eTlr_data_root[1] + label_folder[1],
            image_file = E2eTlr_data_root[1] + image_folder[1],
            data_root = E2eTlr_data_root[1],
            data_mode = data_mode[0],
            test_mode = True,
            img_prefix = None,
            pipeline = test_pipeline,
            task_flag = 0
            )
)
