_base_ = [
    # '../_base_/datasets/hozon/hozon_centernet_20220907_driving_1920x1080.py',
    '../_base_/models/centernet.py',
    '../_base_/schedules/mmdet_schedule_1x.py',
    '../_base_/default_runtime.py']
##################################data ####################################
image_size = (1920,1080)
# dataset settings
data_root = 'data/privacy_detection/'
dataset_type = 'HozonMonoPrivacyDataset'
# train_json_file = 'annotations_combine/train_2022_09_07_driving.json'
# val_json_file = 'annotations_combine/val_2022_09_07_driving.json'
# train_json_file = 'annotations/driving/2022_08_22_7v_3w/train_2022_08_22_7v_3w.json'
# val_json_file = 'annotations/driving/2022_08_22_7v_3w/val_2022_08_22_7v_3w.json'
train_json_file = 'annotations_combine/train_20220928_driving.json'
# val_json_file = 'annotations_combine/val_20220928_driving.json'
val_json_file='test/images/driving/annotations/test_image_0913.json'
# image_folder = 'images'
image_folder = 'test/images'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
# img_norm_cfg = dict(
#     mean=[103.53, 116.28, 123.675], std=[1, 1, 1], to_rgb=False)

train_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels'])
]
test_pipeline = [
    dict(type='LoadImageFromFile',to_float32=True, color_type='color'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=image_size,
        # scale_factor=1.0,
        flip=False,
        transforms=[
            dict(
                type='Resize',
                img_scale=image_size,
                ratio_range=(0.5,0.5),
                multiscale_mode='range',
                keep_ratio=True),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', 
                meta_keys=('filename', 'ori_filename', 'ori_shape',
                           'img_shape', 'scale_factor', 'img_norm_cfg'),
                keys=['img'])
        ])
]

# Use RepeatDataset to speed up training
base_batch_size=55
data = dict(
    samples_per_gpu=base_batch_size,
    workers_per_gpu=20,
    train=dict(
        _delete_=True,
        type='RepeatDataset',
        times=5,
        dataset=dict(
            type=dataset_type,
            ann_file=data_root + train_json_file,
            img_prefix=data_root + image_folder,
            pipeline=train_pipeline)),
    val=dict(
        type=dataset_type,
        ann_file=data_root + val_json_file,
        img_prefix=data_root + image_folder,
        pipeline=test_pipeline),
    test=dict(
        samples_per_gpu=20,
        type=dataset_type,
        ann_file=data_root + val_json_file,
        img_prefix=data_root + image_folder,
        pipeline=test_pipeline))
############### model #################
model = dict(
    bbox_head=dict(
        type='CenterNetHeadHozon',
        num_classes=2))
##############################train config #################################
max_epochs=200
runner = dict(type='EpochBasedRunner',max_epochs=max_epochs)
num_last_epochs = 15
interval = 20
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=1.0 / 1000,
    step=[150, 180])  # the real step is [18*5, 24*5]

evaluation = dict(
    interval=interval,
    save_best='auto',
    dynamic_intervals=[(max_epochs - num_last_epochs, 1)],
    metric='bbox')
log_config = dict(interval=10)
checkpoint_config = dict(interval=5)  # 保存模型权重的间隔是 1 轮
auto_scale_lr = dict(base_batch_size=base_batch_size)
############### optimizer #################
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))
######################## pretrain ############################