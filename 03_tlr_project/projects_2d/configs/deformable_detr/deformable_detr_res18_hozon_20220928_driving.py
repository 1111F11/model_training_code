_base_ = [
    '../_base_/models/deformable_detr.py',
    '../_base_/schedules/mmdet_schedule_1x.py',
    '../_base_/default_runtime.py']
##################################data ####################################
image_size = (1920,1080) # (w,h), resize 0.6->1152x648
# crop_size = (544, 1152) # (h,w), resize 0.5
# dataset settings
data_root = 'data/privacy_detection/'
dataset_type = 'HozonMonoPrivacyDataset'
train_json_file = 'annotations_combine/train_20220928_driving.json'
val_json_file = 'annotations_combine/val_20220928_driving.json'
image_folder='images'
# val_json_file='test/images/driving/annotations/bad_case_1152x544_200w.json'#
# image_folder = 'test/images'
img_norm_cfg = dict(
    mean=[103.53, 116.28, 123.675], std=[1, 1, 1], to_rgb=False)

train_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True, color_type='color'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18),
    # dict(
    #     type='Resize',
    #     img_scale=image_size,
    #     ratio_range=(0.6,0.6),
    #     multiscale_mode='range',
    #     keep_ratio=True),
    # dict(type='VerticalCrop', 
    #     crop_size=crop_size,
    #     crop_type='absolute',
    #     allow_negative_crop=False,
    #     recompute_bbox=False,
    #     bbox_clip_border=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels'],
         meta_keys=('filename', 'ori_filename', 'scale_factor', 'pad_shape', 'img_shape'))
]
test_pipeline = [
    dict(type='LoadImageFromFile',to_float32=True, color_type='color'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=image_size,
        flip=False,
        transforms=[
            # dict(
            #     type='Resize',
            #     img_scale=image_size,
            #     ratio_range=(0.6,0.6),
            #     multiscale_mode='range',
            #     keep_ratio=True,
            #     override=True),
            # dict(type='VerticalCrop', 
            #     crop_size=crop_size,
            #     crop_type='absolute',
            #     allow_negative_crop=False,
            #     recompute_bbox=False,
            #     bbox_clip_border=True),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', 
                meta_keys=('filename', 'ori_filename', 'ori_shape',
                           'img_shape', 'scale_factor', 'img_norm_cfg'),
                keys=['img'])
        ])
]
# Use RepeatDataset to speed up training
base_batch_size=1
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
        type='DeformableDetrHeadHozon',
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