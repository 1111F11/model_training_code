_base_ = [
    '../_base_/models/deformable_detr.py',
    # '../_base_/schedules/mmdet_schedule_1x.py',
    '../_base_/default_runtime.py']
##################################data ####################################
image_size = (1920,1080) # (w,h), resize 0.6->1152x648
num_classes=28
# crop_size = (544, 1152) # (h,w), resize 0.5
# dataset settings
data_root = 'data/2d_dataset/class_detection/'
dataset_type = 'HozonMonoClassDetDataset'
train_json_file = 'annotations/20220921_0922_0923_82/train_20220921_0922_0923_82.json'
# val_json_file = 'annotations/20220921_0922_0923_82/val_20220921_0922_0923_82.json'
image_folder='images'
val_json_file='pred/20220921_82_special_car.json'#

data_root = 'data/2d_dataset/test/class_detection/'
val_json_file='pred/HZ042_20221206.json'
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
base_batch_size_per=1
data = dict(
    samples_per_gpu=base_batch_size_per,
    workers_per_gpu=20,
    train=dict(
        type=dataset_type,
        ann_file=data_root + train_json_file,
        img_prefix=data_root + image_folder,
        pipeline=train_pipeline),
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
        num_classes=num_classes))
##############################train config #################################
max_epochs=50
runner = dict(type='EpochBasedRunner',max_epochs=max_epochs)
interval = 5
lr_config = dict(policy='step', step=[40])
num_last_epochs=10
evaluation = dict(
    interval=interval,
    save_best='auto',
    dynamic_intervals=[(max_epochs - num_last_epochs, 1)],
    metric='bbox')
log_config = dict(interval=interval)
checkpoint_config = dict(interval=interval)  # 保存模型权重的间隔是 1 轮
auto_scale_lr = dict(base_batch_size=32)
############### optimizer #################
# optimizer
optimizer = dict(
    type='AdamW',
    lr=2e-4,
    weight_decay=0.0001,
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),
            'sampling_offsets': dict(lr_mult=0.1),
            'reference_points': dict(lr_mult=0.1)
        }))
optimizer_config = dict(grad_clip=dict(max_norm=0.1, norm_type=2))
######################## pretrain ############################