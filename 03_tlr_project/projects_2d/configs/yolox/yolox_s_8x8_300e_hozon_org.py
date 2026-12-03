_base_ = [
    '../_base_/datasets/hozon/hozon_mono2d_dataset_org.py',
    '../_base_/models/yolox.py',
    '../_base_/schedules/mmdet_schedule_1x.py',
    '../_base_/default_runtime.py']

##################################### model #############################
model = dict(bbox_head=dict(num_classes=2))
##############################train config #################################
base_batch_size=1
data = dict(samples_per_gpu=1)
max_epochs=300
runner = dict(type='EpochBasedRunner',max_epochs=max_epochs)
num_last_epochs = 15
interval = 10
evaluation = dict(
    interval=4,
    save_best='auto',
    dynamic_intervals=[(max_epochs - num_last_epochs, 1)],
    metric='bbox')
log_config = dict(interval=50)
checkpoint_config = dict(interval=5)  # 保存模型权重的间隔是 1 轮
# NOTE: `auto_scale_lr` is for automatically scaling LR,
# USER SHOULD NOT CHANGE ITS VALUES.
# base_batch_size = (8 GPUs) x (8 samples per GPU)
auto_scale_lr = dict(base_batch_size=base_batch_size)
############################## pretrain ###################################
##################################### optimizer #########################
resume_from=None
# default 8 gpu
optimizer = dict(
    lr=0.01,
    weight_decay=5e-4,
    nesterov=True,
    paramwise_cfg=dict(norm_decay_mult=0., bias_decay_mult=0.))

# learning policy
lr_config = dict(
    _delete_=True,
    policy='YOLOX',
    warmup='exp',
    by_epoch=False,
    warmup_by_epoch=True,
    warmup_ratio=1,
    warmup_iters=5,  # 5 epoch
    num_last_epochs=num_last_epochs,
    min_lr_ratio=0.05)
##################################### custom hook #########################
custom_hooks = [
    dict(
        type='YOLOXModeSwitchHook',
        num_last_epochs=num_last_epochs,
        priority=48),
    dict(
        type='SyncNormHook',
        num_last_epochs=num_last_epochs,
        interval=interval,
        priority=48),
    dict(
        type='ExpMomentumEMAHook',
        resume_from=resume_from,
        momentum=0.0001,
        priority=49)
]
#############################################################################

