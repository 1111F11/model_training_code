_base_ = './sparse_rcnn_r50_fpn_1x_hozon.py'
########################### model ###################
model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type='Pretrained',
                      checkpoint='torchvision://resnet101')))
##############################train config #################################
# optimizer
base_batch_size=56
data = dict(
    samples_per_gpu=base_batch_size,
    workers_per_gpu=20,
    test=dict(
        samples_per_gpu=20))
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
optimizer = dict(_delete_=True, type='AdamW', lr=0.000025, weight_decay=0.0001)
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))
######################## pretrain ############################