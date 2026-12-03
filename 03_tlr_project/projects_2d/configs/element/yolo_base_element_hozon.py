_base_ = [
    '../_base_/datasets/hozon/hozon_20230413_element.py',
    '../_base_/default_runtime.py']

##################################### model #############################
# model settings
norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='ElementBaseYolo',
    backbone=dict(
        type='HonZonResNet',
        depth=34,
        num_stages=4,
        out_indices=(1, 2, 3),
        dilations=(1, 1, 1, 1),
        strides=(1, 2, 2, 2),
        drop_ratios=None,
        drop_blocksize=3,
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    neck=dict(
        type='ElementBasePAFPN',
        in_channels=[128, 256, 512],
        out_channels=128,
        num_csp_blocks=1),
    task_heads=[
        dict(
            type='ElementCtrbYoloHead',
            num_classes=4,
            in_channels=128,
            feat_channels=128,
            strides=[8, 16, 32],
            stacked_convs = 2,
            task_name='Ctrb',
            loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0),
            loss_bbox=dict(
                    type='IoULoss',
                    mode='square',
                    eps=1e-16,
                    reduction='sum',
                    loss_weight=5.0),
            loss_obj=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0),
            loss_l1=dict(
                    type='L1Loss',
                    reduction='sum',
                    loss_weight=1.0),
            loss_corners_flag=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0),
            loss_corners_cord=dict(
                    type='SmoothL1Loss',
                    reduction='sum',
                    loss_weight=2.0)
        ), 
        dict(
            type='ElementArrowYoloHead',
            num_classes=12,
            in_channels=128,
            feat_channels=128,
            strides=[8, 16, 32],
            stacked_convs = 2,
            task_name='Arrow',
            loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0),
            loss_bbox=dict(
                    type='IoULoss',
                    mode='square',
                    eps=1e-16,
                    reduction='sum',
                    loss_weight=5.0),
            loss_obj=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0),
            loss_l1=dict(
                    type='L1Loss',
                    reduction='sum',
                    loss_weight=1.0),
            loss_corners_flag=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0),
            loss_corners_cord=dict(
                    type='SmoothL1Loss',
                    reduction='sum',
                    loss_weight=2.0)
        )
    ],
    # training and testing settings
    train_cfg=dict(
        assigner=dict(type='SimOTAAssigner', center_radius=2.5)),
    test_cfg=dict(
        score_Ctrb_thr=0.45, score_Arrow_thr=0.4, nms=dict(type='nms', iou_threshold=0.65))
)


##############################train config #################################
data = dict(samples_per_gpu=20)
max_epochs = 30
runner = dict(type='EpochBasedRunner',max_epochs=max_epochs)
num_last_epochs = 10
evaluation = dict(
    interval=4,
    metric='mAP',
    scale_ranges=[(0, 32), (32, 64), (64, 128), (128, 256), (256, 1920), (0, 1920)], 
    iou_thr=0.7)

log_config = dict(interval=10)
checkpoint_config = dict(interval=5)  # 保存模型权重的间隔是 1 轮
# NOTE: `auto_scale_lr` is for automatically scaling LR,
# USER SHOULD NOT CHANGE ITS VALUES.
# base_batch_size = (8 GPUs) x (8 samples per GPU)
# auto_scale_lr = dict(base_batch_size=base_batch_size)
############################## pretrain ###################################
##################################### optimizer ##########################
#SGD
optimizer = dict(
    type='SGD',
    lr=0.005,
    momentum=0.9,
    weight_decay=5e-4,
    nesterov=True,
    paramwise_cfg=dict(norm_decay_mult=0., bias_decay_mult=0.))
optimizer_config = dict(grad_clip=None)
lr_config = dict(policy='CosineAnnealing',
                 warmup='linear',
                 warmup_iters=500,
                 warmup_ratio=0.1, 
                 min_lr=1e-5,
                 by_epoch=True)
auto_scale_lr = dict(base_batch_size=200)

#AdamW
# optimizer = dict(type='AdamW', lr=2e-4, weight_decay=0.01)
# optimizer_config = dict(grad_clip=None)
# lr_config = dict(
#     policy='step',
#     warmup='linear',
#     warmup_iters=500,
#     warmup_ratio=0.001,
#     step=[10, 20])

##################################### custom hook #########################
custom_hooks = [
    dict(
        type='YOLOXBoxLossSwitchHook',
        num_last_epochs=num_last_epochs,
        priority=48)
]
###################################### default_runtime #######################################
find_unused_parameters=True
plugin=True
plugin_dir='projects_2d/mmdet2d_plugin/'
log_level = 'INFO'
workflow = [('train', 1)]
dist_params = dict(backend='nccl')
load_from = None
# resume_from = '/root/wsy/dl-framework-2d/work_dirs/element#20230509#ARROW_CTRB_CLEAN_CROP73#Mutil_scale_SGD_change_noauto_scale_lr/epoch_15.pth'
### 模型保存格式：模型名称#时间#数据#改动
work_dir = '/root/wsy/dl-framework-2d/work_dirs/element#20230509#ARROW_CTRB_CLEAN_CROP73_Add_Black#Mutil_scale_SGD'



