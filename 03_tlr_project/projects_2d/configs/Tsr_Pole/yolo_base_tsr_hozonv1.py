_base_ = [
    '../_base_/datasets/hozon/hozon_20230413_tsr_pole.py',
    '../_base_/default_runtime.py']

##################################### model #############################
Proh_direction_numclasses = 9
Proh_object_numclasses = 4
Limit_speed_numclasses = 12
Proh_direction_class_weight=[1] * (Proh_direction_numclasses-1) + [0.2]
Proh_object_class_weight=[1] * (Proh_object_numclasses-1) + [0.2]
Limit_speed_class_weight=[0.2] + [1] * (Limit_speed_numclasses-3) + [2,2]

# model settings
norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='TsrPoleBaseYolo',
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
            type='TsrYoloHeadv1',
            num_classes=5,
            in_channels=128,
            feat_channels=128,
            strides=[8, 16, 32],
            stacked_convs = 2,
            task_name='Tsrv1',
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
            loss_proh_directions=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0,
                    class_weight=Proh_direction_class_weight
                    ),
            loss_proh_objects=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0,
                    class_weight=Proh_object_class_weight
                    ),
            loss_limit_speeds=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0,
                    class_weight=Limit_speed_class_weight
                    )                  
        )
    ],
    # training and testing settings
    train_cfg=dict(
        assigner=dict(type='SimOTAAssigner', center_radius=2.5)),
    test_cfg=dict(
        score_Tsr_thr=0.45, score_Pole_thr=0.4, nms=dict(type='nms', iou_threshold=0.65))
)


##############################train config #################################
data = dict(samples_per_gpu=10)
max_epochs = 40
runner = dict(type='EpochBasedRunner',max_epochs=max_epochs)
num_last_epochs = 10
evaluation = dict(
    interval=4,
    metric='mAP',
    scale_ranges=[(0, 32), (32, 64), (64, 128), (128, 256), (256, 512),(512, 1240), (0, 1240)], 
    iou_thr=0.7,
    save_path=None,
    save_eval_name=None,
    save_json=False
)

log_config = dict(interval=10)
checkpoint_config = dict(interval=10)  # 保存模型权重的间隔是 1 轮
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
auto_scale_lr = dict(base_batch_size=10)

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
# load_from = '/root/wsy/workspace/TSR/dl-framework-2d/work_dirs/TSR@QA5000@mutilresize/latest.pth'
load_from = False
# resume_from = '/root/wsy/dl-framework-2d/work_dirs/element#20230509#ARROW_CTRB_CLEAN_CROP73#Mutil_scale_SGD_change_noauto_scale_lr/epoch_15.pth'
### 模型保存格式：模型名称#数据#改动
work_dir = '/nas_fsd/wsy_data/code/TSR/dl-framework-2d/work_dirs/Limit_encode'
evaluation['save_path'] = work_dir + '/eval_result/'
evaluation['save_eval_name'] = 'Limit_encode.txt'

