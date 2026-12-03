_base_ = [
    '../_base_/datasets/hozon/hozon_tsr_ihbc.py',
    '../_base_/default_runtime.py']

##################################### model #############################
# class weight tsr
Proh_direction_numclasses = 9
Proh_object_numclasses = 4
Limit_speed_numclasses = 16
Proh_direction_class_weight=[1] * (Proh_direction_numclasses-1) + [0.2]
Proh_object_class_weight=[1] * (Proh_object_numclasses-1) + [0.2]
Limit_speed_class_weight=[1] * (Limit_speed_numclasses-1) + [0.2]

# class weight ihbc
sences_numclasses = 4
Sences_class_weight = [1] * (sences_numclasses) 
light_numclasses = 5
light_class_weight = [1] * (light_numclasses-1) + [1]

# model settings
norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='TsrPoleBaseYolo',
    backbone=dict(
        type='HonZonVisionResNet',
        depth=10,
        num_stages=2,
        out_indices=(0, 1),
        dilations=(1, 1),
        strides=(1, 2),
        drop_ratios=None,
        drop_blocksize=3,
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    neck=dict(
        type='ElementBasePAFPN',
        in_channels=[64, 128],
        out_channels=128,
        num_csp_blocks=1),
    task_heads=[
        dict(
            type='TsrYoloHead',
            num_classes=5,
            in_channels=128,
            feat_channels=128,
            strides=[4, 8],
            stacked_convs = 2,
            task_name='Tsr',
            task_flag=0,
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
                    loss_weight=2.0,
                    class_weight=Limit_speed_class_weight
                    )       
        ),
        dict(
            type='IhbcYoloHead',
            num_classes=light_numclasses,
            in_channels=128,
            feat_channels=128,
            strides=[4, 8],
            stacked_convs = 2,
            task_name='Ihbc',
            task_flag=[1,2],
            loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=3.0,
                    class_weight=light_class_weight
                    ),
            loss_bbox=dict(
                    type='IoULoss',
                    mode='square',
                    eps=1e-16,
                    reduction='sum',
                    loss_weight=3.0),
            loss_obj=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=3.0),
            loss_l1=dict(
                    type='L1Loss',
                    reduction='sum',
                    loss_weight=1.0),
            loss_sences=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='mean',
                    loss_weight=10.0,
                    class_weight=Sences_class_weight
                    ),
        )
    ],
    # training and testing settings
    train_cfg=dict(
        assigner=dict(type='SimOTAAssigner', center_radius=2.5)),
    test_cfg=dict(
        score_Tsr_thr=0.45, score_ihbc_thr=0.45, nms=dict(type='nms', iou_threshold=0.2))
)

##############################train config #################################
data = dict(samples_per_gpu=60)
max_epochs = 40
runner = dict(type='Vison2dEpochBasedRunner',freeze_model_name = ['ihbc_head'], max_epochs=max_epochs)
# runner = dict(type='Vison2dEpochBasedRunner',freeze_model_name = ['backbone','neck','Tsr_head'], max_epochs=max_epochs)
# runner = dict(type='EpochBasedRunner',max_epochs=max_epochs)
num_last_epochs = 10
evaluation = dict(
    interval=4,
    metric='mAP',
    scale_ranges=[(0, 32), (32, 64), (64, 128), (128, 256), (256, 512),(512, 1240), (0, 1240)], 
    iou_thr=0.7,
    save_path=None,
    save_eval_name=None,
    save_json=True
)

log_config = dict(interval=20)
checkpoint_config = dict(interval=20)  # 保存模型权重的间隔是 1 轮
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
auto_scale_lr = dict(base_batch_size=60)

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
# load_from = '/nas_fsd/wsy_data/cloud_training/dl-framework-2d/train_model/yolo_tsr_ihbc_visionepochbase/latest.pth'
load_from = False
# resume_from = '/root/wsy/dl-framework-2d/work_dirs/element#20230509#ARROW_CTRB_CLEAN_CROP73#Mutil_scale_SGD_change_noauto_scale_lr/epoch_15.pth'
### 模型保存格式：模型名称#数据#改动
# work_dir = '/nas_fsd/wsy_data/code/TSR/dl-framework-2d/comapre_result/TSR1~11_13_remove10_add_8.3w'
# evaluation['save_path'] = work_dir + '/TSR_2022_09_speed_img_qa/'
# evaluation['save_eval_name'] = 'qa_result.txt'

