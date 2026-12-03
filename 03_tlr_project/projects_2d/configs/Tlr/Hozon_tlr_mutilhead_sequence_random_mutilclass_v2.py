_base_ = [
    '../_base_/datasets/hozon/Hozon_tlr_mutil_head_sequence_random_class_v2.py',
    '../_base_/default_runtime.py']

##################################### model #############################

# model settings
norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='TlrMutilHeadSequenceRandomMutilClassv2',
    backbone=dict(
        type='HonZonVisionResNet',
        depth=14,
        num_stages=3,
        out_indices=(1, 2),
        dilations=(1, 1, 1),
        strides=(1, 2, 2),
        drop_ratios=None,
        drop_blocksize=3,
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True
        ),
    neck=dict(
        type='ElementBasePAFPN',
        in_channels=[128, 256],
        out_channels=256,
        num_csp_blocks=1),
    task_heads=[
        dict(
            type='Hozontlrhead2dmutilclassv1',
            num_classes=4,
            in_channels=256,
            feat_channels=256,
            strides=[8, 16],
            stacked_convs = 1,
            loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0),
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
            loss_shape=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0
                    ),
            loss_color=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0
                    ),
            task_name='tlr2d',
            task_flag=0),
        dict(
            type='Hozontlrheade2e2drandomv1',
            down_conv_channles = [256,512,256],
            decoder_mlp_channles = [256,1024],
            remove_mutl_face = True,
            num_classes = [2, 4, 4, 4, 5], # 大类，掉头，左转，直行，右转
            # num_classes = [2, 3, 3, 3], # 大类，掉头，左转，直行
            E2eEncoder = dict(
                type='E2eTlrEncoderRestraint',
                num_query = 2,
                embed_dim = 256,
                num_heads = 8,
                temporal_atten_config = dict(type = 'TemporalAttention'),
                spatial_atten_config = dict(type ='tcav1', win_h_num = 5, win_w_num = 15, topk = 15), 
            ),
            loss_cls_bc=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                reduction='sum',
                loss_weight=10.0),
            loss_cls_ta=dict(
                type='FocalLoss',
                use_sigmoid=True,
                reduction='sum',
                gamma=2.0,
                alpha=0.25,
                loss_weight=10.0),
            loss_cls_lf=dict(
                type='FocalLoss',
                use_sigmoid=True,
                reduction='sum',
                gamma=2.0,
                alpha=0.25,
                loss_weight=10.0),
            loss_cls_st=dict(
                type='FocalLoss',
                use_sigmoid=True,
                reduction='sum',
                gamma=2.0,
                alpha=0.25,
                loss_weight=10.0),
            loss_cls_ri=dict(
                type='FocalLoss',
                use_sigmoid=True,
                reduction='sum',
                gamma=2.0,
                alpha=0.25,
                loss_weight=10.0),
            use_focal_loss = True,
            label_smoothing_value = False, # False
            task_name = 'e2etlr',
            task_flag=1,
            loss_compute_index = [3, 1, 0.95],  # 计算loss的起始帧，间隔几帧, 间隔比例
            # 2d
            shape_color_flag=False,
            num_classes_2d=4,
            in_channels=256,
            feat_channels=256,
            strides=[16],
            stacked_convs = 1,
            loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=1.0),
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
            loss_shape=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0
                    ),
            loss_color=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=True,
                    reduction='sum',
                    loss_weight=2.0
                    ),
        )
    ],
     # training and testing settings
    train_cfg=dict(
        assigner=dict(type='SimOTAAssigner', center_radius=2.5)),
    test_cfg=dict(
        score_tlr_thr=0.45, nms=dict(type='nms', iou_threshold=0.65)),
    # pretrained_model_path = './predtrained/epoch_20.pth'
    # pretrained_model_path = './predtrained/2dtlr_12_05_epoch_24.pth',
    # pretrained_model_path = None,
    pretrained_model_path = './train_model/tlr_sequence_e2emutilclass_7.12/epoch_20.pth',
    pretrained_model_type = ['backbone', 'neck', 'task_heads.0', 'task_heads.1'],
    share_weight_flag = False,
    utils_checkpoint = False,
    eval_index = [3, 1, 1],
    single_frame_eval = False,
    shape_color_flag = False
)

##############################train config #################################
data = dict(samples_per_gpu=5)
max_epochs = 50
runner = dict(type='Vison2dEpochBasedRunner',max_epochs=max_epochs)
log_config = dict(interval=20)
checkpoint_config = dict(interval=3)  # 保存模型权重的间隔是 1 轮
# base_batch_size = (8 GPUs) x (8 samples per GPU)
# auto_scale_lr = dict(base_batch_size=base_batch_size)


optimizer = dict(
    type='AdamW',
    lr=0.0001,
    weight_decay=0.05,
   )

# optimizer_config = dict(grad_clip=dict(max_norm = 0.1, norm_type=2))
optimizer_config = dict(grad_clip=None)
# optimizer_config = {'grad_clip': None, 'type': 'vision2dmutiltaskoptimizer', 'init_iter_num': 5000, 'task_loss_name': ['tlr2d', 'e2etlr'],\
#                      'alpha':0.12, 'grad_loss_record':None }
lr_decay_step = 3
step_value = list(range(lr_decay_step, max_epochs, lr_decay_step))

# learning policy
lr_config = dict(
    policy='step',
    gamma=0.5, # 学习率衰减比例为0.1
    by_epoch=True,
    step=step_value, # 每5epoch进行学习率衰减
    warmup='linear',
    warmup_by_epoch=True, # 按照poech进行warm
    warmup_ratio=1e-6, # 全局学习率乘以warmup_ratio为warm的出事学习率
    warmup_iters=1) # 使用2个epoch迭代到 全局学习率
auto_scale_lr = dict(base_batch_size=20)


###################################### default_runtime #######################################
find_unused_parameters=True
plugin=True
plugin_dir='projects_2d/mmdet2d_plugin/'
log_level = 'INFO'
workflow = [('train', 1)]
dist_params = dict(backend='nccl')
# load_from = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/Tlr_Sequence/train_model/tlr_sequence_e2emutilclass_5.31/epoch_50.pth'
load_from = None

interval = 50
evaluation = dict(
    interval=interval,  # 训练时，用于多少个epoch评测一次
    metrice2etlr=dict(save_test_path=None, save_test_name=None),  # 评测指标
    metrictlr2d=dict(scale_ranges=[(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1240), (0, 1240)],
                    iou_thr=0.7, save_test_path=None, save_test_name=None, save_model_pred_result=None, crop_sizes = [[0, 960, 480, 3360], [360, 1000, 960, 2880]])
)
resume_from = None
# resume_from = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/Tlr_Sequence/train_model/tlr_sequence_e2emutilclass_5.24/latest.pth'
# resume_from = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/Tlr_Sequence/train_model/tlr_sequence_e2emutilclass_6.3/latest.pth'
work_dir = './train_model/e2e_add_2d_info_9.30'
# work_dir = './train_model/tlr_sequence_e2emutilclass_5.24'
# e2etlr records
# evaluation['metrice2etlr']['save_test_path'] = work_dir + '/evalute_metrics/' # 用于test时进行评测
# evaluation['metrice2etlr']['save_test_name'] = 'e2e_tlr.json' # 用于test时进行评测
evaluation['metrice2etlr']['threshold'] = 0.85 # 用于test时进行评测
evaluation['train_records'] = [work_dir + '/train_record_tlr.json', interval] # 用于训练时进行评测
