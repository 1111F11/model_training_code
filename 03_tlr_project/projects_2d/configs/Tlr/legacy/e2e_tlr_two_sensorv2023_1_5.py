_base_ = [
    '../_base_/datasets/hozon/hozon_e2e_tlr_two_sensorv2023.1.5base.py',
    '../_base_/default_runtime.py']

##################################### model #############################

# model settings
norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='E2ELightFormer',
    backbone=dict(
        type='HonZonVisionResNet',
        depth=18,
        num_stages=4,
        out_indices=(1, 2, 3),
        dilations=(1, 1, 1, 1),
        strides=(1, 2, 2, 2),
        drop_ratios=None,
        drop_blocksize=3,
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True
        ),
    task_heads=[
        dict(
            type='E2ELightFormerHeadv2',
            down_conv_channles = [512, 1024, 256],
            decoder_mlp_channles = [256,1024],
            remove_mutl_face = True,
            # num_classes = [2, 3, 3, 3, 3], # 大类，掉头，左转，直行，右转
            num_classes = [2, 3, 3, 3], # 大类，掉头，左转，直行
            E2eEncoder = dict(
                type='E2eTlrEncoder',
                num_query = 2,
                embed_dim = 256,
                num_heads = 8,
                temporal_atten_config = dict(type = 'TemporalAttention'),
                # temporal_atten_config = dict(type = 'CGRUCellLinear'), 
                # spatial_atten_config = dict(type = 'sca', num_sam_pts = 8, num_levels = 1),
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
            # loss_cls_bc=dict(
            #         type='CrossEntropyLoss',
            #         use_sigmoid=False,
            #         reduction='sum',
            #         loss_weight=1.0),
            # loss_cls_ta=dict(
            #         type='CrossEntropyLoss',
            #         use_sigmoid=False,
            #         reduction='sum',
            #         loss_weight=1.0),
            # loss_cls_lf=dict(
            #         type='CrossEntropyLoss',
            #         use_sigmoid=False,
            #         reduction='sum',
            #         loss_weight=1.0),
            # loss_cls_st=dict(
            #         type='CrossEntropyLoss',
            #         use_sigmoid=False,
            #         reduction='sum',
            #         loss_weight=1.0),
            use_focal_loss = True,
            # label_smoothing_value = False, # False
            # label_smoothing_value = False, # False
            label_smoothing_value = False, # False
            # loss_cls_ri=dict(
            #         type='CrossEntropyLoss',
            #         use_sigmoid=False,
            #         reduction='mean',
            #         loss_weight=1.0),
            task_name = 'e2etlr',
        ),
    ],
    # pretrained_model_path = './predtrained/resnet18.pth'
    # pretrained_model_path = './predtrained/epoch_20.pth'
    pretrained_model_path = './predtrained/2dtlr_12_05_epoch_24.pth'
)

##############################train config #################################
data = dict(samples_per_gpu=10)
max_epochs = 30
runner = dict(type='Vison2dEpochBasedRunner',max_epochs=max_epochs)
log_config = dict(interval=10)
checkpoint_config = dict(interval=5)  # 保存模型权重的间隔是 1 轮
# base_batch_size = (8 GPUs) x (8 samples per GPU)
# auto_scale_lr = dict(base_batch_size=base_batch_size)


##################################### optimizer ##########################
#SGD
# optimizer = dict(
#     type='SGD',
#     lr=0.0005,
#     momentum=0.9,
#     weight_decay=5e-4,
#     nesterov=True,
#     paramwise_cfg=dict(norm_decay_mult=0., bias_decay_mult=0.))
# optimizer_config = dict(grad_clip=None)
# lr_config = dict(policy='CosineAnnealing',
#                  warmup='linear',
#                  warmup_iters=500,
#                  warmup_ratio=0.1, 
#                  min_lr=1e-5,
#                  by_epoch=True)

optimizer = dict(
    type='AdamW',
    lr=1e-4,
    weight_decay=0.05,
   )

# optimizer_config = dict(grad_clip=dict(max_norm = 0.1, norm_type=2))
optimizer_config = dict(grad_clip=None)
lr_decay_step = 5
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
    warmup_iters=2) # 使用2个epoch迭代到 全局学习率
auto_scale_lr = dict(base_batch_size=20)


###################################### default_runtime #######################################
find_unused_parameters=True
plugin=True
plugin_dir='projects_2d/mmdet2d_plugin/'
log_level = 'INFO'
workflow = [('train', 1)]
dist_params = dict(backend='nccl')
load_from = False

interval = 30
# evaluation = dict(
#     interval=interval,  # 训练时，用于多少个epoch评测一次
#     metric='e2etlr',   # 评测指标
#     save_test_path = None,  # 在推理结果时，设置推理结果保存的路径
#     save_test_name = None, # 在推理时，设置推理结果报错的文件名字
#     train_records = None # 在训练过程中，用于记录训练时的评测结果[路径，多少epoch评测一次]
# )

evaluation = dict(
    interval=interval,  # 训练时，用于多少个epoch评测一次
    metrice2etlr=dict(save_test_path=None, save_test_name=None),  # 评测指标
    metrictlr2d=dict(scale_ranges=[(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1240), (0, 1240)],
                    iou_thr=0.7, save_test_path=None, save_test_name=None, save_model_pred_result=None)
)
resume_from = '/root/Tlr_Sequence/train_model/e2e_tlr_2023_1.5_base/epoch_10.pth'
# resume_from = None
work_dir = './train_model/e2e_tlr_2023_1.5_base/'

# e2etlr records
evaluation['metrice2etlr']['save_test_path'] = work_dir + '/evalute_metrics/' # 用于test时进行评测
evaluation['metrice2etlr']['save_test_name'] = 'e2e_tlr.json' # 用于test时进行评测
# evaluation['train_records'] = [work_dir + '/train_record_e2e_tlr.json', interval] # 用于训练时进行评测

# tlr2d records
evaluation['metrictlr2d']['save_test_path'] = work_dir + '/evalute_metrics/'  # 用于test时进行评测
# evaluation['metrictlr2d']['save_test_name'] = 'tlr_2d.json' # 用于test时进行评测
# evaluation['metrictlr2d']['save_model_pred_result'] = work_dir + '/evalute_metrics/'  + 'model_pred_result' # 用于test时进行评测
evaluation['train_records'] = [work_dir + '/train_record_tlr_2d.json', interval]  # 用于训练时进行评测
