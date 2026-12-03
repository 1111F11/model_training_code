_base_ = [
    '../_base_/datasets/hozon/hozon_e2e_tlr.py',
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
            type='E2ELightFormerHead',
            down_conv_channles = [512,256],
            decoder_mlp_channles = [256,1024],
            remove_mutl_face = True,
            num_classes = [2, 2],
            E2eEncoder = dict(
                type='E2eTlrEncoder',
                num_query = 1,
                embed_dim = 256,
                num_heads = 8,
                temporal_atten_config = dict(type = 'TemporalAttention'),
                # temporal_atten_config = dict(type = 'CGRUCellLinear'), 
                # spatial_atten_config = dict(type = 'sca', num_sam_pts = 8, num_levels = 1),
                spatial_atten_config = dict(type ='tca', win_h_num = 3, win_w_num = 13, topk = 8), 
            ),
            loss_cls_st=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    reduction='mean',
                    loss_weight=1.0),
            loss_cls_lf=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    reduction='mean',
                    loss_weight=1.0),
            task_name = 'e2etlr',
        ),
    ],
    pretrained_model_path = './predtrained/epoch_20.pth'
)

##############################train config #################################
data = dict(samples_per_gpu=26)
max_epochs = 80
runner = dict(type='Vison2dEpochBasedRunner',max_epochs=max_epochs)
log_config = dict(interval=5)
checkpoint_config = dict(interval=10)  # 保存模型权重的间隔是 1 轮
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
    weight_decay=0.5, # 模型权重衰减比例，用L2正则化，缓解模型过拟合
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

interval = 10
evaluation = dict(
    interval=interval,  # 训练时，用于多少个epoch评测一次
    metric='e2etlr',   # 评测指标
    save_test_path = None,  # 在推理结果时，设置推理结果保存的路径
    save_test_name = None, # 在推理时，设置推理结果报错的文件名字
    train_records = None # 在训练过程中，用于记录训练时的评测结果[路径，多少epoch评测一次]
)
resume_from = None
work_dir = './train_model/tlr_base_tca_v2/'
# evaluation['save_test_path'] = work_dir + '/evalute_metrics/' 
# evaluation['save_test_name'] = 'sca_epoch20.json'
evaluation['train_records'] = [work_dir + '/train_tlr_base_tca_v2_records.json', interval]

