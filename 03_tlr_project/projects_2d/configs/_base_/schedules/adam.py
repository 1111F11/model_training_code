# optimizer
optimizer = dict(type='Adam', lr=2.5e-4)
optimizer_config = dict(grad_clip=None)
lr_config = dict(policy='step', warmup=None, step=[50])
# evaluation = dict(interval=2)
runner = dict(type='EpochBasedRunner')