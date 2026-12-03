from mmengine.optim import (OptimWrapper, OptimWrapperDict, _ParamScheduler,
                            build_optim_wrapper)
from mmengine.registry import (DATA_SAMPLERS, DATASETS, EVALUATOR, FUNCTIONS,
                               HOOKS, LOG_PROCESSORS, LOOPS, MODEL_WRAPPERS,
                               MODELS, OPTIM_WRAPPERS, PARAM_SCHEDULERS,
                               RUNNERS, VISUALIZERS, DefaultScope)
import torch.nn as nn
import matplotlib.pyplot as plt

class ExampleModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(4, 2, kernel_size=1)
        self.bn = nn.BatchNorm2d(2)

    def forward(self, x):
        return x

model = ExampleModel()

optim_wrapper_cfg = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.004, weight_decay=1e-08),
    clip_grad=None)

param_scheduler_cfg = dict(
        type='CosineAnnealingLR',
        T_max=150,
        eta_min=1e-03,
        by_epoch=True,
        begin=50,
        end=200)

optim_wrapper = build_optim_wrapper(model, optim_wrapper_cfg)

epochs = 200

param_scheduler = PARAM_SCHEDULERS.build(
                        param_scheduler_cfg,
                        default_args=dict(
                        optimizer=optim_wrapper,
                        epoch_length=epochs))

x = []
lrs = []
for i in range(epochs):
    optim_wrapper.step()
    param_scheduler.step()
    lr = param_scheduler.optimizer.get_lr()['lr'][0]
    x.append(i)
    lrs.append(lr)

plt.plot(x, lrs)
plt.savefig("tmp.png")