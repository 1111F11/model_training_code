# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp

from mmcv.utils import TORCH_VERSION, digit_version
from mmcv.runner.dist_utils import master_only
from mmcv.runner.hooks import HOOKS
from mmcv.runner.hooks.logger.base import LoggerHook
from torchvision import transforms, utils
import matplotlib.pyplot as plt
import numpy as np
from functools import partial
@HOOKS.register_module()
class TensorboardFeatLoggerHook(LoggerHook):

    def __init__(self,
                 log_dir=None,
                 interval=10,
                 ignore_last=True,
                 reset_flag=False,
                 by_epoch=True):
        super(TensorboardFeatLoggerHook, self).__init__(interval, ignore_last,
                                                    reset_flag, by_epoch)
        self.log_dir = log_dir

    @master_only
    def before_run(self, runner):
        super(TensorboardFeatLoggerHook, self).before_run(runner)
        if (TORCH_VERSION == 'parrots'
                or digit_version(TORCH_VERSION) < digit_version('1.1')):
            try:
                from tensorboardX import SummaryWriter
            except ImportError:
                raise ImportError('Please install tensorboardX to use '
                                  'TensorboardLoggerHook.')
        else:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                raise ImportError(
                    'Please run "pip install future tensorboard" to install '
                    'the dependencies to use torch.utils.tensorboard '
                    '(applicable to PyTorch 1.1 or higher)')

        if self.log_dir is None:
            self.log_dir = osp.join(runner.work_dir, 'tf_logs')
        self.writer = SummaryWriter(self.log_dir)

    @master_only
    def log(self, runner):

        def viz_input_hook(inst, inp, out):
            if (self.get_iter(runner) % 200) == 0:
                invTrans = transforms.Compose([transforms.Normalize(mean = [ 0., 0., 0. ],
                            std = [ 1/58.395, 1/57.12, 1/57.375 ]),
                            transforms.Normalize(mean = [ -123.675, -116.28, -103.53 ],
                            std = [ 1., 1., 1. ]),
                            ])
                input_img = inp[0].detach().clone()
                input_img = invTrans(input_img)

                grid_img = utils.make_grid(input_img, nrow=1, normalize=True, value_range=(0, 255))
                plt.figure(figsize = (3, 1*out.shape[0]+2))
                plt.imshow(grid_img.detach().permute(1, 2, 0).cpu().numpy()[:, :, :], vmin=0, vmax=255, interpolation='nearest')
                plt.tight_layout()
                plt.axis('off')

                self.writer.add_figure(f"image/input", plt.gcf(), self.get_iter(runner))
        
        def viz_featmap(inst, inp, out):
            if (self.get_iter(runner) % 200) == 0:
                # Args: out：(B,C,H,W)
                grid_img = utils.make_grid(out, nrow=1)
                grid_numpy = grid_img.detach().permute(1, 2, 0).cpu().numpy()

                plt.figure(figsize = (3, 1*out.shape[0]+2))

                averaged_attention = np.median(grid_numpy, keepdims=True, axis=2)
                averaged_attention = np.repeat(averaged_attention, 3, axis=2)
                averaged_attention = np.clip(averaged_attention, 0, 1)
                plt.imshow(averaged_attention, vmin=0, vmax=1, cmap="jet", interpolation='nearest')

                plt.tight_layout()
                plt.axis('off')

                self.writer.add_figure(f"bev_feat/{repr(inst)}", plt.gcf(), self.get_iter(runner))

        def viz_activation_hook(inst, inp, out, level):

            if (self.get_iter(runner) % 200) == 0:
                out_ = out.detach()
                grid_img = utils.make_grid(out_, nrow=1)
                # grid_img = clip_sigmoid(grid_img) # heatmap from (-,+) to (0,1)
                grid_numpy = grid_img.permute(1, 2, 0).cpu().numpy()

                plt.figure(figsize = (3, 1*out.shape[0]+2))
                
                averaged_attention = np.median(grid_numpy, keepdims=True, axis=2)
                averaged_attention = np.repeat(averaged_attention, 3, axis=2)
                plt.imshow(averaged_attention, vmin=0, vmax=1, cmap="jet", interpolation='nearest')

                plt.tight_layout()
                plt.axis('off')

                self.writer.add_figure(f"heatmap/pred/{level}", plt.gcf(), self.get_iter(runner))

        vis_feats = runner.outputs.get('vis_feats')
        vis_feats['bev_feat'].register_forward_hook(viz_featmap)
        for i, layer in enumerate(vis_feats['head']):
                layer.heatmap.register_forward_hook(partial(viz_activation_hook, level=i))
        # runner.outputs.get('pts_bbox_head').register_forward_hook(viz_featmap)
        
        tags = self.get_loggable_tags(runner, allow_text=True)
        for tag, val in tags.items():
            if isinstance(val, str):
                self.writer.add_text(tag, val, self.get_iter(runner))
            else:
                self.writer.add_scalar(tag, val, self.get_iter(runner))

    @master_only
    def after_run(self, runner):
        self.writer.close()
