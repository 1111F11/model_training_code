from mmcv.runner import (DistSamplerSeedHook, EpochBasedRunner,
                         Fp16OptimizerHook, OptimizerHook, build_optimizer,
                         build_runner, get_dist_info)
from mmcv.runner.hooks import HOOKS, Hook
from torch.nn.utils import clip_grad
import torch
import numpy as np
import sys

@HOOKS.register_module()
class vision2dmutiltaskoptimizer(OptimizerHook):
    def __init__(self, grad_clip=None, detect_anomalous_params=False, **kwargs):
        super().__init__()
        self.grad_clip = grad_clip
        self.detect_anomalous_params = detect_anomalous_params
        self.init_iter_num = kwargs['init_iter_num']
        self.task_loss_name = kwargs['task_loss_name']
        self.alpha = kwargs['alpha']
        self.initial_task_loss = None
        self.n_tasks = len(self.task_loss_name)
        self.grad_loss_record = kwargs['grad_loss_record']

    def compute_grad_l2_norm(self, layers, loss):
        G_layer = []
        for layer in layers:
            G_layer.extend(torch.autograd.grad(loss, layer.parameters(), retain_graph=True, create_graph=True))
        G_norm = torch.cat([torch.norm(g[0], 2).unsqueeze(0) for g in G_layer]).sum()        
        return G_norm

    def clip_grads(self, params):
        params = list(
            filter(lambda p: p.requires_grad and p.grad is not None, params))
        if len(params) > 0:
            return clip_grad.clip_grad_norm_(params, **self.grad_clip)

    def after_train_iter(self, runner):
        # praper grad normal loss info
        task_losses = runner.outputs['mutil_losses']['task_losses']
        total_loss = runner.outputs['mutil_losses']['total_loss']

        if runner._inner_iter % self.init_iter_num == 0:
            self.initial_task_loss = task_losses.data

        # clear the gradients
        runner.optimizer.zero_grad()

        # do the backward pass to compute the gradients for the whole set of weights
        # This is equivalent to compute each \nabla_W L_i(t)
        total_loss.backward(retain_graph=True)

        # set the gradients of w_i(t) to zero because these gradients have to be updated using the GradNorm loss    
        runner.model.module.mutil_loss_weights.grad.data = runner.model.module.mutil_loss_weights.grad.data * 0.0
        norms = []

        # grad norm
        share_weight = runner.model.module.get_last_shared_layer()
        for i in range(len(task_losses)):
            # get the gradient of this task loss with respect to the shared parameters
            gygw = self.compute_grad_l2_norm(share_weight, task_losses[i])
            # compute the norm
            norms.append(torch.norm(torch.mul(runner.model.module.mutil_loss_weights[i], gygw)))
        norms = torch.stack(norms)
        loss_ratio = task_losses / self.initial_task_loss
        inverse_train_rate = loss_ratio / torch.mean(loss_ratio)

        mean_norm = torch.mean(norms)
        constant_term = (mean_norm * (inverse_train_rate ** self.alpha)).detach()
        grad_norm_loss = torch.sum(torch.abs(norms - constant_term))
        runner.model.module.mutil_loss_weights.grad = torch.autograd.grad(grad_norm_loss, runner.model.module.mutil_loss_weights)[0]
        runner.optimizer.step()

        # renormalize
        if runner._inner_iter % self.init_iter_num == 0 and runner._inner_iter != 0:
            normalize_coeff = self.n_tasks / torch.sum(runner.model.module.mutil_loss_weights.data, dim=0)
            runner.model.module.mutil_loss_weights.data = runner.model.module.mutil_loss_weights.data * normalize_coeff
        
        # record
        if runner._inner_iter % 500 == 0 and runner._inner_iter !=0 and self.grad_loss_record:
            savedStdout = sys.stdout  #保存标准输出流
            f = open(self.grad_loss_record, "a+")
            sys.stdout=f
            total_task_losses_record = np.round(total_loss.data.cpu().numpy(), decimals=5)
            task_losses_record = np.round(task_losses.data.cpu().numpy(), decimals=5)
            loss_ratio_record =  np.round(loss_ratio.data.cpu().numpy(), decimals=5)
            weights_record = np.round(runner.model.module.mutil_loss_weights.data.cpu().numpy(), decimals=5)
            grad_record = np.round(norms.detach().cpu().numpy(), decimals=5)
            grad_norm_loss_record = np.round(grad_norm_loss.data.cpu().numpy(), decimals=5)
            print('epoch:{} iter:{}/{}: loss_ratio={}, mutil_loss_weights={}, task_loss={}, total_loss={}, grad_norm={}, grad_norm_loss={}'.format(
                runner._epoch, runner._inner_iter % self.init_iter_num , self.init_iter_num, loss_ratio_record, weights_record, task_losses_record, total_task_losses_record, \
                grad_record, grad_norm_loss_record))              
            sys.stdout = savedStdout  #恢复标准输出流
            print('epoch:{} iter:{}/{}: loss_ratio={}, mutil_loss_weights={}, task_loss={}, total_loss={}, grad_norm={}, grad_norm_loss={}'.format(
                runner._epoch, runner._inner_iter % self.init_iter_num , self.init_iter_num, loss_ratio_record, weights_record, task_losses_record, total_task_losses_record, \
                grad_record, grad_norm_loss_record))                  

    def detect_anomalous_parameters(self, loss, runner):
        logger = runner.logger
        parameters_in_graph = set()
        visited = set()

        def traverse(grad_fn):
            if grad_fn is None:
                return
            if grad_fn not in visited:
                visited.add(grad_fn)
                if hasattr(grad_fn, 'variable'):
                    parameters_in_graph.add(grad_fn.variable)
                parents = grad_fn.next_functions
                if parents is not None:
                    for parent in parents:
                        grad_fn = parent[0]
                        traverse(grad_fn)

        traverse(loss.grad_fn)
        for n, p in runner.model.named_parameters():
            if p not in parameters_in_graph and p.requires_grad:
                logger.log(
                    level=logging.ERROR,
                    msg=f'{n} with shape {p.size()} is not '
                    f'in the computational graph \n')