from mmcv.runner.epoch_based_runner import EpochBasedRunner
import time
from mmcv.runner import RUNNERS
import warnings
import mmcv
import numpy as np


@RUNNERS.register_module()
class Vison2dEpochBasedRunner(EpochBasedRunner):
    def __init__(self, freeze_model_name = None, *args, **kwargs):
        warnings.warn(
            'Runner was deprecated, please use EpochBasedRunner instead',
            DeprecationWarning)
        super().__init__(*args, **kwargs)
        # freeze_model_name = kwargs.get('freeze_model_name',None)
        self.freeze_model_name = freeze_model_name
    
    def run_iter(self, data_batch, train_mode, **kwargs):
        if self.batch_processor is not None:
            outputs = self.batch_processor(
                self.model, data_batch, train_mode=train_mode, **kwargs)
        elif train_mode:
            outputs = self.model.train_step(data_batch, self.optimizer,
                                            **kwargs)
        else:
            outputs = self.model.val_step(data_batch, self.optimizer, **kwargs)
        if not isinstance(outputs, dict):
            raise TypeError('"batch_processor()" or "model.train_step()"'
                            'and "model.val_step()" must return a dict')
        if 'log_vars' in outputs:
            self.log_buffer.update(outputs['log_vars'], outputs['num_samples'])
        self.outputs = outputs

    def freeze(self,):
        for model_name,module in self.model.module.named_children():
            if model_name == 'backbone' and model_name in self.freeze_model_name:
                module.eval()
                for children_name,param in module.named_parameters():
                    param.requires_grad = False
            if model_name == 'neck' and  model_name in self.freeze_model_name:
                module.eval()
                for children_name,param in module.named_parameters():
                    param.requires_grad = False         
            if model_name == 'task_heads':
                if 'Tsr_head' in self.freeze_model_name:
                    for head_name,head_module in module[0].named_children():
                        head_module.eval()  # 冻结 BatchNorm 层的统计参数
                        for children_name,param in head_module.named_parameters():
                            param.requires_grad = False  
                if 'Ihbc_head' in self.freeze_model_name:
                    for head_name,head_module in module[1].named_children():
                        head_module.eval()  # 冻结 BatchNorm 层的统计参数
                        for children_name,param in head_module.named_parameters():
                            param.requires_grad = False  
        
    def train(self, data_loader, **kwargs):
        self.model.train()
        self.mode = 'train'
        # self.freeze()
        self.data_loader = data_loader
        self._max_iters = self._max_epochs * len(self.data_loader)
        self.call_hook('before_train_epoch')
        print("*************运行 Vison2dEpochBasedRunner********************")
        time.sleep(2)  # Prevent possible deadlock during epoch transition
        for i, data_batch in enumerate(self.data_loader):
            self.data_batch = data_batch
            self._inner_iter = i
            self.call_hook('before_train_iter')
            self.run_iter(data_batch, train_mode=True, **kwargs)

            self.call_hook('after_train_iter')
            del self.data_batch
            self._iter += 1

        self.call_hook('after_train_epoch')
        self._epoch += 1
        

    def run(self, data_loaders, workflow, max_epochs=None, **kwargs):
            """Start running.

            Args:
                data_loaders (list[:obj:`DataLoader`]): Dataloaders for training
                    and validation.
                workflow (list[tuple]): A list of (phase, epochs) to specify the
                    running order and epochs. E.g, [('train', 2), ('val', 1)] means
                    running 2 epochs for training and 1 epoch for validation,
                    iteratively.
            """
            assert isinstance(data_loaders, list)
            assert mmcv.is_list_of(workflow, tuple)
            assert len(data_loaders) == len(workflow)
            if max_epochs is not None:
                warnings.warn(
                    'setting max_epochs in run is deprecated, '
                    'please set max_epochs in runner_config', DeprecationWarning)
                self._max_epochs = max_epochs

            assert self._max_epochs is not None, (
                'max_epochs must be specified during instantiation')

            for i, flow in enumerate(workflow):
                mode, epochs = flow
                if mode == 'train':
                    self._max_iters = self._max_epochs * len(data_loaders[i])
                    break

            work_dir = self.work_dir if self.work_dir is not None else 'NONE'
            # self.logger.info('Start running, host: %s, work_dir: %s',
            #                 self.get_host_info(), work_dir)
            self.logger.info('Hooks will be executed in the following order:\n%s',
                            self.get_hook_info())
            self.logger.info('workflow: %s, max: %d epochs', workflow,
                            self._max_epochs)
            self.call_hook('before_run')

            while self.epoch < self._max_epochs:
                for i, flow in enumerate(workflow):
                    mode, epochs = flow                    
                    if isinstance(mode, str):  # self.train()
                        if not hasattr(self, mode):
                            raise ValueError(
                                f'runner has no method named "{mode}" to run an '
                                'epoch')
                        epoch_runner = getattr(self, mode)
                    else:
                        raise TypeError(
                            'mode in workflow must be a str, but got {}'.format(
                                type(mode)))

                    for _ in range(epochs):
                        if mode == 'train' and self.epoch >= self._max_epochs:
                            break 
                        epoch_runner(data_loaders[i], **kwargs)

            time.sleep(1)  # wait for some hooks like loggers to finish
            self.call_hook('after_run')