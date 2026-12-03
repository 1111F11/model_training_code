from mmcv.parallel import is_module_wrapper
from mmcv.runner.hooks import HOOKS, Hook

@HOOKS.register_module()
class YOLOXBoxLossSwitchHook(Hook):
    """Switch the box regression loss  of YOLOX during training.

    This hook switches to use L1 loss in bbox_head.

    Args:
        num_last_epochs (int): The number of latter epochs in the end of the
            training to switch to L1 loss.
            Default: 15.
    """
    
    def __init__(self, num_last_epochs):
        self.num_last_epochs = num_last_epochs
    
    def before_train_epoch(self, runner):
        """
        switches to use L1 loss
        """
        epoch = runner.epoch
        model = runner.model
        if is_module_wrapper(model):
            model = model.module
        if (epoch + 1) == runner.max_epochs - self.num_last_epochs:
            runner.logger.info('Add additional L1 loss now!')
            for task_idx in range(len(model.task_heads)):
                model.task_heads[task_idx].use_l1 = True
