import os
import matplotlib.pyplot as plt
from mmcv.runner import load_checkpoint
from mmdet.core import get_classes
from mmdet.models import build_detector
import warnings
from pathlib import Path
import mmcv
import numpy as np

def init_detector(config, checkpoint=None, device='cuda:0', cfg_options=None):
    if isinstance(config, (str, Path)):
        config = mmcv.Config.fromfile(config)
    elif not isinstance(config, mmcv.Config):
        raise TypeError('config must be a filename or Config object, '
                        f'but got {type(config)}')
    if cfg_options is not None:
        config.merge_from_dict(cfg_options)
    if 'pretrained' in config.model:
        config.model.pretrained = None
    if hasattr(config, 'plugin'):
        if config.plugin:
            import importlib
            if hasattr(config, 'plugin_dir'):
                plugin_dir = config.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                import sys
                cur_dir = os.getcwd()
                sys.path.append(cur_dir)
                plg_lib = importlib.import_module(_module_path)
                # plg_lib = importlib.import_module('projects.mmdet3d_plugin')
                #plg_lib = importlib.import_module('.mmdet3d_plugin', package = 'projects')
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(config.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)    
    elif 'init_cfg' in config.model.backbone:
        config.model.backbone.init_cfg = None
    config.model.train_cfg = None
    model = build_detector(config.model, test_cfg=config.get('test_cfg'))
    if checkpoint is not None:
        checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
        if 'CLASSES' in checkpoint.get('meta', {}):
            model.CLASSES = checkpoint['meta']['CLASSES']
        else:
            warnings.simplefilter('once')
            warnings.warn('Class names are not saved in the checkpoint\'s '
                          'meta data, use COCO classes by default.')
            model.CLASSES = get_classes('coco')
    model.cfg = config  # save the config in the model for convenience
    model.to(device)
    model.eval()
    if device == 'npu':
        from mmcv.device.npu import NPUDataParallel
        model = NPUDataParallel(model)
        model.cfg = config
    return model

def visualize_weights(model, save_path):
    # Initialize lists to store weights and their names
    weights = []
    weight_names = []

    # Extract weights from PyTorch model
    for name, param in model.named_parameters():
        if 'weight' in name:
            weight_array = param.data.cpu().numpy().flatten()
            weights.append(weight_array)
            weight_names.append(name)
    print(weight_names)
   

# Example usage:
# 1. Load your PyTorch model
config_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/Hozon_tlr_mutilhead_sequence.py"
checkpoint_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/train_model/tlr_sequence_base_1.26/epoch_50.pth"
model = init_detector(config_path, checkpoint_path, device='cuda')

# 2. Specify the path to save the weight distribution images
save_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_weight_vis/simplifytlrsequence'
os.makedirs(save_path, exist_ok=True)

# 3. Call the function to visualize weights
visualize_weights(model, save_path)
