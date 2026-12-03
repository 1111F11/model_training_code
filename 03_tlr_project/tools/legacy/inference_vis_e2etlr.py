import argparse
import os
import cv2
import numpy as np
import mmcv
import json
import math
from tqdm import tqdm
import datetime
# from mmdet.apis import  inference_detector
# from mmdet.apis import init_detector, inference_detector

from random import shuffle

import torch
from mmcv.ops import RoIPool
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

from mmdet.core import get_classes
from mmdet.datasets import replace_ImageToTensor
from mmdet.datasets.pipelines import Compose
from mmdet.models import build_detector
import warnings
from pathlib import Path
from e2e_tlr_map import *

def init_detector(config, checkpoint=None, device='cuda:0', cfg_options=None):
    """Initialize a detector from config file.

    Args:
        config (str, :obj:`Path`, or :obj:`mmcv.Config`): Config file path,
            :obj:`Path`, or the config object.
        checkpoint (str, optional): Checkpoint path. If left as None, the model
            will not load any weights.
        cfg_options (dict): Options to override some settings in the used
            config.

    Returns:
        nn.Module: The constructed detector.
    """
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


def inference_detector(model, imgs, img_name):

    imgs = [imgs]
    is_batch = False

    cfg = model.cfg
    device = next(model.parameters()).device  # model device
    test_pipeline = Compose(cfg.test_pipeline)

    datas = []
    for img in imgs:
        # prepare data
        img_info = {}
        img_info['seqimgs'] = img
        img_info['seqimgsname'] = img_name
        data = dict(img_info=img_info, ann_info = [])
        # build the data pipeline
        data = test_pipeline(data)
        datas.append(data)
 
    
    data = collate(datas, samples_per_gpu=len(imgs))
    # just get the actual data from DataContainer
    data['img_metas'] = data['img_metas']
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        data = scatter(data, [device])[0]
    else:
        for m in model.modules():
            assert not isinstance(
                m, RoIPool
            ), 'CPU inference with RoIPool is not supported currently.'

    # forward the model
    with torch.no_grad():
        results = model(return_loss=False, rescale=True, crop_offset=True, **data)

    if not is_batch:
        return results[0]
    else:
        return results
    

def get_timestr():
    cur_time = datetime.datetime.now()
    cur_time_str = '{}-{}-{}-{}-{}'.format(cur_time.year, 
        cur_time.month, cur_time.day, cur_time.hour, cur_time.minute)
    return cur_time_str

color_map_e2etlr = {
    'e2etlr': (255, 0, 0)
}

def show_e2etlr_result(e2etlr_results, show_image, img_name, save_path):
    H, W, C = show_image.shape
    
    print('img_name:', img_name, 'pred_result:', e2etlr_results[0], e2etlr_results[1]  )
    st_max_scores, st_labels = torch.max(e2etlr_results[0], 1)
    lf_max_scores, lf_labels = torch.max(e2etlr_results[1], 1)
    # print("pred_result", st_max_scores, lf_max_scores)
    st_max_scores = st_max_scores.cpu().numpy()
    lf_max_scores = lf_max_scores.cpu().numpy()
    st_pred_name = st_map[st_labels]
    lf_pred_name = lf_map[lf_labels]
    pred_info = 'st_pred_name: ' + st_pred_name +  " " + str(st_max_scores)
    cv2.putText(show_image, pred_info, (500, int(H//4)), cv2.FONT_HERSHEY_SIMPLEX, 4, color_map_e2etlr['e2etlr'], 3)
    pred_info = 'lf_pred_name: ' +lf_pred_name + "  " + str(lf_max_scores)
    cv2.putText(show_image, pred_info, (500, int(H//4*1.5)), cv2.FONT_HERSHEY_SIMPLEX, 4, color_map_e2etlr['e2etlr'], 3)
    
    point_front = [(0,0), (1920,640)]
    cv2.rectangle(show_image, tuple(point_front[0]), tuple(point_front[1]), (0, 0, 0), thickness = 2)    
    point_fish_front = [(0, H//2), (1920, H//2 + 640)]
    cv2.rectangle(show_image, tuple(point_fish_front[0]), tuple(point_fish_front[1]),  (0, 0, 0), thickness = 2)    

    cv2.imwrite(save_path +'.jpg', show_image)


def inference_frame(seqimgs, model, img_name, save_path):
    results = inference_detector(model, seqimgs, img_name)
    img_path = seqimgs[-1]
    img1 = cv2.imread(img_path[0])
    img2 = cv2.imread(img_path[1])
    show_img  = cv2.vconcat([img1, img2])
    show_e2etlr_result(results['e2etlr'], show_img, img_name, save_path)
    return results
    
def listfile(image_dir, model, save_path):
    front_image_paths = os.path.join(image_dir, 'front_images')
    fish_front_image_paths = os.path.join(image_dir, 'fish_front_images')
    front_imgs_list = os.listdir(front_image_paths)
    fish_front_imgs_list = os.listdir(fish_front_image_paths)
    seqimgs = []
    T = len(front_imgs_list)
    for index in range(T):
        front_img_path = os.path.join(front_image_paths, front_imgs_list[index])
        fish_front_img_path = os.path.join(fish_front_image_paths, fish_front_imgs_list[index])
        seqimgs.append([front_img_path, fish_front_img_path])
    cv_img = inference_frame(seqimgs, model, front_imgs_list[0][:-4], save_path)

if __name__ == "__main__":
    image_paths = "/nas_fsd/wsy_data/code/Tlr_Sequence/inferce_dataset/mutil_view_20230808"
    config_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/projects_2d/configs/Tlr/e2e_tlr_two_sensor.py"
    checkpoint_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/train_model/tlr_tca_two_sensor_10.23/epoch_40.pth"
    save_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/inference_result/tlr_tca_two_sensor_10.23"
    time_str = get_timestr()
    save_folder_name = "e2e_tlr_base"
    save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(save_path, exist_ok=True)
    model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    image_paths_list = os.listdir(image_paths)
    for value in image_paths_list:
        show_image_path = os.path.join(save_path, value)
        image_path = os.path.join(image_paths, value)
        # if len(os.listdir(image_path)) != 10:
        #     continue
        listfile(image_path,  model, show_image_path)
