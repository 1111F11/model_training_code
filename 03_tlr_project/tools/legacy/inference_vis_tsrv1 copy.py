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
from map import *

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


def inference_detector(model, imgs):
    """Inference image(s) with the detector.

    Args:
        model (nn.Module): The loaded detector.
        imgs (str/ndarray or list[str/ndarray] or tuple[str/ndarray]):
           Either image files or loaded images.

    Returns:
        If imgs is a list or tuple, the same length list type results
        will be returned, otherwise return the detection results directly.
    """

    if isinstance(imgs, (list, tuple)):
        is_batch = True
    else:
        imgs = [imgs]
        is_batch = False

    cfg = model.cfg
    device = next(model.parameters()).device  # model device

    if isinstance(imgs[0], np.ndarray):
        cfg = cfg.copy()
        # set loading pipeline type
        cfg.data.test.pipeline[0].type = 'LoadImageFromWebcam'

    cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    test_pipeline = Compose(cfg.data.test.pipeline)

    datas = []
    for img in imgs:
        # prepare data
        if isinstance(img, np.ndarray):
            # directly add img
            data = dict(img=img)
        else:
            # add information into dict
            data = dict(img_info=dict(filename=img), img_prefix=None)
        # build the data pipeline
        data = test_pipeline(data)
        datas.append(data)

    data = collate(datas, samples_per_gpu=len(imgs))
    # just get the actual data from DataContainer
    data['img_metas'] = [img_metas.data[0] for img_metas in data['img_metas']]
    data['img'] = [img.data[0] for img in data['img']]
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
    
color_map_tsr = {
    'tsr_point': (0, 255, 0),
    'tsr_bbox': (0, 0, 255),
    'tsr_text': (255, 255, 255),
    'tsr_position': (0, 0, 255),
    
    'pole_point': (255, 0, 0),
    'pole_bbox': (0, 0, 255),
    'pole_text': (0, 255, 0),
}

Tsr_name = ['Other','Proh_direction','Proh_object','Limit_speed', 'Remove_limit_speed']
# Limit_speed_09_id2name = ['0','1','2','3','4','5','6','7','8','9','00','11']
Limit_speed_09_id2name = np.array(['0','1','2','3','4','5','6','7','8','9','00','11'])

def get_timestr():
    cur_time = datetime.datetime.now()
    cur_time_str = '{}-{}-{}-{}-{}'.format(cur_time.year, 
        cur_time.month, cur_time.day, cur_time.hour, cur_time.minute)
    return cur_time_str

def inference_frame(cv_img, model, score_tsr_thr, score_str_limit_thr):
    def show_tsr_result(results,height, width, c):
        ojbect_num = 0
        for label in range(len(results)):
            for result in results[label]:
                bbox = result[:4]
                xmin, ymin, xmax, ymax = list(map(int, bbox))
                conf_score = result[4]
                if conf_score >score_tsr_thr:
                    cv2.rectangle(show_image, (xmin, ymin), (xmax, ymax), color_map_tsr['tsr_bbox'], thickness=3) 
                    label_name = Tsr_name[label]     
                    proh_direction_scores = result[5]
                    proh_direction_labels = int(result[6])
                    proh_objects_scores = result[7]
                    proh_objects_labels =  int(result[8])               
                    limit_scores =  result[9:]
                    limit_index = limit_scores >= score_str_limit_thr
                    limit_name_list = Limit_speed_09_id2name[limit_index]
                    limit_name = ' '.join(str(element) for element in limit_name_list)
                    proh_direction_name = Proh_direction_sign_id2name[proh_direction_labels]
                    proh_object_name = Proh_object_sign_id2name[proh_objects_labels]
                    
                    label_info =  str(ojbect_num) + " : "+ "Class_pred : " + label_name + " : "+ str(conf_score) + "   " +  "Subclass_pred : " + proh_direction_name +  " : "  + str(proh_direction_scores) + \
                     "   " + proh_object_name + " : " + str(proh_objects_scores)  + "   " + "limitspeed :  " + limit_name + " : " + "socres"  
                    cv2.putText(show_image, str(ojbect_num), (xmin+1, ymax+1), cv2.FONT_HERSHEY_SIMPLEX, 1, color_map_tsr['tsr_position'], 3)
                    (text_width, text_height), _ = cv2.getTextSize(label_info, cv2.FONT_HERSHEY_SIMPLEX, 1, 3)
                    show_min = ojbect_num * (text_height*2) + 5 + height                    
                    cv2.putText(show_image, label_info, (10, show_min+20), cv2.FONT_HERSHEY_SIMPLEX, 1, color_map_tsr['tsr_text'], 3)
                    ojbect_num += 1
                    
                    
    results = inference_detector(model, cv_img)
    height, width, c = cv_img.shape
    show_image = np.zeros([height+400,width,c])
    show_image[:height,:width,:] = cv_img
    Tsr_result = results['Tsrv1']
    show_tsr_result(Tsr_result[0], height, width, c)
    return show_image

def listfile(image_dir, val_txt, model, save_path,score_tsr_thr, score_str_limit_thr):
    with open(val_txt) as ftxt:
        image_list = [line.strip() for line in ftxt.readlines()]
        for i, image_file_name in enumerate(image_list):
            # if i%10==0:
            #     continue
            image_path = os.path.join(image_dir,image_file_name+'.jpg')
            cv_img = cv2.imread(image_path)
            cv_img = inference_frame(cv_img, model, score_tsr_thr, score_str_limit_thr)
            cv2.imwrite(os.path.join(save_path, f"results_{image_file_name}.jpg"), cv_img)

if __name__ == "__main__":
    # val_txt_list = ['Limit_max_speed_5','Limit_max_speed_10','Limit_max_speed_15','Limit_max_speed_20','Limit_max_speed_30',
    # 'Limit_max_speed_35','Limit_max_speed_40','Limit_max_speed_50','Limit_max_speed_60','Limit_max_speed_70','Limit_max_speed_80',
    # 'Limit_max_speed_90','Limit_max_speed_100','Limit_max_speed_110','Limit_max_speed_120','Prohibited_Entry','Prohibited_Left_right_turn',
    # 'Prohibited_Left_turn','Prohibited_Overtaking','Prohibited_Parking','Prohibited_Passage','Prohibited_Right_turn','Prohibited_Straigh','Prohibited_Straight_left_turn',
    # 'Prohibited_Straight_right_turn','Prohibited_Turn_around'
    # ]
    
    # val_txt_dir = '/nas_fsd/wsy_data/code/TSR/dl-framework-2d/data/TSR_TSR@2023-6-28-13-17/'
    # image_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/data/TSR_TSR@2023-6-28-13-17/images"
    # config_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/projects_2d/configs/Tsr_Pole/yolo_base_tsr_hozonv1.py"
    # # checkpoint_path = "/root/wsy/dl-framework-2d/work_dirs/element_20230423_CTRB_Arrow_ALL@2023-4-22-17-53_onlyArrow/latest.pth"
    # checkpoint_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/work_dirs/Limit_encode/latest.pth"
    # save_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/work_vis/TSRLimit_encode/"
    # time_str = get_timestr()
    # save_folder_name = "tsr"
    # save_path = os.path.join(save_path,save_folder_name)
    # score_tsr_thr = 0.4 # tsr目标类别置信度
    # score_str_limit_thr = 0.4 # tsr目标类别置信度
    # model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    # for value in val_txt_list:
    #     need_image = val_txt_dir + value +'.txt'
    #     show_image_path = save_path +  value
    #     os.makedirs(show_image_path,exist_ok=True)
    #     listfile(image_path, need_image,  model, show_image_path, score_tsr_thr, score_str_limit_thr)


    val_txt_list = ['test']
    
    val_txt_dir = '/nas_fsd/wsy_data/code/TSR/dl-framework-2d/data/temp_test/'
    image_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/data/temp_test/images"
    config_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/projects_2d/configs/Tsr_Pole/yolo_base_tsr_hozonv1.py"
    # checkpoint_path = "/root/wsy/dl-framework-2d/work_dirs/element_20230423_CTRB_Arrow_ALL@2023-4-22-17-53_onlyArrow/latest.pth"
    checkpoint_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/work_dirs/Limit_encode/latest.pth"
    save_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/work_vis/TSRLimit_encode_test/"
    time_str = get_timestr()
    save_folder_name = "tsr"
    save_path = os.path.join(save_path,save_folder_name)
    score_tsr_thr = 0.4 # tsr目标类别置信度
    score_str_limit_thr = 0.4 # tsr目标类别置信度
    model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    for value in val_txt_list:
        need_image = val_txt_dir + value +'.txt'
        show_image_path = save_path +  value
        os.makedirs(show_image_path,exist_ok=True)
        listfile(image_path, need_image,  model, show_image_path, score_tsr_thr, score_str_limit_thr)