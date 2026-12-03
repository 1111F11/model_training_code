import argparse
import os
import cv2
import numpy as np
import mmcv
import json
import math
from tqdm import tqdm
import datetime
import torch.nn.functional as F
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
from tlr_tools.tlr_map import *
from vis_feature_map_utils import *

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

def inference_detector(model, imgs, img_name, config_path):
    is_batch = False

    cfg = mmcv.Config.fromfile(config_path)
    device = next(model.parameters()).device  # model device
    test_pipeline = Compose(cfg.test_pipeline)

    datas = []
    for img in imgs:
        # prepare data
        img_info = {}
        img_info['seqimgs'] = img['seqimgs']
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
    # with torch.no_grad():
    results = model(**data)
    return results
    
class ModelNet(torch.nn.Module):
    def __init__(self, config_file, checkpoint_file, resize_region, device):
        super().__init__()
        self.device = device
        self.model = init_detector(config_file, checkpoint_file, device=device)
        self.layer_name = self.get_net_conv_name(self.model)
        self.handlers = []
        self.vis_middle_feature_process = {}
        self.config = mmcv.Config.fromfile(config_file)
        self.resize_size = resize_region

    def forward(self, img_metas, imgs):
        B = imgs.size(0)
        if imgs is not None:
            if imgs.dim() == 6: # seq time mode
                B, T, N, C, H, W = imgs.size()
                imgs = imgs.view(B * T * N, C, H, W)
            else:
                assert  "imgs size error"
        backbone_feature = self.model.extract_feat(imgs)
        x_feature = backbone_feature[-1]
        sizeinfo = [B, T, N]
        task_out, show_topk_feature = self.model.task_heads[0](x_feature, sizeinfo, vis_feature = True)
        task_results_list = self.model.task_heads[0].get_decode(*task_out)
        model_results = []
        for b_index in range(B):
            model_result = []
            for model_preds in task_results_list:
                # model_result.append(model_preds[b_index].cpu().data.numpy())
                model_result.append(model_preds[b_index])
            model_results.append(model_result)
        return model_results

def inference_frame(seqimgs, model, img_name, save_path, config_path, crop_region, resize_region, vis_type_names, batch_size):
    results = inference_detector(model, seqimgs, img_name, config_path)

    for batch_index in range(batch_size):
        img_path = seqimgs[batch_index]['seqimgs'][-1]
        img1 = cv2.imread(img_path[0])
        img2 = cv2.imread(img_path[1])
        result = results[batch_index]
        img_txt_infos = []
        for model_index, model_pred in enumerate(result):
            predict_scores = torch.max(model_pred)
            predict_scores_index = torch.argmax(model_pred)
            vis_type_name = vis_type_names[model_index]
            type_name = type_names[model_index]
            if model_index ==0 :
                text_info = vis_type_name +'_score: '+ str("{:.4f}".format(model_pred[0].item())) + " , " +  str("{:.4f}".format(model_pred[1].item()))   + "  " + \
                        type_name[int(predict_scores_index)]
            else:
                text_info = vis_type_name +'_score: '+ str("{:.4f}".format(model_pred[0].item())) + " , " +  str("{:.4f}".format(model_pred[1].item()))   + "  " + \
                        str("{:.4f}".format(model_pred[2].item())) + " , " + type_name[int(predict_scores_index)]
            img_txt_infos.append(text_info)
        save_image = cv2.hconcat([img1, img2])
        cv2.putText(save_image, img_txt_infos[0], (200,1800), cv2.FONT_HERSHEY_SIMPLEX, 4,  (0, 0, 255), 4)
        cv2.putText(save_image, img_txt_infos[1], (200,2000), cv2.FONT_HERSHEY_SIMPLEX, 4,  (0, 255, 0), 4)
        cv2.putText(save_image, img_txt_infos[2], (4000,1800), cv2.FONT_HERSHEY_SIMPLEX, 4,  (255, 0, 0), 4)
        cv2.putText(save_image, img_txt_infos[3], (4000,2000), cv2.FONT_HERSHEY_SIMPLEX, 4,  (255, 255, 0), 4)
        image_save_path = os.path.join(save_path[batch_index])
        cv2.imwrite(image_save_path, save_image)

    
def listfile(data_root, json_path,  model, save_path, config_path ,crop_region, resize_region, extract_frame_model, vis_type_names, batch_size):
    with open(json_path, 'r') as json_file:
        json_infos = json.load(json_file)
    num_len = len(json_infos)
    vis_step = 30
    data_infos = []
    show_image_paths = []
    batch_num = 1
    for index in range(num_len-10):
        if index % vis_step == 0 and index != 0:
            continue
        sequnce_images = json_infos[index:index+extract_frame_model[1]]
        data_info = dict()
        data_info['seqimgs'] = []
        seqimgs = []
        image_71_name = sequnce_images[-1]['image_71']
        print(image_71_name)
        for i in range(extract_frame_model[1]):
            image_71_path = os.path.join(data_root, 'front_narrow', sequnce_images[i]['image_71'])
            image_73_path = os.path.join(data_root, 'front_wide', sequnce_images[i]['image_73'])
            data_info['seqimgs'].append([image_71_path, image_73_path])
        show_image_path = os.path.join(save_path, os.path.basename(image_71_name))
        data_infos.append(data_info)
        show_image_paths.append(show_image_path)
        if batch_num % batch_size == 0:
            inference_frame(data_infos, model, image_71_name, show_image_paths, config_path, crop_region, resize_region, vis_type_names, batch_size)
            data_infos = []
            show_image_paths = []
            batch_num = 1
        else:
            batch_num += 1


if __name__ == "__main__":
    data_root =  "/nas_fsd3/wsy/code/Tlr_Sequence/bag_data/orin_newISP_02/20231101-015641_76.mcap"
    json_path = "/nas_fsd3/wsy/code/Tlr_Sequence/bag_data/orin_newISP_02/20231101-015641_76.mcap/match_result.json"
    config_path =  "/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/e2e_tlr_two_sensorv12_04.py"
    checkpoint_path = "/nas_fsd3/wsy/code/Tlr_Sequence/train_model/2_query_expand_data_Focalloss/latest.pth"
    save_path = "/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/orin_newISP_02"
    save_folder_name = "20231101-015641_76.mcap"
    save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(save_path, exist_ok=True)
    # crop_region = [0,640,0,1920]
    crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    resize_region = [1920, 640]
    batch_size = 6
    vis_type_names = ['broadcategory', 'turn_around', 'left', 'straight']
    extract_frame_model = ['interval_continuous_frame_extraction', 5]
    model = ModelNet(config_path, checkpoint_path, resize_region, device='cuda').eval()
    listfile(data_root, json_path, model, save_path, config_path ,crop_region, resize_region, extract_frame_model, vis_type_names, batch_size)
