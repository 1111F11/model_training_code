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
from e2e_tlr_map import *
from vis_feature_map_utils import *


color_map_tlr = None
vis_tlr2d_type_names = None
crop_offset = None
scale_factor = None
crop_region = None
resize_region = None
vis_e2etlr_type_names = None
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

    # imgs = [imgs]
    is_batch = False

    cfg = mmcv.Config.fromfile(config_path)
    device = next(model.parameters()).device  # model device
    test_pipeline = Compose(cfg.E2etlr_test_pipeline)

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

    results = model(**data)
    return results
    
class ModelNet(torch.nn.Module):
    def __init__(self, config_file, checkpoint_file, device):
        super().__init__()
        self.device = device
        self.model = init_detector(config_file, checkpoint_file, device=device)
        self.config = mmcv.Config.fromfile(config_file)
    
    def bbox2result_Tlr2d(self, bboxes, labels, num_classes):
        if bboxes.shape[0] == 0:
            return [np.zeros((0, 9), dtype=np.float32) for i in range(num_classes)]  
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
            return [bboxes[labels == i, :] for i in range(num_classes)]

    def forward(self, img_metas, imgs):
        B = imgs.size(0)
        results = dict()
        if imgs is not None:
            if imgs.dim() == 6: # seq time mode
                B, T, N, C, H, W = imgs.size()
                imgs = imgs.view(B * T * N, C, H, W)
            else:
                assert  "imgs size error"
        imgs_feature = self.model.extract_feat(imgs)
        for index, task_head in enumerate(self.model.task_heads):
            if task_head.task_name ==  'tlr2d':
                task_out = self.model.task_heads[index](imgs_feature)
                task_results_list = self.model.task_heads[index].get_bboxes(*task_out, img_metas, rescale=False, crop_offset=False)
                task_results = [
                    self.bbox2result_Tlr2d(det_bboxes, det_labels,task_head.num_classes)
                    for det_bboxes, det_labels in task_results_list]
                results[self.model.task_heads[index].task_name] = task_results
            elif task_head.task_name ==  'e2etlr':
                sizeinfo = [B, T, N]
                img_last_feature = imgs_feature[-1]
                task_out = self.model.task_heads[index](img_last_feature, sizeinfo)
                task_results_list = self.model.task_heads[index].get_decode(*task_out)
                results[task_head.task_name] = task_results_list
        return results

def show_tlr2d(img_paths, reuslts):
    def show_tlr_result(results):
        ojbect_num = 1
        for label in range(len(results)):
            for index, result in enumerate(results[label]):
                bbox = result[:4]
                bbox = bbox / scale + offset
                xmin, ymin, xmax, ymax = list(map(int, bbox))
                conf_score = result[4]
                if conf_score >0.45:
                    color_score = result[5]
                    color_type = result[6]
                    shape_score = result[7]
                    shape_type = result[8]
                    cv2.rectangle(show_image, (xmin, ymin), (xmax, ymax), color_map_tlr['tlr_bbox'], thickness=3)
                    label_name = vis_tlr2d_type_names[label]
                    cv2.putText(show_image, str(ojbect_num), (xmin+50, ymax+50), cv2.FONT_HERSHEY_SIMPLEX, 2, color_map_tlr['tlr_position'], 2)
                    label_info = str(ojbect_num) + "Class_pred : " + label_name + " : "+ str(conf_score) + " color score : " + str(color_score) + " shape score : " + str(shape_score)        
                    (text_width, text_height), _ = cv2.getTextSize(label_info, cv2.FONT_HERSHEY_SIMPLEX, 2, 2)
                    show_min = ojbect_num * (text_height*2) + height
                    cv2.putText(show_image, label_info, (10, show_min+20),  cv2.FONT_HERSHEY_SIMPLEX, 2, color_map_tlr['tlr_text'], 2)
                    ojbect_num += 1
    all_show_image = []
    num = len(img_paths)
    for index in range(num):
        if index %2 == 0:
            scale = scale_factor[0]
            offset = crop_offset[0]
        else:
            scale = scale_factor[1]
            offset = crop_offset[1]
        cv_img = cv2.imread(img_paths[index])
        height, width, c = cv_img.shape
        show_image = np.zeros([height+400,width,c])
        show_image[:height,:width,:] = cv_img
        reuslt = reuslts[index]
        show_tlr_result(reuslt)
        all_show_image.append(show_image)
    return all_show_image

def inference_frame(seqimgs, model, img_name, save_path, config_path, batch_size):
    results = inference_detector(model, seqimgs, img_name, config_path)
    tlr2d_reuslts = results['tlr2d']
    e2etlr_reuslts = results['e2etlr']
    for batch_index in range(batch_size):
        img_paths = seqimgs[batch_index]['seqimgs']
        cat_img_paths = [value for img_path in img_paths for value in img_path]
        tlr2d_reuslt = tlr2d_reuslts[batch_index*len(cat_img_paths):(batch_index+1)* len(cat_img_paths)]
        tlr2d_imgs = show_tlr2d(cat_img_paths, tlr2d_reuslt)
        transformer_e2etlr_result = []
        for values in e2etlr_reuslts:
            transformer_e2etlr_result.append(values[batch_index])
        img_txt_infos = []
        for model_index, model_pred in enumerate(transformer_e2etlr_result):
            predict_scores = torch.max(model_pred)
            predict_scores_index = torch.argmax(model_pred)
            vis_type_name = vis_e2etlr_type_names[model_index]
            type_name = type_names[model_index]
            if model_index ==0:
                text_info = vis_type_name +'_score: '+ str("{:.4f}".format(model_pred[0].item())) + " , " +  str("{:.4f}".format(model_pred[1].item()))   + "  " + \
                        type_name[int(predict_scores_index)]
            else:
                text_info = vis_type_name +'_score: '+ str("{:.4f}".format(model_pred[0].item())) + " , " +  str("{:.4f}".format(model_pred[1].item()))   + "  " + \
                        str("{:.4f}".format(model_pred[2].item())) + " , " + type_name[int(predict_scores_index)]
            img_txt_infos.append(text_info)
        img_71, img_73 = tlr2d_imgs[-2:]
        show_img_71 = cv2.rectangle(img_71, (crop_region[0][2], crop_region[0][0]), (crop_region[0][3], crop_region[0][1]), color_map_tlr['crop_region'], thickness=3)
        show_img_73 = cv2.rectangle(img_73, (crop_region[1][2], crop_region[1][0]), (crop_region[1][3], crop_region[1][1]), color_map_tlr['crop_region'], thickness=3)
        save_image = cv2.hconcat([show_img_71, show_img_73])
        cv2.putText(save_image, img_txt_infos[0], (200,1800), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 0, 255), 4)
        cv2.putText(save_image, img_txt_infos[1], (200,2000), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 255, 0), 4)
        cv2.putText(save_image, img_txt_infos[2], (4000,1800), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 0, 0), 4)
        cv2.putText(save_image, img_txt_infos[3], (4000,2000), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 255, 0), 4)
        image_save_path = os.path.join(save_path[batch_index])
        cv2.imwrite(image_save_path, save_image)

def listfile(data_root, json_path,  model, save_path, config_path, extract_frame_model, batch_size):
    with open(json_path, 'r') as json_file:
        json_infos = json.load(json_file)
    num_len = len(json_infos)
    vis_step = 2
    data_infos = []
    show_image_paths = []
    batch_num = 1
    for index in range(num_len-5):
        if index % vis_step == 0 and index != 0:
            continue
        sequnce_images = json_infos[index:index+extract_frame_model[1]]
        data_info = dict()
        data_info['seqimgs'] = []
        seqimgs = []
        image_71_name = sequnce_images[-1]['image_71']
        print(image_71_name)
        for i in range(extract_frame_model[1]):
            image_71_path = os.path.join(data_root, 'soc_encoded_camera_1', sequnce_images[i]['image_71'])
            image_73_path = os.path.join(data_root, 'soc_encoded_camera_0', sequnce_images[i]['image_73'])
            data_info['seqimgs'].append([image_71_path, image_73_path])
        show_image_path = os.path.join(save_path, os.path.basename(image_71_name))
        data_infos.append(data_info)
        show_image_paths.append(show_image_path)
        if batch_num % batch_size == 0:
            inference_frame(data_infos, model, image_71_name, show_image_paths, config_path, batch_size)
            data_infos = []
            show_image_paths = []
            batch_num = 1
        else:
            batch_num += 1


if __name__ == "__main__":
    data_root =  "/nas_fsd3/wsy/code/Tlr_Sequence/badcase/EP41-ORIN-0S09-00G_EP41_ORIN_02.10.06_1225_20231101-015203_207.mcap"
    json_path = "/nas_fsd3/wsy/code/Tlr_Sequence/badcase/EP41-ORIN-0S09-00G_EP41_ORIN_02.10.06_1225_20231101-015203_207.mcap/match_result.json"
    config_path =  "/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/e2e_tlr_two_sensorv_mutil_head_sequence.py"
    checkpoint_path = "/nas_fsd3/wsy/code/Tlr_Sequence/train_model/tlr_e2e_sequence_base/latest.pth"
    save_path = "/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/orin_tmuil_task_bad_case"
    save_folder_name = "EP41-ORIN-0S09-00G_EP41_ORIN_02.10.06_1225_20231101-015203_207.mcap"
    save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(save_path, exist_ok=True)
    batch_size = 2
    vis_e2etlr_type_names = ['broadcategory', 'turn_around', 'left', 'straight']
    vis_tlr2d_type_names = ['Red_Turn_right', 'Red_Straight', 'Red_Turn_left', 'Red_Circle', 'Red_Turn_around', 
        'Red_Allow_through', 'Red_Non_passage', 'Yellow_Turn_right',  'Yellow_Straight', 'Yellow_Turn_left', 'Yellow_Circle', 'Yellow_Turn_around', 
        'Yellow_Allow_through',  'Yellow_Non_passage', 'Green_Turn_right',  'Green_Straight', 'Green_Turn_left', 'Green_Circle', 'Green_Turn_around', 
        'Green_Allow_through',  'Green_Non_passage']
    extract_frame_model = ['interval_continuous_frame_extraction', 5]
    crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]] # y1 y2 x1 x2
    resize_region = [1440, 480]
    scale_factor = [(resize_region[0] / (crop_region[0][3] - crop_region[0][2]),
                    resize_region[1] / (crop_region[0][1] - crop_region[0][0]), 
                    resize_region[0] / (crop_region[0][3] - crop_region[0][2]), 
                    resize_region[1] / (crop_region[0][1] - crop_region[0][0])),
                    (resize_region[0] / (crop_region[1][3] - crop_region[1][2]), 
                     resize_region[1] / (crop_region[1][1] - crop_region[1][0]),
                     resize_region[0] / (crop_region[1][3] - crop_region[1][2]), 
                     resize_region[1] / (crop_region[1][1] - crop_region[1][0]),
                     )] # 71(x,y,x,y),73(x,y,x,y)
    crop_offset = [[crop_region[0][2], crop_region[0][0], crop_region[0][2], crop_region[0][0]], [crop_region[1][2], crop_region[1][0], crop_region[1][2], crop_region[1][0]]]
    color_map_tlr = {
        'tlr_point': (0, 255, 0),
        'tlr_bbox': (0, 0, 255),
        'tlr_text': (255, 255, 255),
        'tlr_position': (0, 0, 255),
        'crop_region': (0, 255, 255),
        }

    model = ModelNet(config_path, checkpoint_path, device='cuda').eval()
    listfile(data_root, json_path, model, save_path, config_path, extract_frame_model, batch_size)
