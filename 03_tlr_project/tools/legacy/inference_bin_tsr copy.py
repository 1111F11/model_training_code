import argparse
import os
import cv2
import numpy as np
import mmcv
import json
import math
from tqdm import tqdm
import datetime
from mmdet.apis import init_detector, inference_detector
from random import shuffle
from mmdet.core import get_classes
from mmdet.datasets import replace_ImageToTensor
from mmdet.datasets.pipelines import Compose
from mmdet.models import build_detector
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint
from mmcv.ops import RoIPool
import torch
from map import *
import warnings
from pathlib import Path


#  (0, 255, 0) 绿色
# (255, 255, 0) 黄色

color_map_tsr = {
    'tsr_point': (0, 255, 0),
    'tsr_bbox': (0, 0, 255),
    'tsr_text': (255, 255, 0),
    'pole_point': (255, 0, 0),
    'pole_bbox': (0, 0, 255),
    'pole_text': (0, 255, 0),
}

Arrow_name = ['straight','straight_left','left', 'right', 'straight_right', 'turn_around', 'straight_turn_around', 'left_turn_around', 'left_right', 'left_flow', 'right_flow', 'three_direction']
Tsr_name = ['Other','Proh_direction','Proh_object','Limit_speed', 'Remove_limit_speed']

def nms_plain(boxes, threshold):
    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,2]
    y2 = boxes[:,3]
    scores = boxes[:,4]
    order = scores.argsort()[::-1]
    areas = (x2-x1+1)*(y2-y1+1)
    keep = []
    while order.size>0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i],x1[order[1:]] )
        yy1 = np.maximum(y1[i],y1[order[1:]] )
        xx2 = np.minimum(x2[i],x2[order[1:]] )
        yy2 = np.minimum(y2[i],y2[order[1:]] )
        w = np.maximum(0, xx2-xx1)
        h = np.maximum(0,yy2-yy1)
        overlaps = w*h
        ious = overlaps/(areas[i] + areas[order[1:]] - overlaps)
        inds = np.where(ious<threshold)[0]
        order = order[inds+1]
    return keep


def get_timestr():
    cur_time = datetime.datetime.now()
    cur_time_str = '{}-{}-{}-{}-{}'.format(cur_time.year, 
        cur_time.month, cur_time.day, cur_time.hour, cur_time.minute)
    return cur_time_str

def to_numpy_float32(tensor):
    return tensor.detach().cpu().numpy().astype(np.float32) if tensor.requires_grad else tensor.cpu().numpy().astype(np.float32)

def dump(save_name, save_feature):
    np.save(save_name+'.npy', save_feature)
    save_feature.tofile(save_name+'.bin')
    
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

def inference_bin(model, imgs, input_data_name,img_bin):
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
    if img_bin:
        input_data = to_numpy_float32(data['img'][0])
        dump(input_data_name, input_data)

    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        data = scatter(data, [device])[0]
    else:
        for m in model.modules():
            assert not isinstance(
                m, RoIPool
            ), 'CPU inference with RoIPool is not supported currently.'
    
    data['model_bin'] = True
    # forward the model
    with torch.no_grad():
        results = model(return_loss=False, rescale=True, **data)
    return results, data['img_metas']


def draw_img_Tsr(cv_img,bboxes_save,labels_save,scores_save,proh_directions_save,proh_objects_save,limit_speeds_save,roads_save,score_tsr_thr,hw_scale):
    for i in range(len(bboxes_save)):
        xmin, ymin, xmax, ymax, = list(map(int, bboxes_save[i]))
        conf_score = scores_save[i]
        label = labels_save[i]
        proh_direction = proh_directions_save[i]
        proh_object = proh_objects_save[i]
        limit_speed = limit_speeds_save[i]
        road = roads_save[i]
        if conf_score >score_tsr_thr:
            cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_tsr['tsr_bbox'], thickness=2) 
            label_name = Tsr_name[label]
            dir_label_name = Proh_direction_sign_id2name[proh_direction]
            object_label_name = Proh_object_sign_id2name[proh_object]
            speed_label_name = Limit_speed_sign_id2name[limit_speed]
            road_label_name = sign_rect_id2Road_text[road]
            label_info = label_name +'_'+dir_label_name+'_'+object_label_name+'_'+speed_label_name+'_'+road_label_name
            cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 1, color_map_tsr['tsr_text'], 2)
    return cv_img

def Tsr_decode(Tsr,score_Tsr_thr,nms_socres,hw_scale, img_metas):
    crop_offset = img_metas[0][0]['bbox_offset']
    
    # 获取目标维度
    Tsr_cls_preds = Tsr[...,:5]
    Tsr_bbox_preds = Tsr[...,5:9]
    Tsr_objectness_preds = Tsr[...,9]
    Tsr_proh_direction_preds = Tsr[...,10:19]
    Tsr_proh_object_preds = Tsr[...,19:23]
    Tsr_limit_speed_preds = Tsr[...,23:39]
    Tsr_road_preds = Tsr[...,39:42]

    # 分数解码
    labels = np.argmax(Tsr_cls_preds, axis = -1)
    max_scores = np.max(Tsr_cls_preds, axis = -1)
    valid_mask = Tsr_objectness_preds * max_scores >=  score_Tsr_thr
    bboxes = Tsr_bbox_preds[valid_mask]
    scores = max_scores[valid_mask] * Tsr_objectness_preds[valid_mask]
    labels = labels[valid_mask]

    # 小类属性解码
    proh_direction_labels = np.argmax(Tsr_proh_direction_preds, axis = -1)
    proh_object_pred_lables = np.argmax(Tsr_proh_object_preds, axis = -1)
    limit_speed_labels = np.argmax(Tsr_limit_speed_preds, axis = -1)
    road_labels = np.argmax(Tsr_road_preds, axis = -1)
    proh_direction_labels = proh_direction_labels[valid_mask]
    proh_object_pred_lables = proh_object_pred_lables[valid_mask]
    limit_speed_labels = limit_speed_labels[valid_mask]
    road_labels = road_labels[valid_mask]

    # nms解码
    tl_x = (bboxes[..., 0] - bboxes[..., 2] / 2)/hw_scale[0]
    tl_y = (bboxes[..., 1] - bboxes[..., 3] / 2)/hw_scale[1]
    br_x = (bboxes[..., 0] + bboxes[..., 2] / 2)/hw_scale[0]
    br_y = (bboxes[..., 1] + bboxes[..., 3] / 2)/hw_scale[1]
    decode_bboxes_save = np.stack([tl_x,tl_y,br_x,br_y],axis=-1)
    decode_bboxes_save += crop_offset
    decode_bboxes = np.stack([tl_x,tl_y,br_x,br_y,scores],axis=-1)
    decode_bboxes[:,:4] += crop_offset
    keep = nms_plain(decode_bboxes, nms_socres)
    bboxes_save = decode_bboxes_save[keep]
    labels_save = labels[keep]
    scores_save = scores[keep]
    proh_directions = proh_direction_labels[keep]
    proh_objects = proh_object_pred_lables[keep]
    limit_speeds = limit_speed_labels[keep]
    roads = road_labels[keep]
    return [labels_save,bboxes_save,scores_save,proh_directions,proh_objects,limit_speeds,roads]

def inference_frame(cv_img, model, input_data_name, output_data_name, score_tsr_thr,flag_nms_bin,flag_model_bin,img_bin,nms_socres,draw_bin):
    img_original = cv_img.copy()
    ori_h, ori_w = cv_img.shape[:2]
    hw_scale = [640/ori_w,384/ori_h,640/ori_w,384/ori_h]
    # img_original = cv2.resize(img_original,(640, 384))
    results, img_metas = inference_bin(model, cv_img, input_data_name, img_bin)
    if  flag_model_bin:
        Tsr_out_data = to_numpy_float32(results[0])
        output_data_name1 = output_data_name +'Tsr_model'        
        dump(output_data_name1,Tsr_out_data)

    if flag_nms_bin:
        Tsr = results[0]
        Tsr = to_numpy_float32(Tsr)
        Tsr_labels,Tsr_bboxes,Tsr_scores,proh_directions,proh_objects,limit_speeds,roads = Tsr_decode(Tsr,score_tsr_thr,nms_socres,hw_scale,img_metas)
        Tsr_labels_save = Tsr_labels[:,np.newaxis] # shape n,1
        Tsr_scores_save = Tsr_scores[:,np.newaxis] # shape n,1
        proh_directions_save = proh_directions[:,np.newaxis] # shape n,1
        proh_objects_save = proh_objects[:,np.newaxis] # shape n,1
        limit_speeds_save = limit_speeds[:,np.newaxis] # shape n,1
        roads_save = roads[:,np.newaxis] # shape n,1
        Tsr_bboxes_save = Tsr_bboxes
        # Tsr_bboxes_save shape n,4  n是检测的目标个数
        
        # Tsr_result = np.concatenate([Tsr_labels_save[:,np.newaxis],Tsr_bboxes_save,Tsr_scores_save[:,np.newaxis],proh_directions_save[:,np.newaxis],
        #                              proh_objects_save[:,np.newaxis],limit_speeds_save[:,np.newaxis],roads_save[:,np.newaxis]],axis=-1) # 

        output_data_nameTsrlabel = output_data_name +'nms_' +'Tsrlabel'
        output_data_nameTsrbbox = output_data_name +'nms_' +'Tsrbbox'
        output_data_nameTsrscore = output_data_name +'nms_' +'Tsrscore'
        output_data_nameTsrdir = output_data_name +'nms_' +'Tsrdir'
        output_data_nameTsrobj = output_data_name +'nms_' +'Tsrobj'
        output_data_name1Tsrlimit= output_data_name +'nms_' +'Tsrlimit'
        output_data_nameTsrroad = output_data_name +'nms_' +'Tsrroad'
        dump(output_data_nameTsrlabel, Tsr_labels_save)
        dump(output_data_nameTsrbbox, Tsr_bboxes_save)
        dump(output_data_nameTsrscore, Tsr_scores_save)
        dump(output_data_nameTsrdir, proh_directions_save)
        dump(output_data_nameTsrobj, proh_objects_save)
        dump(output_data_name1Tsrlimit, limit_speeds_save)
        dump(output_data_nameTsrroad, roads_save)
    
        if draw_bin:
            img_draw = draw_img_Tsr(img_original,Tsr_bboxes,Tsr_labels,Tsr_scores,proh_directions,proh_objects,limit_speeds,roads,score_tsr_thr,hw_scale)
            output_data_name_draw = output_data_name +'draw_bin.jpg'
            cv2.imwrite(output_data_name_draw, img_draw)
    
def listfile(image_dir, model, save_path, score_tsr_thr,flag_nms_bin,flag_model_bin,img_bin,nms_socres,draw_bin):
    image_dir_list = os.listdir(image_dir)
    shuffle(image_dir_list)
    for i, image_file_name in enumerate(image_dir_list):
        save_image_file = os.path.join(save_path,image_file_name[:-4])
        os.makedirs(save_image_file,exist_ok=True)
        input_data_name = os.path.join(save_image_file,image_file_name[:-4]  + '_input')
        output_data_name = os.path.join(save_image_file ,image_file_name[:-4]  +  '_result_')
        image_path = os.path.join(image_dir,image_file_name)
        cv_img = cv2.imread(image_path)
        inference_frame(cv_img, model, input_data_name, output_data_name, score_tsr_thr,flag_nms_bin,flag_model_bin,img_bin,nms_socres,draw_bin)

if __name__ == "__main__":
    image_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_bin/data/images"
    config_path = "/root/wsy/workspace/TSR/dl-framework-2d/projects_2d/configs/Tsr_Pole/yolo_base_tsr_hozon.py"
    checkpoint_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_dirs/TSR@QA@CROPIMAGE/epoch_20.pth"
    save_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_bin/data/"

    score_tsr_thr = 0.3 # Tsr目标类别置信度
    os.makedirs(save_path,exist_ok=True)
    flag_nms_bin = True # nms解码结果
    flag_model_bin = True # 模型预测结果
    img_bin = True # 预处理图像
    draw_bin = True # 可视化dra
    nms_socres = 0.4
    model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    listfile(image_path, model, save_path, score_tsr_thr, flag_nms_bin,flag_model_bin,img_bin,nms_socres,draw_bin)
