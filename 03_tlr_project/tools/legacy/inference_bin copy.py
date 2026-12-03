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


color_map_arrow = {
    'arrow_point': (0, 255, 0),
    'arrow_bbox': (0, 0, 255),
    'arrow_text': (0, 255, 0),
    'ctrb_point': (255, 0, 0),
    'ctrb_bbox': (0, 0, 255),
    'ctrb_text': (0, 255, 0),
}

ctrb_id2locnum = {
    0: [True,False,False,False,False,False,False],
    1: [False,True,False,False,False,True,True],
    2: [False,False,True,True,False,True,True],
    3: [False,True,False,False,True,False,False],
}

arrow_id2locnum = {
    0: 7,
    1: 14,
    2: 9,
    3: 9,
    4: 14,
    5: 9,
    6: 14,
    7: 15,
    8: 15,
    9: 9,
    10: 9,
    11: 21,
}


Ctrb_name = ['circle','trianle','rectanle', 'bumper']
Arrow_name = ['straight','straight_left','left', 'right', 'straight_right', 'turn_around', 'straight_turn_around', 'left_turn_around', 'left_right', 'left_flow', 'right_flow', 'three_direction']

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

def inference_bin(model, imgs, input_data_name, img_bin):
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
    return results

def draw_img_Ctrb(cv_img,bboxes_save,labels_save,scores_save,Ctrb_corners_coord_save,score_Ctrb_thr,corner_Ctrb_flag_index):
    for i in range(len(bboxes_save)):
        xmin, ymin, xmax, ymax, = list(map(int, bboxes_save[i]))
        conf_score = scores_save[i]
        label = labels_save[i]
        corner = Ctrb_corners_coord_save[i]
        if conf_score >score_Ctrb_thr:
            cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_arrow['ctrb_bbox'], thickness=1) 
            label_name = Ctrb_name[label]
            label_info = label_name 
            cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_map_arrow['ctrb_text'], 1)
            valid_corner_flags = ctrb_id2locnum[label]
            corner_cords_x = corner[:corner_Ctrb_flag_index][valid_corner_flags]
            corner_cords_y = corner[corner_Ctrb_flag_index:][valid_corner_flags]
            assert len(corner_cords_x) == len(corner_cords_y)
            for point in zip(corner_cords_x,corner_cords_y):
                cv2.circle(cv_img, tuple(np.array(point,dtype=np.int32)), 1, color_map_arrow['ctrb_point'], thickness=-1)
    return cv_img

def draw_img_Arrow(cv_img,bboxes_save,labels_save,scores_save,Arrow_corners_coord_save,score_Arrow_thr,corner_Arrow_flag_index):
    for i in range(len(bboxes_save)):
        xmin, ymin, xmax, ymax = list(map(int, bboxes_save[i]))
        conf_score = scores_save[i]
        label = labels_save[i]
        corner = Arrow_corners_coord_save[i]
        if conf_score >score_Arrow_thr:
            cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_arrow['arrow_bbox'], thickness=1) 
            label_name = Arrow_name[label]
            label_info = label_name 
            cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_map_arrow['arrow_text'], 1)
            
            valid_corner_flags = [False] * corner_Arrow_flag_index
            corner_num = arrow_id2locnum[label]
            for j in range(corner_num):
                valid_corner_flags[j] =True
            corner_cords_x = corner[:corner_Arrow_flag_index][valid_corner_flags]
            corner_cords_y = corner[corner_Arrow_flag_index:][valid_corner_flags]
            assert len(corner_cords_x) == len(corner_cords_y)
            for point in zip(corner_cords_x,corner_cords_y):
                cv2.circle(cv_img, tuple(np.array(point,dtype=np.int32)), 1, color_map_arrow['ctrb_point'], thickness=-1)
    return cv_img


def Ctrb_decode(Ctrb,score_Ctrb_thr,nms_socres):
    # 获取目标维度
    Ctrb_cls_preds = Ctrb[...,:4]
    Ctrb_bbox_preds = Ctrb[...,4:8]
    Ctrb_objectness_preds = Ctrb[...,8]
    Ctrb_corners_coord_preds = Ctrb[...,9:]

    # 分数解码
    labels = np.argmax(Ctrb_cls_preds, axis = -1)
    max_scores = np.max(Ctrb_cls_preds, axis = -1)
    valid_mask = Ctrb_objectness_preds * max_scores >=  score_Ctrb_thr
    bboxes = Ctrb_bbox_preds[valid_mask]
    corners_coord =  Ctrb_corners_coord_preds[valid_mask]
    scores = max_scores[valid_mask] * Ctrb_objectness_preds[valid_mask]
    labels = labels[valid_mask]

    # nms解码
    tl_x = (bboxes[..., 0] - bboxes[..., 2] / 2)
    tl_y = (bboxes[..., 1] - bboxes[..., 3] / 2)
    br_x = (bboxes[..., 0] + bboxes[..., 2] / 2)
    br_y = (bboxes[..., 1] + bboxes[..., 3] / 2)
    decode_bboxes_save = np.stack([tl_x,tl_y,br_x,br_y],axis=-1)
    decode_bboxes = np.stack([tl_x,tl_y,br_x,br_y,scores],axis=-1)
    keep = nms_plain(decode_bboxes, nms_socres)
    bboxes_save = decode_bboxes_save[keep]
    labels_save = labels[keep]
    scores_save = scores[keep]
    Ctrb_corners_coord_save = corners_coord[keep]

    return [labels_save,bboxes_save,scores_save,Ctrb_corners_coord_save]

def Arrow_decode(Arrow,score_Arrow_thr,nms_socres):
    # 获取目标维度
    Arrow_cls_preds = Arrow[...,:12]
    Arrow_bbox_preds = Arrow[...,12:16]
    Arrow_objectness_preds = Arrow[...,16]
    Arrow_corners_coord_preds = Arrow[...,17:]
    labels = np.argmax(Arrow_cls_preds, axis = -1)
    max_scores = np.max(Arrow_cls_preds, axis = -1)

    # 分数解码
    valid_mask = Arrow_objectness_preds * max_scores >= score_Arrow_thr
    bboxes = Arrow_bbox_preds[valid_mask]
    scores = max_scores[valid_mask] * Arrow_objectness_preds[valid_mask]
    labels = labels[valid_mask]
    corners_coord = Arrow_corners_coord_preds[valid_mask]

    # nms解码
    tl_x = (bboxes[..., 0] - bboxes[..., 2] / 2)
    tl_y = (bboxes[..., 1] - bboxes[..., 3] / 2)
    br_x = (bboxes[..., 0] + bboxes[..., 2] / 2)
    br_y = (bboxes[..., 1] + bboxes[..., 3] / 2)
    decode_bboxes_save = np.stack([tl_x,tl_y,br_x,br_y],axis=-1)
    decode_bboxes = np.stack([tl_x,tl_y,br_x,br_y,scores],axis=-1)
    keep = nms_plain(decode_bboxes, nms_socres)
    bboxes_save = decode_bboxes_save[keep]
    labels_save = labels[keep]
    scores_save = scores[keep]
    Arrow_corners_coord_save = corners_coord[keep]
    return [labels_save,bboxes_save,scores_save,Arrow_corners_coord_save]


def inference_frame(cv_img, model, input_data_name, output_data_name, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, corner_Arrow_flag_index,flag_nms_bin,\
                    flag_model_bin,img_bin,nms_socres,draw_bin):   
    img_original = cv_img.copy()
    img_original = cv2.resize(img_original,(640, 384))  

    results = inference_bin(model, cv_img, input_data_name, img_bin)
    if  flag_model_bin:
        Ctrb_out_data = to_numpy_float32(results[0])
        Arrow_out_data = to_numpy_float32(results[1])
        output_data_name1 = output_data_name +'Ctrb_model'
        output_data_name2 = output_data_name +'Arrow_model'
        dump(output_data_name1,Ctrb_out_data)
        dump(output_data_name2,Arrow_out_data)

    if flag_nms_bin:
        Ctrb = results[0]
        Ctrb = to_numpy_float32(Ctrb)
        Ctrb_labels_save,Ctrb_bboxes_save,Ctrb_scores_save,Ctrb_corners_coord_save = Ctrb_decode(Ctrb,score_Ctrb_thr,nms_socres)
        Ctrb_result = np.concatenate([Ctrb_labels_save[:,np.newaxis],Ctrb_bboxes_save,Ctrb_scores_save[:,np.newaxis],Ctrb_corners_coord_save],axis=-1) # 1,4,1,14
        Arrow = results[1]
        Arrow = to_numpy_float32(Arrow)
        Arrow_labels_save,Arrow_bboxes_save,Arrow_scores_save,Arrow_corners_coord_save  = Arrow_decode(Arrow,score_Arrow_thr,nms_socres)
        Arrow_result = np.concatenate([Arrow_labels_save[:,np.newaxis],Arrow_bboxes_save,Arrow_scores_save[:,np.newaxis],Arrow_corners_coord_save],axis=-1)

        output_data_name1 = output_data_name +'Ctrb_nms'
        output_data_name2 = output_data_name +'Arrow_nms'
        dump(output_data_name1,Ctrb_result)
        dump(output_data_name2,Arrow_result)
    
        if draw_bin:
            img_draw = draw_img_Ctrb(img_original,Ctrb_bboxes_save,Ctrb_labels_save,Ctrb_scores_save,Ctrb_corners_coord_save,score_Ctrb_thr,corner_Ctrb_flag_index)
            img_draw = draw_img_Arrow(img_draw,Arrow_bboxes_save,Arrow_labels_save,Arrow_scores_save,Arrow_corners_coord_save,score_Arrow_thr,corner_Arrow_flag_index)
            output_data_name_draw = output_data_name +'draw_bin.jpg'
            cv2.imwrite(output_data_name_draw, img_draw)


def listfile(image_dir, model, save_path, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, \
             corner_Arrow_flag_index,flag_nms_bin,flag_model_bin,img_bin,nms_socres,draw_bin):
    image_dir_list = os.listdir(image_dir)
    shuffle(image_dir_list)
    for i, image_file_name in enumerate(image_dir_list):
        input_data_name = save_path + image_file_name[:-4] + '_input'
        output_data_name = save_path + image_file_name[:-4] + '_result'
        image_path = os.path.join(image_dir,image_file_name)
        cv_img = cv2.imread(image_path)
        inference_frame(cv_img, model, input_data_name, output_data_name, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, corner_Arrow_flag_index,flag_nms_bin,\
                        flag_model_bin,img_bin,nms_socres,draw_bin)

if __name__ == "__main__":
    image_path = "/root/wsy/dl-framework-2d/data_bin/ori_img"
    config_path = "/root/wsy/dl-framework-2d/projects_2d/configs/element/yolo_base_element_hozon.py"
    checkpoint_path = "/root/wsy/dl-framework-2d/work_dirs/element#20230509#ARROW_CTRB_CLEAN_CROP73_Add_Black#Mutil_scale_SGD_finetune/latest.pth"
    save_path = "/root/wsy/dl-framework-2d/data_bin/"

    score_Ctrb_thr = 0.6 # CTRB目标类别置信度
    corner_Ctrb_flag_thr = 0.6 # CTRB角点类别置信度
    score_Arrow_thr = 0.6 # ARROW目标类别置信度
    corner_Arrow_flag_thr = 0.6 # ARROW角点类别置信度
    corner_Ctrb_flag_index = 7
    corner_Arrow_flag_index = 21
    nms_socres = 0.65
    os.makedirs(save_path,exist_ok=True)
    model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    flag_nms_bin = True # nms解码结果
    flag_model_bin = False # 模型预测结果
    img_bin = False # 预处理图像
    draw_bin = False # 可视化draw

 
    listfile(image_path, model, save_path, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, \
             corner_Arrow_flag_index,flag_nms_bin,flag_model_bin,img_bin,nms_socres,draw_bin)

