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


color_map_Pole = {
    'Pole_point': (0, 255, 0),
    'Pole_bbox': (0, 0, 255),
    'Pole_text': (0, 255, 0),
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

# Pole_id2locnum = {
#     0: 7,
#     1: 14,
#     2: 9,
#     3: 9,
#     4: 14,
#     5: 9,
#     6: 14,
#     7: 15,
#     8: 15,
#     9: 9,
#     10: 9,
#     11: 21,
# }


Pole_id2locnum = {
    0: 1,
}

Ctrb_name = ['circle','trianle','rectanle', 'bumper']
Pole_name = ['straight','straight_left','left', 'right', 'straight_right', 'turn_around', 'straight_turn_around', 'left_turn_around', 'left_right', 'left_flow', 'right_flow', 'three_direction']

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



def draw_img_Pole(cv_img,bboxes_save,labels_save,scores_save,Pole_corners_coord_save,score_Pole_thr,corner_Pole_flag_index,hw_scale):
    for i in range(len(bboxes_save)):
        xmin, ymin, xmax, ymax = list(map(int, bboxes_save[i]))
        conf_score = scores_save[i]
        label = labels_save[i]
        corner = Pole_corners_coord_save[i]
        if conf_score >score_Pole_thr:
            cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_Pole['Pole_bbox'], thickness=1) 
            label_name = Pole_name[label]
            label_info = label_name 
            cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_map_Pole['Pole_text'], 1)
            
            valid_corner_flags = [False] * corner_Pole_flag_index
            corner_num = Pole_id2locnum[label]
            for j in range(corner_num):
                valid_corner_flags[j] =True
            corner_cords_x = corner[:corner_Pole_flag_index][valid_corner_flags]/hw_scale[0]
            corner_cords_y = corner[corner_Pole_flag_index:][valid_corner_flags]/hw_scale[1]
            assert len(corner_cords_x) == len(corner_cords_y)
            for point in zip(corner_cords_x,corner_cords_y):
                cv2.circle(cv_img, tuple(np.array(point,dtype=np.int32)), 1, color_map_Pole['Pole_point'], thickness=1)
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

def Pole_decode(Pole,score_Pole_thr,nms_socres,hw_scale):
    # 获取目标维度
    Pole_cls_preds = Pole[...,:1]
    Pole_bbox_preds = Pole[...,1:5]
    Pole_objectness_preds = Pole[...,5]
    Pole_corners_coord_preds = Pole[...,6:]
    labels = np.argmax(Pole_cls_preds, axis = -1)
    max_scores = np.max(Pole_cls_preds, axis = -1)

    # 分数解码
    valid_mask = Pole_objectness_preds * max_scores >= score_Pole_thr
    bboxes = Pole_bbox_preds[valid_mask]
    scores = max_scores[valid_mask] * Pole_objectness_preds[valid_mask]
    labels = labels[valid_mask]
    corners_coord = Pole_corners_coord_preds[valid_mask]

    # nms解码
    # tl_x = (bboxes[..., 0] - bboxes[..., 2] / 2)
    # tl_y = (bboxes[..., 1] - bboxes[..., 3] / 2)
    # br_x = (bboxes[..., 0] + bboxes[..., 2] / 2)
    # br_y = (bboxes[..., 1] + bboxes[..., 3] / 2)
    tl_x = (bboxes[..., 0] - bboxes[..., 2] / 2)/hw_scale[0]
    tl_y = (bboxes[..., 1] - bboxes[..., 3] / 2)/hw_scale[1]
    br_x = (bboxes[..., 0] + bboxes[..., 2] / 2)/hw_scale[0]
    br_y = (bboxes[..., 1] + bboxes[..., 3] / 2)/hw_scale[1]
    
    decode_bboxes_save = np.stack([tl_x,tl_y,br_x,br_y],axis=-1)
    decode_bboxes = np.stack([tl_x,tl_y,br_x,br_y,scores],axis=-1)
    keep = nms_plain(decode_bboxes, nms_socres)
    bboxes_save = decode_bboxes_save[keep]
    labels_save = labels[keep]
    scores_save = scores[keep]
    Pole_corners_coord_save = corners_coord[keep]
    return [labels_save,bboxes_save,scores_save,Pole_corners_coord_save]


def inference_frame(cv_img, model, input_data_name, output_data_name, score_Pole_thr, corner_Pole_flag_thr, corner_Pole_flag_index,flag_nms_bin,\
                        flag_model_bin,img_bin,nms_socres,draw_bin):   
    img_original = cv_img.copy()
    ori_h, ori_w = cv_img.shape[:2]
    hw_scale = [640/ori_w,384/ori_h,640/ori_w,384/ori_h]
    # img_original = cv2.resize(img_original,(640, 384))  

    results = inference_bin(model, cv_img, input_data_name, img_bin)
    if  flag_model_bin:
        Pole_out_data = to_numpy_float32(results[0])
        output_data_name1 = output_data_name +'Pole_model'
        dump(output_data_name1, Pole_out_data)

    if flag_nms_bin:
        Pole = results[0]
        Pole = to_numpy_float32(Pole)
        Pole_labels_save,Pole_bboxes_save,Pole_scores_save,Pole_corners_coord_save  = Pole_decode(Pole,score_Pole_thr,nms_socres,hw_scale)
        Pole_result = np.concatenate([Pole_labels_save[:,np.newaxis],Pole_bboxes_save,Pole_scores_save[:,np.newaxis],Pole_corners_coord_save],axis=-1)

        output_data_name2 = output_data_name +'Pole_nms'
        dump(output_data_name2,Pole_result)
    
        if draw_bin:
            img_draw = draw_img_Pole(img_original,Pole_bboxes_save,Pole_labels_save,Pole_scores_save,Pole_corners_coord_save,score_Pole_thr,corner_Pole_flag_index,hw_scale)
            output_data_name_draw = output_data_name +'draw_bin.jpg'
            cv2.imwrite(output_data_name_draw, img_draw)


def listfile(image_dir, model, save_path, score_Pole_thr,corner_Pole_flag_thr,corner_Pole_flag_index,flag_nms_bin,flag_model_bin,img_bin,nms_socres,draw_bin):
    image_dir_list = os.listdir(image_dir)
    shuffle(image_dir_list)
    for i, image_file_name in enumerate(image_dir_list):
        input_data_name = save_path + image_file_name[:-4] + '_input'
        output_data_name = save_path + image_file_name[:-4] + '_result'
        image_path = os.path.join(image_dir,image_file_name)
        cv_img = cv2.imread(image_path)
        inference_frame(cv_img, model, input_data_name, output_data_name, score_Pole_thr, corner_Pole_flag_thr, corner_Pole_flag_index,flag_nms_bin,\
                        flag_model_bin,img_bin,nms_socres,draw_bin)

if __name__ == "__main__":
    image_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_bin_pole/data/images"
    config_path = "/root/wsy/workspace/TSR/dl-framework-2d/projects_2d/configs/Tsr_Pole/yolo_base_pole_hozon.py"
    # checkpoint_path = "/root/wsy/dl-framework-2d/work_dirs/element_20230423_CTRB_Pole_ALL@2023-4-22-17-53_onlyPole/latest.pth"
    checkpoint_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_dirs/pole#5.31_filetine/latest.pth"
    save_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_bin_pole/data/"
    score_Pole_thr = 0.4 # Pole目标类别置信度
    corner_Pole_flag_thr = 0.4 # Pole角点类别置信度
    corner_Pole_flag_index = 2
        
    nms_socres = 0.4
    os.makedirs(save_path,exist_ok=True)
    model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    flag_nms_bin = True # nms解码结果
    flag_model_bin = True # 模型预测结果
    img_bin = True # 预处理图像
    draw_bin = True # 可视化draw

    listfile(image_path,model,save_path,score_Pole_thr,corner_Pole_flag_thr,corner_Pole_flag_index,flag_nms_bin,flag_model_bin,img_bin,nms_socres,draw_bin)

