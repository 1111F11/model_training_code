from onnx import helper
import argparse
import os
import cv2
import numpy as np
import mmcv
import json
import onnxruntime
from tqdm import tqdm
import datetime
from random import shuffle
import datetime
from PIL import Image
import torchvision.transforms as transforms
import torch
from mmcv.ops.nms import batched_nms
from map import *

color_map_arrow = {
    'arrow_point': (0, 255, 0),
    'arrow_bbox': (0, 0, 255),
    'arrow_text': (0, 255, 0),
    'ctrb_point': (255, 0, 0),
    'ctrb_bbox': (0, 0, 255),
    'ctrb_text': (0, 255, 0),
}

color_map_tsr = {
    'tsr_point': (0, 255, 0),
    'tsr_bbox': (0, 0, 255),
    'tsr_text': (255, 255, 0),
    'pole_point': (255, 0, 0),
    'pole_bbox': (0, 0, 255),
    'pole_text': (0, 255, 0),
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

def get_timestr():
    cur_time = datetime.datetime.now()
    cur_time_str = '{}-{}-{}-{}-{}'.format(cur_time.year, 
        cur_time.month, cur_time.day, cur_time.hour, cur_time.minute)
    return cur_time_str

def preprocess(img_original, dshape,mean,std):
    width, height = dshape
    img = img_original.copy()
    img = cv2.resize(img, dshape)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img
    img = (img - mean) / std
    img = img.astype(np.float32)
    tensor = img.reshape(1, height, width, 3).transpose(0, 3, 1, 2)
    return tensor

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

Tsr_name = ['Proh_direction','Proh_object','Limit_speed', 'Remove_limit_speed']


def draw_img_Tsr(cv_img,bboxes_save,labels_save,scores_save,score_tsr_thr,hw_scale):
    for i in range(len(bboxes_save)):
        xmin, ymin, xmax, ymax, = list(map(int, bboxes_save[i]))
        conf_score = scores_save[i]
        label = labels_save[i]
        if conf_score >score_tsr_thr:
            cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_tsr['tsr_bbox'], thickness=1) 
            label_name = Tsr_name[label]
            label_info = label_name
            cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_map_tsr['tsr_text'], 1)
    return cv_img



def listfile(sess, input_name, image_path, save_path, score_Tsr_thr, nms_socres,mean,\
    std,resize_num,draw_onnx,save_json):
    img_original = cv2.imread(image_path)
    ori_h, ori_w = img_original.shape[:2]
    hw_scale = [resize_num[0]/ori_w,resize_num[1]/ori_h,resize_num[0]/ori_w,resize_num[1]/ori_h]

    input = preprocess(img_original, resize_num, mean,std)

    output = sess.run(None, {input_name: input})

    ### decode Ctrb ###
    Tsr = output[0]
    Tsr_cls_preds = Tsr[...,:4]
    Tsr_bbox_preds = Tsr[...,4:8]
    Tsr_objectness_preds = Tsr[...,8]
    
    labels = np.argmax(Tsr_cls_preds, axis = -1)
    max_scores = np.max(Tsr_cls_preds, axis = -1)
    valid_mask = Tsr_objectness_preds * max_scores >=  score_Tsr_thr
    bboxes = Tsr_bbox_preds[valid_mask]
    scores = max_scores[valid_mask] * Tsr_objectness_preds[valid_mask]
    labels = labels[valid_mask]

    # nms解码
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

    image_file_name = os.path.basename(image_path)
    if draw_onnx:
        img_draw = draw_img_Tsr(img_original,bboxes_save,labels_save,scores_save,score_tsr_thr,hw_scale)
        cv2.imwrite(os.path.join(save_path, f"results_{image_file_name}"), img_draw)
    if save_json:
        save_info = "image_file_name:"+image_file_name
        for i in range(len(labels_save)):
            label = labels_save[i]
            label_name = Tsr_name[label]
            save_info += "/" + label_name
        return save_info

if __name__ == "__main__":
    time_str = get_timestr()
    save_folder_name = "Tsr"+ "ONNXDM"
    checkpoint_path = "/root/wsy/workspace/TSR/dl-framework-2d/onnx_file/Tsr5000DMsimplify.onnx"
    save_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_onnx_DM/Result"
    save_path = os.path.join(save_path,save_folder_name)
    image_path_file = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/work_bin/data/images/camera-73_320300_1677763163_33333145.jpg/"
    image_path_list = os.listdir(image_path_file)
    
    score_tsr_thr = 0.2 # Tsr目标类别置信度
    os.makedirs(save_path,exist_ok=True)
    nms_socres = 0.65
    mean = np.array([134, 135, 141])
    std = np.array([51, 15, 52])
    resize_num = (1920, 1088)
    draw_onnx = True
    save_json = True
    save_info = []
    sess = onnxruntime.InferenceSession(checkpoint_path,providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    for img_path in image_path_list:
        image_path = os.path.join(image_path_file,img_path)
        result_info = listfile(sess,input_name, image_path, save_path, score_tsr_thr,nms_socres,mean,std,resize_num,draw_onnx,save_json)
        save_info.append(result_info)
    results_Tsr = {'Tsr': save_info}
    save_path_lidar = os.path.join(save_path, 'Tsr.json')
    with open(save_path_lidar, 'w') as f:
        json.dump(results_Tsr, f, indent=4)
