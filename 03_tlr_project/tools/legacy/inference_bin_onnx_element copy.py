import onnx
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

def draw_img_Ctrb(cv_img,bboxes_save,labels_save,scores_save,Ctrb_corners_coord_save,score_Ctrb_thr,corner_Ctrb_flag_index):
    for i in range(len(bboxes_save)):
        xmin, ymin, xmax, ymax, _ = list(map(int, bboxes_save[i]))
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
        xmin, ymin, xmax, ymax, _ = list(map(int, bboxes_save[i]))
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

    
def listfile(image_dir, checkpoint_path, save_path, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, \
             corner_Arrow_flag_index, nms_socres,mean,std,resize_num):
    img_original = cv2.imread(image_dir)
    input = preprocess(img_original, resize_num, mean,std)
    sess = onnxruntime.InferenceSession(checkpoint_path,providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output = sess.run(None, {input_name: input})

    ### decode Ctrb ###
    Ctrb = output[0]
    Ctrb_cls_preds = Ctrb[...,:4]
    Ctrb_bbox_preds = Ctrb[...,4:8]
    Ctrb_objectness_preds = Ctrb[...,8]
    Ctrb_corners_coord_preds = Ctrb[...,9:]

    labels = np.argmax(Ctrb_cls_preds, axis = -1)
    max_scores = np.max(Ctrb_cls_preds, axis = -1)
    valid_mask = Ctrb_objectness_preds * max_scores >=  score_Ctrb_thr
    bboxes = Ctrb_bbox_preds[valid_mask]
    Ctrb_corners_coord_save =  Ctrb_corners_coord_preds[valid_mask]

    scores = max_scores[valid_mask] * Ctrb_objectness_preds[valid_mask]
    labels = labels[valid_mask]
    tl_x = (bboxes[..., 0] - bboxes[..., 2] / 2)
    tl_y = (bboxes[..., 1] - bboxes[..., 3] / 2)
    br_x = (bboxes[..., 0] + bboxes[..., 2] / 2)
    br_y = (bboxes[..., 1] + bboxes[..., 3] / 2)
    decode_bboxes = np.stack([tl_x,tl_y,br_x,br_y,scores],axis=-1)
    keep = nms_plain(decode_bboxes, nms_socres)
    bboxes_save = decode_bboxes[keep]
    labels_save = labels[keep]
    scores_save = scores[keep]
    Ctrb_corners_coord_save = Ctrb_corners_coord_save[keep]

    cv_img = img_original.copy()
    cv_img = cv2.resize(cv_img,(640, 384))  
    cv_img = draw_img_Ctrb(cv_img,bboxes_save,labels_save,scores_save,Ctrb_corners_coord_save,score_Ctrb_thr,corner_Ctrb_flag_index)
    
    ### decode Arrow ###
    Arrow = output[1]
    Arrow_cls_preds = Arrow[...,:12]
    Arrow_bbox_preds = Arrow[...,12:16]
    Arrow_objectness_preds = Arrow[...,16]
    Arrow_corners_coord_preds = Arrow[...,17:]
    labels = np.argmax(Arrow_cls_preds, axis = -1)
    max_scores = np.max(Arrow_cls_preds, axis = -1)
    valid_mask = Arrow_objectness_preds * max_scores >= score_Arrow_thr
    bboxes = Arrow_bbox_preds[valid_mask]
    scores = max_scores[valid_mask] * Arrow_objectness_preds[valid_mask]
    labels = labels[valid_mask]
    Arrow_corners_coord_save = Arrow_corners_coord_preds[valid_mask]

    tl_x = (bboxes[..., 0] - bboxes[..., 2] / 2)
    tl_y = (bboxes[..., 1] - bboxes[..., 3] / 2)
    br_x = (bboxes[..., 0] + bboxes[..., 2] / 2)
    br_y = (bboxes[..., 1] + bboxes[..., 3] / 2)
    decode_bboxes = np.stack([tl_x,tl_y,br_x,br_y,scores],axis=-1)
    keep = nms_plain(decode_bboxes, nms_socres)
    bboxes_save = decode_bboxes[keep]
    labels_save = labels[keep]
    scores_save = scores[keep]
    Arrow_corners_coord_save = Arrow_corners_coord_save[keep]

    cv_img = draw_img_Arrow(cv_img,bboxes_save,labels_save,scores_save,Arrow_corners_coord_save,score_Arrow_thr,corner_Arrow_flag_index)
    image_file_name = os.path.basename(image_dir)
    cv2.imwrite(os.path.join(save_path, f"results_{image_file_name}"), cv_img)
    print()

if __name__ == "__main__":
    image_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/work_bin_Tsr/data/images/camera-71_109281_1677756129_33333285.jpg"
    checkpoint_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/onnx_file/Tsrqasimplify.onnx"
    save_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/vis_onnx_result"
    time_str = get_timestr()
    save_folder_name = "" + '@' + 'test'
    save_path = os.path.join(save_path,save_folder_name)
    score_Ctrb_thr = 0.6 # CTRB目标类别置信度
    corner_Ctrb_flag_thr = 0.6 # CTRB角点类别置信度
    score_Arrow_thr = 0.6 # ARROW目标类别置信度
    corner_Arrow_flag_thr = 0.6 # ARROW角点类别置信度
    corner_Ctrb_flag_index = 7
    corner_Arrow_flag_index = 21
    nms_socres = 0.65
    mean = np.array([119, 118, 118])
    std = np.array([46, 45, 46])
    resize_num = (640, 384)
    os.makedirs(save_path,exist_ok=True)
    listfile(image_path, checkpoint_path, save_path, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, \
              corner_Arrow_flag_index,nms_socres,mean,std,resize_num)

