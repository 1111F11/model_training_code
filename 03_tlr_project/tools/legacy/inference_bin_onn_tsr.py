from onnx import helper
import os
import cv2
import numpy as np
import json
import onnxruntime
from tqdm import tqdm
import datetime
from random import shuffle
import datetime
from PIL import Image
import torchvision.transforms as transforms
import torch
from map import *
import math

color_map_tsr = {
   'tsr_point': (0, 255, 0),
    'tsr_bbox': (0, 0, 255),
    'tsr_text': (255, 255, 255),
    'tsr_position': (0, 0, 255),
}

def get_timestr():
    cur_time = datetime.datetime.now()
    cur_time_str = '{}-{}-{}-{}-{}'.format(cur_time.year, 
        cur_time.month, cur_time.day, cur_time.hour, cur_time.minute)
    return cur_time_str

def preprocess(img_original, dshape,mean,std):
    width, height = dshape
    img = img_original.copy()
    img = cv2.resize(img, dshape)
    img = img.astype(np.float32)
    mean = np.float64(mean.reshape(1, -1))
    stdinv = 1 / np.float64(std.reshape(1, -1))
    cv2.subtract(img, mean, img)  
    cv2.multiply(img, stdinv, img)  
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

def draw_img_Tsr(cv_img,bboxes_save,labels_save,scores_save,score_tsr_thr,hw_scale,proh_directions_save, proh_objects_save, limit_speeds_save):
    for i in range(len(bboxes_save)):
        xmin, ymin, xmax, ymax, = list(map(int, bboxes_save[i]))
        conf_score = scores_save[i]
        label = labels_save[i]
        if conf_score >score_tsr_thr:
            cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_tsr['tsr_bbox'], thickness=3) 
            label_name = Tsr_id2name[label]
            proh_directions_name = Proh_direction_sign_id2name[proh_directions_save[i]]
            Proh_object_name = Proh_object_sign_id2name[proh_objects_save[i]]
            Limit_speed_name = Limit_speed_sign_id2name[limit_speeds_save[i]]            
            label_info = label_name + "_" + proh_directions_name + "_"+Proh_object_name +"_"+Limit_speed_name
            cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 1, color_map_tsr['tsr_text'], 3)
    return cv_img

def save_det_json(bboxes_save,labels_save,scores_save, proh_directions_score_save, proh_directions_labels_save,
                      proh_objects_score_save,proh_objects_labels_save, limit_speeds_score_save, limit_speeds_labels_save):
    result = []
    result.append(np.concatenate(bboxes_save,scores_save))
    result.append(proh_directions_score_save)
    result.append(proh_directions_labels_save)
    result.append(proh_objects_score_save)
    result.append(proh_objects_labels_save)
    result.append(limit_speeds_score_save)
    result.append(limit_speeds_labels_save)
    result = np.concatenate(result,dim=-1)

def bbox2result_Tsr(bboxes, labels, num_classes):
    if bboxes.shape[0] == 0:
        # bboxes(4), label_scores(1), cls_attrs(6)
        return [np.zeros((0, 11), dtype=np.float32) for i in range(num_classes)]  
    else:
        return [bboxes[labels == i, :] for i in range(num_classes)]

def listfile(sess, input_name, image_path, save_path_img, save_path_json, score_Tsr_thr, nms_socres,mean,\
    std,resize_num,crop_size,draw_onnx,save_json, num_class):
    img_original = cv2.imread(image_path)
    ori_h,ori_w = img_original.shape[:2]
    crop_img = img_original.copy()[crop_size[0]:crop_size[1], crop_size[2]:crop_size[3], :]
    crop_h, crop_w = crop_img.shape[:2]
    hw_scale = [resize_num[0]/crop_w,resize_num[1]/crop_h,resize_num[0]/crop_w,resize_num[1]/crop_h]

    input = preprocess(crop_img, resize_num, mean, std)
    output = sess.run(None, {input_name: input})

    ### decode Ctrb ###
    Tsr = output[0]
    Tsr_flatten_cls_preds = Tsr[...,:num_class]
    Tsr_flatten_bbox_preds = Tsr[...,num_class:9]
    Tsr_flatten_objectness_preds = Tsr[...,9]
    Tsr_flatten_proh_directions_preds = Tsr[...,10:19]
    Tsr_flatten_proh_objects_preds = Tsr[...,19:23]
    Tsr_flatten_limit_speeds_preds = Tsr[...,23:39]
    
    result_list = []
    for imd_id in range(Tsr.shape[0]):
        Tsr_cls_preds = Tsr_flatten_cls_preds[imd_id]
        Tsr_objectness_preds = Tsr_flatten_objectness_preds[imd_id]
        Tsr_bbox_preds = Tsr_flatten_bbox_preds[imd_id]
        labels = np.argmax(Tsr_cls_preds, axis = -1)
        max_scores = np.max(Tsr_cls_preds, axis = -1)
        
        valid_mask = Tsr_objectness_preds * max_scores >=  score_Tsr_thr
        bboxes = Tsr_bbox_preds[valid_mask]
        scores = max_scores[valid_mask] * Tsr_objectness_preds[valid_mask]
        labels = labels[valid_mask]
        
        proh_directions_preds = Tsr_flatten_proh_directions_preds[imd_id]
        proh_directions_labels = np.argmax(proh_directions_preds, axis = -1)
        proh_directions_labels_valid = proh_directions_labels[valid_mask]
        proh_directions_scores = np.max(proh_directions_preds, axis = -1)
        proh_directions_scores_valid = proh_directions_scores[valid_mask]
        
        proh_objects_preds = Tsr_flatten_proh_objects_preds[imd_id]
        proh_objects_labels = np.argmax(proh_objects_preds, axis = -1)
        proh_objects_labels_valid = proh_objects_labels[valid_mask]
        proh_objects_scores = np.max(proh_objects_preds, axis = -1)
        proh_objects_scores_valid = proh_objects_scores[valid_mask]

        limit_speeds_preds = Tsr_flatten_limit_speeds_preds[imd_id]
        limit_speeds_labels = np.argmax(limit_speeds_preds, axis = -1)
        limit_speeds_labels_valid = limit_speeds_labels[valid_mask]
        limit_speeds_scores = np.max(limit_speeds_preds, axis = -1)
        limit_speeds_scores_valid = limit_speeds_scores[valid_mask]
        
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
        proh_directions_score_save = proh_directions_scores_valid[keep]
        proh_objects_score_save = proh_objects_scores_valid[keep]
        limit_speeds_score_save = limit_speeds_scores_valid[keep]
        proh_directions_labels_save = proh_directions_labels_valid[keep]
        proh_objects_labels_save = proh_objects_labels_valid[keep]
        limit_speeds_labels_save = limit_speeds_labels_valid[keep]
        
        crop_offset_bbox = [crop_size[2] - 0, crop_size[0] - 0, crop_size[2] - 0, crop_size[0] - 0,]
        bboxes_save[:,0] = bboxes_save[:,0] + crop_offset_bbox[0]
        bboxes_save[:,1] = bboxes_save[:,1] + crop_offset_bbox[1]
        bboxes_save[:,2] = bboxes_save[:,2] + crop_offset_bbox[2]
        bboxes_save[:,3] = bboxes_save[:,3] + crop_offset_bbox[3]
        image_file_name = os.path.basename(image_path)

        result = []
        # if len(labels) != 0:        
        if draw_onnx and len(labels) != 0:
            img_draw = draw_img_Tsr(img_original,bboxes_save,labels_save,scores_save,score_tsr_thr,hw_scale, proh_directions_labels_save, proh_objects_labels_save, limit_speeds_labels_save)
            cv2.imwrite(os.path.join(save_path_img, f"results_{image_file_name}"), img_draw)
        if save_json:
            result.append(bboxes_save)
            result.append(np.expand_dims(scores_save, axis=1))
            result.append(np.expand_dims(proh_directions_score_save, axis=1))
            result.append(np.expand_dims(proh_directions_labels_save, axis=1))
            result.append(np.expand_dims(proh_objects_score_save, axis=1))
            result.append(np.expand_dims(proh_objects_labels_save, axis=1))
            result.append(np.expand_dims(limit_speeds_score_save, axis=1))
            result.append(np.expand_dims(limit_speeds_labels_save, axis=1))
            result = np.concatenate(result, axis=-1)
            result_list.append([result, labels_save])
    for det_bboxes, det_labels in result_list:
        result_jsons = {}
        Tsr_results = bbox2result_Tsr(det_bboxes, det_labels, num_class)
        if save_json:
            save_path_pred_json = os.path.join(save_path_json,image_file_name[:-5]+'.json')
            for j in range(len(Tsr_results)):
                class_name = Tsr_id2name[j]
                result_jsons[class_name] = Tsr_results[j].tolist()
            with open(save_path_pred_json, 'w') as f:
                json.dump(result_jsons, f, indent=4)
                    
if __name__ == "__main__":
    checkpoint_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/onnx_file/Tsrqasimplify.onnx"
    save_path = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/work_onnx_DM/Result/Tsr_ONNX/"
    save_path_img = save_path + 'show_img'
    save_path_json = save_path + 'json'
    os.makedirs(save_path_img,exist_ok=True)
    os.makedirs(save_path_json,exist_ok=True)
    draw_onnx = True
    save_json = True

    image_path_dir = "/nas_fsd/wsy_data/code/TSR/dl-framework-2d/data/TSR@001_006/images/"
    val_txt_dir = '/nas_fsd/wsy_data/code/TSR/dl-framework-2d/data/TSR@001_006/val.txt'
    num_class = 5
    score_tsr_thr = 0.45 # Tsr目标大类别置信度
    nms_socres = 0.65 # nms置信度
    mean = np.array([134, 135, 141])
    std = np.array([51, 45, 52])
    resize_num = (640, 224)
    crop_size = [0,1248,0,3840]# y1,y2,x1,x2
    sess = onnxruntime.InferenceSession(checkpoint_path,providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    
    with open(val_txt_dir) as ftxt:
        image_list = [line.strip() for line in ftxt.readlines()]
        for i, image_file_name in enumerate(image_list):
            # if  image_file_name != 'camera-71_270062_1684389537_433333335':
            #     continue
            image_path = os.path.join(image_path_dir,image_file_name+'.jpg')
            listfile(sess, input_name, image_path, save_path_img, save_path_json, score_tsr_thr,nms_socres,mean,std,resize_num,crop_size,draw_onnx,save_json, num_class)

        
