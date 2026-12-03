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
from tlr_map import *
import shutil
from argparse import ArgumentParser

def dump_input(save_name, feature):
    save_feature = feature.astype(np.float32)
    save_feature.tofile(save_name+'.bin')

def data_precess(image_lists, crop_region, resize_region, mean, std):
    keep_image_lists = []
    keep_model_input_lists = []
    for image_list in image_lists:
        image_71 = cv2.imread(image_list[0])
        image_73 = cv2.imread(image_list[1])
        crop_image_71 = image_71[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :]
        crop_image_73 = image_73[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :]
        crop_image_71 = (crop_image_71 - mean) / std
        crop_image_73 = (crop_image_73 - mean) / std
        crop_image_71 = crop_image_71.astype(np.float32)
        crop_image_73 = crop_image_73.astype(np.float32)
        resize_image_71 = cv2.resize(crop_image_71, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
        resize_image_73 = cv2.resize(crop_image_73, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
        concatenated_images = np.concatenate((resize_image_71, resize_image_73), axis=0)  # 在列（宽度方向）上拼接
        keep_model_input_lists.append(concatenated_images)
        keep_image_lists.append([image_71, image_73])
    return keep_model_input_lists, keep_image_lists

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

def decode_tlr2d_output(tlr2d_outputs, args):
    results = []
    for imd_id in range(tlr2d_outputs.shape[0]):
        scale = args.scale_factor[imd_id]
        offset = args.crop_offset[imd_id]
        tlr2d_output = tlr2d_outputs[imd_id]
        Tlr_cls_preds = tlr2d_output[:,:21]
        Tlr_bbox_preds = tlr2d_output[:,21:25]
        Tlr_object_preds = tlr2d_output[:,25]
        Tlr_shape_preds = tlr2d_output[:,26:33]
        Tlr_color_preds = tlr2d_output[:,33:]
        shape_labels = np.argmax(Tlr_shape_preds, axis = -1)
        shape_max_scores = np.max(Tlr_shape_preds, axis = -1)
        color_labels = np.argmax(Tlr_color_preds, axis = -1)
        color_max_scores = np.max(Tlr_color_preds, axis = -1)
        valid_mask = (Tlr_object_preds * shape_max_scores * color_max_scores) >= args.tlr2dshreshold
        Tlr_valid_bboxes = Tlr_bbox_preds[valid_mask]
        Tlr_valid_shape = shape_labels[valid_mask]
        Tlr_valid_shape_scores = shape_max_scores[valid_mask]
        Tlr_valid_color = color_labels[valid_mask]
        Tlr_valid_color_scores = color_max_scores[valid_mask]
        single_labels = Tlr_valid_shape + Tlr_valid_color * 7
        single_scores =  (Tlr_object_preds * shape_max_scores * color_max_scores)[valid_mask]
        tl_x = (Tlr_valid_bboxes[..., 0] - Tlr_valid_bboxes[..., 2] / 2)/scale[0] + offset[0]
        tl_y = (Tlr_valid_bboxes[..., 1] - Tlr_valid_bboxes[..., 3] / 2)/scale[1] + offset[1]
        br_x = (Tlr_valid_bboxes[..., 0] + Tlr_valid_bboxes[..., 2] / 2)/scale[0] + offset[0]
        br_y = (Tlr_valid_bboxes[..., 1] + Tlr_valid_bboxes[..., 3] / 2)/scale[1] + offset[1]
        decode_bboxes_save = np.stack([tl_x,tl_y,br_x,br_y],axis=-1)
        decode_bboxes = np.stack([tl_x,tl_y,br_x,br_y,single_scores],axis=-1)
        keep = nms_plain(decode_bboxes, args.nms_socres)
        bboxes_save = decode_bboxes_save[keep]
        labels_save = single_labels[keep]
        scores_save = single_scores[keep]
        results.append([bboxes_save, labels_save, scores_save])
    return results

def draw_img_tlr(tlr2d_decode_results, keep_image_lists):
    drawed_images = []
    for index, tlr2d_decode_result in enumerate(tlr2d_decode_results):
        image = keep_image_lists[-1][index]
        bboxes = tlr2d_decode_result[0]
        labels = tlr2d_decode_result[1]
        scores = tlr2d_decode_result[2]
        for i in range(len(bboxes)):
            single_bbox = bboxes[i]
            single_label = labels[i]        
            label_name = demo_vis_tlr2d_type_names[int(single_label)]
            x_min,y_min,x_max,y_max = map(int,single_bbox)          
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), demo_color_map_tlr['tlr_bbox'], thickness=3)
            cv2.putText(image, label_name, (x_max+30, y_max+30), cv2.FONT_HERSHEY_SIMPLEX, 1, demo_color_map_tlr['tlr_text'], 3)
        drawed_images.append(image)
    return drawed_images
   
def vis_onnx_image(outputs, keep_image_lists, save_image_path, args):
    tlr2d_output = outputs[0]
    e2etlr_output = outputs[1]

    ### decode tlr2d_output ###
    tlr2d_decode_results = decode_tlr2d_output(tlr2d_output, args)
    cv_images  = draw_img_tlr(tlr2d_decode_results, keep_image_lists)

    ### draw crop region ###
    draw_crop_images = []
    for index, cv_image in enumerate(cv_images):
        y_min, y_max, x_min, x_max = args.crop_region[index]
        print(y_min, y_max, x_min, x_max )
        cv2.rectangle(cv_image, (x_min, y_min), (x_max, y_max), demo_color_map_tlr['crop_region'], thickness=3)
        draw_crop_images.append(cv_image)
    
    ### decode e2e output###
    final_image = cv2.hconcat([draw_crop_images[0], draw_crop_images[1]])

    broadcategory = e2etlr_output[:, :2]
    turn_around = e2etlr_output[:, 2:5]
    left = e2etlr_output[:, 5:8]
    straight = e2etlr_output[:, 8:11]
    right = e2etlr_output[:, 11:]

    e2e_output = [broadcategory, turn_around, left, straight, right]
    vis_postion_y = 1300
    for index, output in enumerate(e2e_output):
        vis_postion_y = vis_postion_y + 150
        e2e_type_name = e2e_type_names[index]
        e2e_type_id2name = e2e_type_id2names[index]
        if index == 0:
            text_info = e2e_type_name +'_score: '+ str(round(output[0][0].item(),4)) + " , " + str(round(output[0][1].item(),4))  + "  " + \
                        e2e_type_id2name[int( np.argmax(output, axis = -1))]
        elif index != 4:
            text_info = e2e_type_name +'_score: '+ str(round(output[0][0].item(),4)) + " , " + str(round(output[0][1].item(),4))  + "  " +  str(round(output[0][2].item(),4))  + " " + \
                e2e_type_id2name[int(np.argmax(output, axis = -1))]
        else:
            right_score = np.max(right, axis = -1)
            if right_score < args.e2etlrrightshreshold:
                text_info = e2e_type_name +'_score: '+ str(round(output[0][0].item(),4)) + " , " + str(round(output[0][1].item(),4))  + "  " +  str(round(output[0][2].item(),4))  + " " + \
                    e2e_type_id2name[-1]
            else:
                text_info = e2e_type_name +'_score: '+ str(round(output[0][0].item(),4)) + " , " + str(round(output[0][1].item(),4))  + "  " +  str(round(output[0][2].item(),4))  + " " + \
                    e2e_type_id2name[int(np.argmax(output, axis = -1))]

        cv2.putText(final_image, text_info, (500,vis_postion_y), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 0, 255), 5)
    cv2.imwrite(save_image_path, final_image)

def onnx_inference(sess, query, keep_image_lists):
    pre_query = None
    for index, input_images in enumerate(keep_image_lists):
        if index == 0:
            pre_query = query
            input_image_name = sess.get_inputs()[0].name
            input_pre_query_name = sess.get_inputs()[1].name
            input_query_name = sess.get_inputs()[2].name
            output  = sess.run(None, {input_image_name: input_images, input_pre_query_name: pre_query, input_query_name: query})
            pre_query = output[-1]
        else:
            input_image_name = sess.get_inputs()[0].name
            input_pre_query_name = sess.get_inputs()[1].name
            input_query_name = sess.get_inputs()[2].name
            output  = sess.run(None, {input_image_name: input_images, input_pre_query_name: pre_query, input_query_name: query})
            pre_query = output[-1]
    return output

def dump_output(args, features):
    for index, feature in enumerate(features):
        save_name = args.save_output_name[index]
        save_output_path = os.path.join(args.save_path, save_name)
        feature.tofile(save_output_path + '.bin')

def listfile(sess, args):
    # inference data info
    image_71_path = os.path.join(args.data_root, 'image_71', '1690085148.799999952.jpg')
    image_73_path = os.path.join(args.data_root, 'image_73', '1690085148.799999714.jpg')
    shutil.copy(image_71_path, args.save_path)
    shutil.copy(image_73_path, args.save_path)

    seqimg_paths = [[image_71_path, image_73_path]]
    query_weight = np.fromfile(args.query_weight_path, dtype=np.float32).reshape(1,2,256)
    keep_model_input_lists, keep_image_lists = data_precess(seqimg_paths, args.crop_region, args.resize_region, args.mean, args.std)
    
    # save process data result
    save_process_data_path = os.path.join(args.save_path, args.save_process_image_name[0])
    dump_input(save_process_data_path, keep_model_input_lists[0])
    
    # onnx inference
    output = onnx_inference(sess, query_weight, keep_model_input_lists)
    save_image_path = os.path.join(args.save_path, 'model_inference_result.jpg')
    vis_onnx_image(output, keep_image_lists, save_image_path, args)    
    dump_output(args, output)
    
def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    ### make args ###
    args = parse_args()
    
    ### set input info ###
    args.onnx_path = '/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_mutilhead_sequence_1.6/simplifytlrsequence.onnx'
    args.query_weight_path = '/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_mutilhead_sequence_1.6/query.bin'
    args.data_root = "/nas_fsd/wsy_data/code/Tlr_Sequence/model_inference_result/orin_data/"

    ### set output info ###
    args.save_path = "/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_mutilhead_sequence_1.6"
    os.makedirs(args.save_path, exist_ok=True)
    args.save_process_image_name = ['image']
    args.save_output_name = ['tlr2d_output', 'e2etlr_output', 'e2etlr_hidden_output']
    
    ### set data process info ###
    args.crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    args.resize_region = [1440, 480]
    args.mean = np.array([134, 135, 141])
    args.std = np.array([51, 45, 52])
    args.scale_factor = [(args.resize_region[0] / (args.crop_region[0][3] - args.crop_region[0][2]),
                        args.resize_region[1] / (args.crop_region[0][1] - args.crop_region[0][0]), 
                        args.resize_region[0] / (args.crop_region[0][3] - args.crop_region[0][2]), 
                        args.resize_region[1] / (args.crop_region[0][1] - args.crop_region[0][0])),
                        (args.resize_region[0] / (args.crop_region[1][3] - args.crop_region[1][2]), 
                        args.resize_region[1] / (args.crop_region[1][1] - args.crop_region[1][0]),
                        args.resize_region[0] / (args.crop_region[1][3] - args.crop_region[1][2]), 
                        args.resize_region[1] / (args.crop_region[1][1] - args.crop_region[1][0]),
                        )] # 71(x,y,x,y),73(x,y,x,y)

    args.crop_offset = [[args.crop_region[0][2], args.crop_region[0][0], args.crop_region[0][2], args.crop_region[0][0]], 
            [args.crop_region[1][2], args.crop_region[1][0], args.crop_region[1][2], args.crop_region[1][0]]] # x1 y1 x1 y1
    
    ### set onnx model info ### 
    sess = onnxruntime.InferenceSession(args.onnx_path, providers=["CPUExecutionProvider"])
    args.onnx_input_name = sess.get_inputs()[0].name
    args.tlr2dshreshold = 0.45
    args.nms_socres = 0.65
    args.e2etlrrightshreshold = 0.8
    listfile(sess, args)
