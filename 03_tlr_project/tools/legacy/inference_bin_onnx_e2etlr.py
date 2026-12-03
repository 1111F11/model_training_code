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
from vis_feature_map_utils import *
from e2e_tlr_map import *


vis_type_names = ['broadcategory', 'turn_around', 'left', 'straight']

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

def onnx_inference(sess, input_name, query, keep_image_lists):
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
        
def vis_onnx_image(outputs, keep_image_lists, save_image_path):
    image_71 = keep_image_lists[-1][0]
    image_73 = keep_image_lists[-1][1]
    final_image = cv2.hconcat([image_71, image_73])
    vis_postion_y =  1300
    for index, output in enumerate(outputs[:-1]):
        vis_postion_y = vis_postion_y + 150
        vis_type_name = vis_type_names[index]
        type_name = type_names[index]
        if index ==0 :
            text_info = vis_type_name +'_score: '+ str(round(output[0][0].item(),4)) + " , " + str(round(output[0][1].item(),4))  + "  " + \
                        type_name[int( np.argmax(output, axis = -1))]
        else:
            text_info = vis_type_name +'_score: '+ str(round(output[0][0].item(),4)) + " , " + str(round(output[0][1].item(),4))  + "  " +  str(round(output[0][2].item(),4))  + " " + \
                type_name[int(np.argmax(output, axis = -1))]
        # print(text_info)
        # print(vis_postion_y)
        cv2.putText(final_image, text_info, (500,vis_postion_y), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 0, 255), 5)
    cv2.imwrite(save_image_path, final_image)

    

    

def listfile(sess, input_name, query_weight_path, data_root, json_path, save_path, crop_region, resize_region, mean, std, extract_frame_model):
    with open(json_path, 'r') as json_file:
        json_infos = json.load(json_file)
        
    query_weight = np.fromfile(query_weight_path, dtype=np.float32).reshape(1,1,256)
    sequence_lists = m_second_frame_extraction(json_infos, extract_frame_model)
    data_infos = load_annotations(sequence_lists, data_root)
    for data_info in data_infos:
        seqimg_pahts = data_info['seqimgs']
        seqimgsname = data_info['seqimgsname']
        print(seqimgsname)
        seqlabels = data_info['seqlabels']
        keep_model_input_lists, keep_image_lists = data_precess(seqimg_pahts, crop_region, resize_region, mean, std)
        output = onnx_inference(sess, input_name, query_weight, keep_model_input_lists)
        save_image_path = os.path.join(save_path, seqimgsname[:-4] + 'jpg')
        vis_onnx_image(output, keep_image_lists, save_image_path)
        
        
        
    


if __name__ == "__main__":
    onnx_path = '/nas_fsd/wsy_data/code/Tlr_Sequence/model_inference_result/onnx_file/simplifye2e_tlr_base.onnx'
    query_weight_path = '/nas_fsd/wsy_data/code/Tlr_Sequence/model_inference_result/onnx_file/query_weight.bin'
    data_root = "/nas_fsd/wsy_data/code/Tlr_Sequence/data/Hozon_Dataset/labeled_data_tlr/Continuous_data_tlr_EP40-0S-41_20230723_114443_merge/"
    json_path = data_root + 'Continuous_data_tlr_EP40-0S-41_20230723_114443_merge.json'
    save_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/model_inference_result/"
    save_folder_name = "e2etlr_onnx_base"
    save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(save_path, exist_ok=True)
    
    
    
    sess = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    # sess = None
    # input_name = None
    
    crop_region = [[0, 1280, 0, 3840], [0, 1280, 0, 3840]]
    resize_region = [1920, 640]
    mean = np.array([134, 135, 141])
    std = np.array([51, 45, 52])
    extract_frame_model = ['m_second_frame_extraction', 5, 1000]
    
    
    listfile(sess, input_name, query_weight_path, data_root, json_path, save_path, crop_region, resize_region, mean, std ,extract_frame_model)

