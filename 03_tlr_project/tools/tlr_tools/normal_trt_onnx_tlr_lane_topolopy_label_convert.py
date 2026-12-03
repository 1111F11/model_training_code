import os
import cv2
import numpy as np
import json
import onnxruntime
from tqdm import tqdm
from tlr_map import *
from tlr_tools_utils import *
from argparse import ArgumentParser
import multiprocessing
import sys
import time
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict

def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

def replace_label(label_info_dict_lists):
    keep_label_info_dict_lists = []
    num_label = len(label_info_dict_lists)
    for index, label_info in enumerate(label_info_dict_lists):
        temporal_frame_index = label_info['result_temporal_frame_index']
        if temporal_frame_index is None:
            flag_frame = False
            for start_index in range(1,3):
                if (index+start_index) < num_label:
                    if label_info_dict_lists[index + start_index]['result_temporal_frame_index'] == 'start_frame':
                        label_info['result_label_info'] = label_info_dict_lists[index+start_index]['result_label_info']
                        flag_frame = True
                        break
        keep_label_info_dict_lists.append(label_info)
    return keep_label_info_dict_lists

def check_label(label_info_dict_lists):
    novalid_num = 0
    for index, value in enumerate(label_info_dict_lists):
        if value['result_temporal_frame_index'] is None and value['result_label_info'] is None:
            novalid_num += 1
            # print(label_info_dict_lists[index -10 : index+10])
    print('novalid_num is ', novalid_num)
# 从所有的预测结果中找到一个连续片段的数据
def find_near_file(near_file_name, temp_label_info_dict_lists):
    near_label_file_lists = []
    for value in temp_label_info_dict_lists:
        result_label_path = value['result_label_path']
        prefix_path, _ = result_label_path.split('camera-71')[0], result_label_path.split('camera-71')[1]
        if prefix_path == near_file_name:
            image_71 = os.path.basename(value['result_label_path'])
            value['image_71'] = image_71
            near_label_file_lists.append(value)
    return near_label_file_lists

def label_format(json_infos, label_lists):
    ### 将推理结果中的label_info赋值给原始label json中 ###
    assert len(json_infos) == len(label_lists)
    json_infos_add_label_list = []
    for json_info in json_infos:
        json_infos_add_label = dict()
        image_71_name = json_info['image_71']
        image_73_name = json_info['image_73']
        json_info_label = None
        for label_list in label_lists:
            label_image_71_name = label_list['image_71']
            if label_image_71_name == image_71_name:
                json_info_label = label_list['result_label_info']
        json_infos_add_label['image_71'] = image_71_name
        json_infos_add_label['image_73'] = image_73_name
        json_infos_add_label['label_info'] = json_info_label
        json_infos_add_label_list.append(json_infos_add_label)
    json_infos_add_label_list.sort(key=lambda x: x['image_71'])

    ### 使用label_info切分连续片段 ###
    grouped_by_label = defaultdict(list)
    # 遍历列表，根据 label_info 分组
    for info in json_infos_add_label_list:
        label = info['label_info']
        # 确保 label 是可哈希的，如果它是列表或其他复杂类型，可以进行转换
        if isinstance(label, list):
            label = tuple(label)  # 将列表转换为元组
        elif not isinstance(label, (str, int, float, tuple)):
            label = str(label)  # 将复杂对象转换为字符串
        grouped_by_label[label].append(info)
    grouped_by_labels = dict(grouped_by_label)
    
    ### 将切分完的数据转变为e2e的格式 ###
    e2etlr_info_dict_list = []
    e2etlr_info_title = "[{'arrow_turn_around': 'red'}, {'arrow_left': 'red'}, {'arrow_straight': 'green'}, {'arrow_right': 'ignore'}]"
    for grouped_by_label_key, grouped_by_label_values in grouped_by_labels.items():
        e2etlr_info_dict = {}
        e2etlr_info_dict[e2etlr_info_title] = []
        for grouped_by_label_value in grouped_by_label_values:
            grouped_by_label_value['json_name'] = grouped_by_label_value['image_71'].replace(".jpg",'.json')
            e2etlr_info_dict[e2etlr_info_title].append(grouped_by_label_value)
        if grouped_by_label_value['label_info'] is None:
            continue
        elif grouped_by_label_value['label_info'][0] == 'unempty':
            e2etlr_info_dict['label_info'] = [grouped_by_label_value['label_info'][1], grouped_by_label_value['label_info'][2], \
                grouped_by_label_value['label_info'][3],grouped_by_label_value['label_info'][4]] 
        else:
            e2etlr_info_dict['label_info'] = 'empty'
        e2etlr_info_dict_list.append(e2etlr_info_dict)
    return e2etlr_info_dict_list

def label_combine(temp_label_info_dict_lists, args):
    with open(args.ori_label_json_path, 'r') as fjson:
        json_infos = json.load(fjson)
        # data_paths = json_infos['eval_model']
        data_paths = json_infos['train_model']
        for data_path in data_paths:
            ann_file = os.path.join(args.ori_label_root_path, data_path[0], data_path[1])
            with open(ann_file, 'r') as f:
                single_json_infos = json.load(f)
                near_file_name = '/topology_data/laji_file/' + data_path[0] + "/"
                near_label_file_lists = find_near_file(near_file_name, temp_label_info_dict_lists)
                e2etlr_info_list = label_format(single_json_infos, near_label_file_lists)
                anno_file_basename = os.path.basename(ann_file)
                anno_file_path = os.path.dirname(ann_file)
                new_anno_file_basename = anno_file_basename.replace('tlr', 'e2etlr')
                with open(os.path.join(anno_file_path, new_anno_file_basename), 'w') as json_file:
                    json.dump(e2etlr_info_list, json_file, indent=4)
                
def convert_label(args):
    ### 获取模型推理完的结果 ###
    label_info_dict_lists = []
    inference_label_lists = os.listdir(args.inference_label_path)
    for inference_label in inference_label_lists:
        label_path = os.path.join(args.inference_label_path, inference_label)
        with open(label_path, 'r') as f:
            inference_label_infos = json.load(f)
            for inference_label_info in inference_label_infos:
                for sub_index, sub_inference_label_info in enumerate(inference_label_info):
                    label_info_dict = {}
                    result_label_path = sub_inference_label_info['label_path']
                    result_temporal_frame_index = sub_inference_label_info['temporal_frame_index']
                    if 'broadcategory_info' in sub_inference_label_info:
                        result_label_info = [sub_inference_label_info['broadcategory_info']['broadcategory_pred_name'], 
                            sub_inference_label_info['turn_around_info']['turn_around_pred_name'], sub_inference_label_info['left_info']['left_pred_name'], 
                            sub_inference_label_info['straight_info']['straight_pred_name'],sub_inference_label_info['right_info']['right_pred_name']] 
                    else:
                        result_label_info = None
                    label_info_dict['result_label_path'] = result_label_path
                    label_info_dict['result_temporal_frame_index'] = result_temporal_frame_index
                    label_info_dict['result_label_info'] = result_label_info
                    label_info_dict_lists.append(label_info_dict)
    ### 将开始帧 或者 没有推理的帧 添加推理结果 ###
    temp_label_info_dict_lists = replace_label(label_info_dict_lists)
    ### 检查没有结果的帧 ###
    check_label(temp_label_info_dict_lists)
    ### 将结果转化为e2etlr格式
    label_combine(temp_label_info_dict_lists, args)


if __name__ == "__main__":
    ### make args ###
    args = parse_args()
    args.inference_label_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/evalution_file/label_data_tlr_lane_train_trt_mode_simplifytlrsequence/e2e_json_results'
    args.ori_label_root_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/topology_data/laji_file'
    args.ori_label_json_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/topology_data/laji_file/anno_image_bevlane_baidu/label_data_tlr_lane_test.json'
    convert_label(args)

