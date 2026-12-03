import os
import cv2
import numpy as np
import json
import onnxruntime
from tqdm import tqdm
from tlr_map import *
from tlr_tools_utils import *
from tlr_tools_utils_v2 import *
from argparse import ArgumentParser
import multiprocessing
import sys
import time
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../projects_2d/mmdet2d_plugin/core/evalution")))
from eval_e2etlrv5 import e2etlr_acc, e2etlr_precision_recall_f1
from eval_e2etlr2d_v1 import *
from glob import glob
sys.path.pop()


def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

def save_bad_pre(arg, result_jsons_path, save_path):
    
    def result_jsons_max(value, threshold):
        return threshold if value >= threshold else (value + 1)
    
    with open(result_jsons_path, 'r') as file:
        result_jsons = json.load(file)
    
    # write bad_result_json
    bad_pre_results = []
    for index, result in enumerate(result_jsons):
        compare_dict = {}
        temporal_frame_index = result["temporal_frame_index"]
        label_range = result["label_range"]

        broadcategory_pred_name = result['broadcategory_info']['broadcategory_pred_name']
        broadcategory_label = result['broadcategory_info']['broadcategory_label']
        compare_broadcategory = (broadcategory_pred_name == broadcategory_label)
        compare_dict[broadcategory_label + '-broadcategory_label'] = compare_broadcategory
        
        turn_around_pred_name = result['turn_around_info']['turn_around_pred_name']
        turn_around_label = result['turn_around_info']['turn_around_label']
        compare_turn_around = (turn_around_pred_name == turn_around_label)
        compare_dict[turn_around_label + '-turn_around_label'] = compare_turn_around
        
        left_pred_name = result['left_info']['left_pred_name']
        left_label = result['left_info']['left_label']
        compare_left= (left_pred_name == left_label)
        compare_dict[left_label + '-left_label'] = compare_left
        
        straight_pred_name = result['straight_info']['straight_pred_name']
        straight_label = result['straight_info']['straight_label']
        compare_straight = (straight_pred_name == straight_label)
        compare_dict[straight_label + '-straight_label'] = compare_straight
        
        right_pred_name = result['right_info']['right_pred_name']
        right_label = result['right_info']['right_label']
        compare_right = (right_pred_name == right_label)
        compare_dict[right_label + '-right_label'] = compare_right

        if temporal_frame_index != 'start_frame':
            if args.distance_ranges[0] <= label_range < args.distance_ranges[1]:
                continue
                # for label, compare in compare_dict.items():
                #     if label.split('-')[0] == 'ignore':
                #         compare_dict.pop(label)
                # if False in compare_dict.values():
                #     for i in range(max(0, (index - args.interval_frame)), result_jsons_max((index + args.interval_frame), len(result_jsons))):
                #         result_jsons[index]["bad_img"] = True
                #         if result_jsons[i] not in bad_pre_results:
                #             bad_pre_results.append(result_jsons[i])
            elif args.distance_ranges[1] <= label_range < args.distance_ranges[2]:
                for label, compare in compare_dict.items():
                    if label.split('-')[0] == 'ignore':
                        compare_dict.pop(label)
                if False in compare_dict.values():
                    for i in range(max(0, (index - args.interval_frame)), result_jsons_max((index + args.interval_frame), len(result_jsons))):
                        result_jsons[index]["bad_img"] = True
                        if result_jsons[i] not in bad_pre_results:
                            bad_pre_results.append(result_jsons[i])

            elif args.distance_ranges[2] <= label_range < args.distance_ranges[3]:
                if not compare_broadcategory:
                    for i in range(max(0, (index - args.interval_frame)), result_jsons_max((index + args.interval_frame), len(result_jsons))):
                        result_jsons[index]["bad_img"] = True
                        if result_jsons[i] not in bad_pre_results:
                            bad_pre_results.append(result_jsons[i])
            elif args.distance_ranges[3] <= label_range <= args.distance_ranges[4]:
                if not compare_broadcategory:
                    for i in range(max(0, (index - args.interval_frame)), result_jsons_max((index + args.interval_frame), len(result_jsons))):
                        result_jsons[index]["bad_img"] = True
                        if result_jsons[i] not in bad_pre_results:
                            bad_pre_results.append(result_jsons[i])      

    with open(save_path, 'w') as json_file:
        json_file.write(json.dumps(bad_pre_results))


     # draw bad_result_img
    if args.save_bad_img:
        print('----begin_save_bad_img----')
        for bad_pre_result in tqdm(bad_pre_results):
            temporal_frame_index = bad_pre_result['temporal_frame_index']
            frame_index = bad_pre_result['frame_index'] 
            bc_pred_name = bad_pre_result["broadcategory_info"]["broadcategory_pred_name"]
            bc_label = bad_pre_result["broadcategory_info"]["broadcategory_label"]
            ta_pred_name = bad_pre_result["turn_around_info"]["turn_around_pred_name"]
            ta_label= bad_pre_result["turn_around_info"]["turn_around_label"]
            lf_pred_name= bad_pre_result["left_info"]["left_pred_name"]
            lf_label= bad_pre_result["left_info"]["left_label"]
            st_pred_name= bad_pre_result["straight_info"]["straight_pred_name"]
            st_label= bad_pre_result["straight_info"]["straight_label"]
            ri_pred_name= bad_pre_result["right_info"]["right_pred_name"]
            ri_label= bad_pre_result["right_info"]["right_label"]
            label_range = bad_pre_result["label_range"]

            front_img_path = bad_pre_result['label_path']
            fishfront_img_path = bad_pre_result['label_path_sub']
            front_img = cv2.imread(os.path.join(args.e2e_data_root, front_img_path[1:]))
            fishfront_img = cv2.imread(os.path.join(args.e2e_data_root, fishfront_img_path[1:]))

            front_crop_regions = args.crop_regions[0]
            cv2.rectangle(front_img, (front_crop_regions[2], front_crop_regions[0]), (front_crop_regions[3], front_crop_regions[1]), demo_color_map_tlr['tlr_bbox'], thickness=3)
            fishfront_crop_regions = args.crop_regions[1]
            cv2.rectangle(fishfront_img, (fishfront_crop_regions[2], fishfront_crop_regions[0]), (fishfront_crop_regions[3], fishfront_crop_regions[1]), demo_color_map_tlr['tlr_bbox'], thickness=3)

            save_image = cv2.hconcat([front_img, fishfront_img])

            img_txt_infos = []
            text_info = 'frame: ' +  str(temporal_frame_index) + " , index: " + str(frame_index) + " , label_range: " +  str("{:.2f}".format(label_range))
            img_txt_infos.append(text_info)
            text_info = 'Have or not light: ' +  str(bc_pred_name) + " , label: " + str(bc_label)
            img_txt_infos.append(text_info)
            text_info = 'turn around: ' + str(ta_pred_name) + " , label " + str(ta_label)
            img_txt_infos.append(text_info)
            text_info = 'left: '+ str(lf_pred_name) + " , label " + str(lf_label)
            img_txt_infos.append(text_info)
            text_info = 'straight: ' + str(st_pred_name) + " , label " + str(st_label)
            img_txt_infos.append(text_info)
            text_info = 'right: ' + str(ri_pred_name) + " , label " + str(ri_label)
            img_txt_infos.append(text_info)
            if "bad_img" in bad_pre_result:
                text_info = "bad_img"
                img_txt_infos.append(text_info)
                cv2.putText(save_image, img_txt_infos[6], (200,1400), cv2.FONT_HERSHEY_SIMPLEX, 4,  (0, 0, 255), 8) 
            cv2.putText(save_image, img_txt_infos[0], (200,1600), cv2.FONT_HERSHEY_SIMPLEX, 4,  (255, 0, 255), 4)
            cv2.putText(save_image, img_txt_infos[1], (200,1800), cv2.FONT_HERSHEY_SIMPLEX, 4,  (0, 255, 0), 4)
            cv2.putText(save_image, img_txt_infos[2], (200,2000), cv2.FONT_HERSHEY_SIMPLEX, 4,  (255, 255, 0), 4)
            cv2.putText(save_image, img_txt_infos[3], (4000,1600), cv2.FONT_HERSHEY_SIMPLEX, 4,  (255, 255, 0), 4)
            cv2.putText(save_image, img_txt_infos[4], (4000,1800), cv2.FONT_HERSHEY_SIMPLEX, 4,  (255, 255, 0), 4)
            cv2.putText(save_image, img_txt_infos[5], (4000,2000), cv2.FONT_HERSHEY_SIMPLEX, 4,  (255, 255, 0), 4)
            image_save_dir_path = os.path.dirname(save_path).replace('/clear', '/bad_img')
            os.makedirs(image_save_dir_path, exist_ok=True)
            image_save_path = os.path.join(image_save_dir_path, str(front_img_path).split('/')[-1])
            cv2.imwrite(image_save_path, save_image)
    




if __name__ == "__main__":
    args = parse_args()
    args.eval_results_dir = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/cqy/cloud_training/Tlr_Sequence/data_eval_0814_old'
    args.eval_results_dirname = 'label_data_tlr_orin_tigger'
    args.e2e_data_root = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/cqy/cloud_training/Tlr_Sequence/data/Hozon_Dataset'
    args.e2e_bad_data_dir_thresh = 50
    args.crop_regions = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    args.distance_ranges = [-2, 0, 120, 260, 1998]
    args.interval_frame = 5
    args.save_bad_img = True

    date_dict = {}
    date_select_dirs = []
    data_dir_list = os.listdir(os.path.join(args.eval_results_dir, (args.eval_results_dirname + '_eval')))
    data_dir_list.sort()
    for date_dir in data_dir_list:
        date = date_dir.split('_')[2]
        date_dict[date] = 0
    for date_dir in data_dir_list:
        date = date_dir.split('_')[2]
        date_dict[date] += 1
        if date_dict[date] > 2:
            continue
        else:
            date_select_dirs.append(date_dir)
    eval_results_json_list_all = []
    for date_select_dir in date_select_dirs:
        eval_results_json_list = glob(os.path.join(args.eval_results_dir, '*', date_select_dir, '*', 'clear', '*clear.json'))
        eval_results_json_list.sort()
        eval_results_json_list_all.extend(eval_results_json_list)
    
    # count = 0
    for eval_results_json in tqdm(eval_results_json_list_all):
        bad_result_json_path = eval_results_json.replace(args.eval_results_dir.split('/')[-1], args.eval_results_dir.split('/')[-1] + '_bad_img')
        os.makedirs(os.path.dirname(bad_result_json_path), exist_ok=True)
        bad_result_json = bad_result_json_path.replace('.json', '_bad.json')
        save_bad_pre(args, eval_results_json, bad_result_json)
        # count += 1
        # if args.save_bad_img:
        #     if count == args.e2e_bad_data_dir_thresh:
        #         break