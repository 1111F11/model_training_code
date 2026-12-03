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

#  (0, 255, 0) 绿色
# (255, 255, 0) 黄色

color_map_arrow = {
    'arrow_point': (0, 255, 0),
    'arrow_bbox': (0, 0, 255),
    'arrow_text': (0, 255, 0),
    'ctrb_point': (255, 0, 0),
    'ctrb_bbox': (0, 0, 255),
    'ctrb_text': (0, 255, 0),
}

Ctrb_name = ['circle','trianle','rectanle', 'bumper']
Arrow_name = ['straight','straight_left','left', 'right', 'straight_right', 'turn_around', 'straight_turn_around', 'left_turn_around', 'left_right', 'left_flow', 'right_flow', 'three_direction']


def get_timestr():
    cur_time = datetime.datetime.now()
    cur_time_str = '{}-{}-{}-{}-{}'.format(cur_time.year, 
        cur_time.month, cur_time.day, cur_time.hour, cur_time.minute)
    return cur_time_str

def inference_frame(cv_img, model, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, corner_Arrow_flag_index):
    def show_Ctrb_result(results):
        for label in range(len(results)):
            for result in results[label]:
                bbox = result[:4]
                xmin, ymin, xmax, ymax = list(map(int, bbox))
                conf_score = result[4]
                if conf_score >score_Ctrb_thr:
                    cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_arrow['ctrb_bbox'], thickness=2) 
                    label_name = Ctrb_name[label]
                    label_info = label_name + "#" + f"{conf_score:.2f}*"
                    cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_map_arrow['ctrb_text'], 2)

                strat_index = 5 # bbox label_score
                end_index = strat_index + corner_Ctrb_flag_index
                flatten_corner_flags = result[strat_index:end_index]
                strat_index = end_index
                flatten_corner_cords = result[strat_index:]
                valid_corner_flags = flatten_corner_flags * conf_score >= corner_Ctrb_flag_thr
                corner_cords_x = flatten_corner_cords[0::2][valid_corner_flags]
                corner_cords_y = flatten_corner_cords[1::2][valid_corner_flags]
                assert len(corner_cords_x) == len(corner_cords_y)
                for point in zip(corner_cords_x,corner_cords_y):
                    cv2.circle(cv_img, tuple(np.array(point,dtype=np.int32)), 4, color_map_arrow['ctrb_point'], thickness=-1)

    def show_Arrow_result(results):
        for label in range(len(results)):
            for result in results[label]:
                bbox = result[:4]
                xmin, ymin, xmax, ymax = list(map(int, bbox))
                conf_score = result[4]
                if conf_score >score_Arrow_thr:
                    cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_arrow['arrow_bbox'], thickness=2) 
                    label_name = Arrow_name[label]
                    label_info = label_name + "#" + f"{conf_score:.2f}*"
                    cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_map_arrow['arrow_text'], 2)
                strat_index = 5 # bbox label_score
                end_index = strat_index + corner_Arrow_flag_index
                flatten_corner_flags = result[strat_index:end_index]
                strat_index = end_index
                flatten_corner_cords = result[strat_index:]
                valid_corner_flags = flatten_corner_flags * conf_score >= corner_Arrow_flag_thr
                corner_cords_x = flatten_corner_cords[0::2][valid_corner_flags]
                corner_cords_y = flatten_corner_cords[1::2][valid_corner_flags]
                assert len(corner_cords_x) == len(corner_cords_y)
                for point in zip(corner_cords_x,corner_cords_y):
                    cv2.circle(cv_img, tuple(np.array(point,dtype=np.int32)), 4, color_map_arrow['arrow_point'], thickness=-1)

    results = inference_detector(model, cv_img)
    Ctrb_result = results['Ctrb']
    show_Ctrb_result(Ctrb_result[0])
    Arrow_result = results['Arrow']
    show_Arrow_result(Arrow_result[0])
    return cv_img

def listfile(image_dir, model, save_path, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, corner_Arrow_flag_index):
    image_dir_list = os.listdir(image_dir)
    shuffle(image_dir_list)
    for i, image_file_name in enumerate(image_dir_list):
        # if i%10==0:
        #     continue
        image_path = os.path.join(image_dir,image_file_name)
        cv_img = cv2.imread(image_path)
        cv_img = inference_frame(cv_img, model, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, corner_Arrow_flag_index)
        cv2.imwrite(os.path.join(save_path, f"results_{image_file_name}"), cv_img)

if __name__ == "__main__":
    image_path = "/root/wsy/dl-framework-2d/data/loc_element_kpt_ARROW_CLEAN_CROP73@2023-5-8-10-57/val/images"
    config_path = "/root/wsy/dl-framework-2d/projects_2d/configs/element/yolo_base_element_hozon.py"
    # checkpoint_path = "/root/wsy/dl-framework-2d/work_dirs/element_20230423_CTRB_Arrow_ALL@2023-4-22-17-53_onlyArrow/latest.pth"
    checkpoint_path = "/root/wsy/dl-framework-2d/work_dirs/element#20230509#ARROW_CTRB_CLEAN_CROP73#Mutil_scale_SGD/latest.pth"
    save_path = "/root/wsy/dl-framework-2d/work/vis_result"
    time_str = get_timestr()
    save_folder_name = "ARROW_CTRB_CLEAN_CROP73#Mutil_scale_SGD" + '@' + time_str
    save_path = os.path.join(save_path,save_folder_name)
    score_Ctrb_thr = 0.4 # CTRB目标类别置信度
    corner_Ctrb_flag_thr = 0.4 # CTRB角点类别置信度
    score_Arrow_thr = 0.1 # ARROW目标类别置信度
    corner_Arrow_flag_thr = 0.4 # ARROW角点类别置信度
    corner_Ctrb_flag_index = 7
    corner_Arrow_flag_index = 21
    os.makedirs(save_path,exist_ok=True)
    model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    listfile(image_path, model, save_path, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, corner_Arrow_flag_index)
