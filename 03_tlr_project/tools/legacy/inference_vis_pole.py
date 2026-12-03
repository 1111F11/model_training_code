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
    'pole_point': (255, 0, 0),
    'pole_bbox': (0, 0, 255),
    'pole_text': (0, 255, 0),
}

Ctrb_name = ['circle','trianle','rectanle', 'bumper']
Arrow_name = ['straight','straight_left','left', 'right', 'straight_right', 'turn_around', 'straight_turn_around', 'left_turn_around', 'left_right', 'left_flow', 'right_flow', 'three_direction']
pole_name = ['pole']


def get_timestr():
    cur_time = datetime.datetime.now()
    cur_time_str = '{}-{}-{}-{}-{}'.format(cur_time.year, 
        cur_time.month, cur_time.day, cur_time.hour, cur_time.minute)
    return cur_time_str

def inference_frame(cv_img, model, score_pole_thr, corner_pole_flag_thr, corner_pole_flag_index):
    def show_pole_result(results):
        for label in range(len(results)):
            for result in results[label]:
                bbox = result[:4]
                xmin, ymin, xmax, ymax = list(map(int, bbox))
                conf_score = result[4]
                if conf_score >score_pole_thr:
                    cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax), color_map_arrow['pole_bbox'], thickness=2) 
                    label_name = pole_name[label]
                    label_info = label_name + "#" + f"{conf_score:.2f}*"
                    cv2.putText(cv_img, label_info, (xmin+1, ymin+1), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_map_arrow['pole_text'], 2)

                strat_index = 5 # bbox label_score
                end_index = strat_index + corner_pole_flag_index
                flatten_corner_flags = result[strat_index:end_index]
                strat_index = end_index
                flatten_corner_cords = result[strat_index:]
                valid_corner_flags = flatten_corner_flags * conf_score >= corner_pole_flag_thr
                corner_cords_x = flatten_corner_cords[0::2][valid_corner_flags]
                corner_cords_y = flatten_corner_cords[1::2][valid_corner_flags]
                assert len(corner_cords_x) == len(corner_cords_y)
                for point in zip(corner_cords_x,corner_cords_y):
                    cv2.circle(cv_img, tuple(np.array(point,dtype=np.int32)), 4, color_map_arrow['pole_point'], thickness=-1)

    results = inference_detector(model, cv_img)
    pole_result = results['Pole']
    show_pole_result(pole_result[0])
    return cv_img

def listfile(image_dir, model, save_path,score_pole_thr, corner_pole_flag_thr, corner_pole_flag_index):
    image_dir_list = os.listdir(image_dir)
    shuffle(image_dir_list)
    for i, image_file_name in enumerate(image_dir_list):
        # if i%10==0:
        #     continue
        # if image_file_name != 'camera-71_231557_1670059019_33333275.jpg':
        #     continue
        image_path = os.path.join(image_dir,image_file_name)
        cv_img = cv2.imread(image_path)
        cv_img = inference_frame(cv_img, model, score_pole_thr, corner_pole_flag_thr, corner_pole_flag_index)
        cv2.imwrite(os.path.join(save_path, f"results_{image_file_name}"), cv_img)

if __name__ == "__main__":
    image_path = "/root/wsy/workspace/TSR/dl-framework-2d/data/POLE_CLEAN_CROP73@2023-6-6-14-36/val/images"
    config_path = "/root/wsy/workspace/TSR/dl-framework-2d/projects_2d/configs/Tsr_Pole/yolo_base_pole_hozon.py"
    # checkpoint_path = "/root/wsy/dl-framework-2d/work_dirs/element_20230423_CTRB_Arrow_ALL@2023-4-22-17-53_onlyArrow/latest.pth"
    checkpoint_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_dirs/pole#6.6/latest.pth"
    save_path = "/root/wsy/workspace/TSR/dl-framework-2d/work_vis/"
    time_str = get_timestr()
    save_folder_name = "pole_test_6.6"
    save_path = os.path.join(save_path,save_folder_name)
    score_pole_thr = 0.4 # CTRB目标类别置信度
    corner_pole_flag_thr = 0.4 # CTRB角点类别置信度
    corner_pole_flag_index = 2
    
    os.makedirs(save_path,exist_ok=True)
    model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    listfile(image_path, model, save_path, score_pole_thr, corner_pole_flag_thr, corner_pole_flag_index)
