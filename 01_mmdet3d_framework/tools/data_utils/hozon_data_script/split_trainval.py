import shutil
import cv2
import argparse
import os
from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v2 import HozonData
from pathlib import Path
import numpy as np
from tools.data_utils.hozon_data_script.utils.file_io import parse_config_json
import cv2
import random
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file', help='the dir to save logs and models')
    args = parser.parse_args()
    return args

def split_train_val(image_list, train_val_ratio):
    random.shuffle(image_list)
    total_len = len(image_list)
    train_len = int(total_len * train_val_ratio)
    val_len = total_len - train_len
    train_list = image_list[:train_len]
    val_list = image_list[train_len:]
    
    print("=========================",len(image_list), len(val_list), len(train_list))
    return train_list, val_list

def split_train_val_occ(image_list, train_val_ratio):
    random.shuffle(image_list)
    seconds = []
    for item in image_list:
        tmp = str(item)
        if ".bag" in tmp:
            tmp = tmp[:tmp.rfind('label_file')]
            tmp = tmp[:tmp.rfind('-')]
            tmp = tmp[tmp.rfind('-') + 1 : ]
        elif ".mcap" in tmp:
            tmp = tmp[:tmp.rfind('.mcap')]
            tmp = tmp[:tmp.rfind('_')]
            tmp = tmp[tmp.rfind('-') + 1:]
            tmp = tmp[4:6]
        seconds.append(tmp)
    train_list = []
    val_list = []
    for idx, second in enumerate(seconds):
        if int(second) % 20 == 0:
            val_list.append(image_list[idx])
        else:
            train_list.append(image_list[idx])
    print("=========================",len(image_list), len(val_list), len(train_list))
    return train_list, val_list

if __name__ == '__main__':
    random.seed(0)
    # args = parse_args()
    # root_path = args.root_path
    # json_file = args.json_file
    train_val_ratio = 0.9
    json_file = 'train_2021_09_02_data_occlude_v7.json'
    root_path = './data/hozon_dataset'
    file_path = os.path.join(root_path,'ImageSet',json_file)
    param_dict = parse_config_json(file_path)
    date_folders = param_dict['date_folders']
    filter_mode = param_dict['filter_mode']
    data_folder = param_dict['data_folder']
    nview = param_dict['nview']
    if nview > 7:
        use_front_narrow = True
    else:
        use_front_narrow = False
    for date_folder in date_folders:
        anno_folder_seq = Path(root_path, 'anno', date_folder)
        anno_file_list = list(anno_folder_seq.iterdir())
        train_list, val_list = split_train_val(anno_file_list, train_val_ratio)
        dst_folder = os.path.join(root_path, 'anno_trainval')
        for train_file in train_list:
            folder_name = train_file.parts[-2]+'/' + train_file.parts[-1]
            Path(dst_folder, 'train', train_file.parts[-2]).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(train_file), os.path.join(dst_folder, 'train', folder_name))
        
        for val_file in val_list:
            folder_name = val_file.parts[-2]+'/' + val_file.parts[-1]
            Path(dst_folder, 'val', val_file.parts[-2]).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(val_file), os.path.join(dst_folder, 'val', folder_name))



