from pathlib import Path
import mmcv
import argparse
import numpy as np
import shutil
import os
from file_io import parse_config_json
from json_utils import combine_json_list,change_json_intent_class_det
    
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file',type=str, help='process batch folder')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    # args = parse_args()
    # root_path = args.root_path
    # json_file = args.json_file
    # file_path = os.path.join(root_path,'ImageSet',json_file)
    # param_dict = parse_config_json(file_path)
    root_path = 'data/2d_dataset/class_detection'
    param_dict = dict()
    param_dict['date_folders'] = ['driving/20220927_7v_4w']
    date_folders = param_dict['date_folders']
    for date_folder in date_folders:
        print(date_folder)
        json_path = os.path.join(root_path, 'annotations_org', date_folder)
        dst_path = os.path.join(root_path, 'annotations', date_folder)
        if os.path.isdir(dst_path):
            continue
        dst_file = os.path.join(dst_path, date_folder+'.json')
        change_json_intent_class_det(os.path.join(json_path, date_folder+'.json'), date_folder, dst_file)