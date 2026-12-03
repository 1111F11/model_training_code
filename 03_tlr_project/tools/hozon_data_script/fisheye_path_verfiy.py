from pathlib import Path
import mmcv
import argparse
import numpy as np
import shutil
import os
from file_io import parse_config_json
from json_utils import change_json_intent_fisheye
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file',type=str, help='process batch folder')
    args = parser.parse_args()

    return args
if __name__ == '__main__':
    args = parse_args()
    root_path = args.root_path
    json_file = args.json_file
    file_path = os.path.join(root_path,'ImageSet',json_file)
    param_dict = parse_config_json(file_path)
    # root_path = 'data/hozon_mono_2d'
    # param_dict = dict()
    # param_dict['date_folders'] = ['parking/2022_08_22_fisheye_5w']
    date_folders = param_dict['date_folders']
    for date_folder in date_folders:
        print(date_folder)
        # change json
        json_path = os.path.join(root_path, 'annotations_org', date_folder)
        dst_path = os.path.join(root_path, 'annotations', date_folder)
        if os.path.isdir(dst_path):
            continue
        Path(dst_path).mkdir(parents=True, exist_ok=True)
        file_name = date_folder.split('/')[-1]+'.json'
        dst_file1=dst_path+ '/' + file_name
        change_json_intent_fisheye(json_path + '.json', date_folder, dst_file1)