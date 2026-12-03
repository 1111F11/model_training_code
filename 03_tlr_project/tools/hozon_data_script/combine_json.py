from json_utils import combine_json_list
import argparse
import os
from file_io import parse_config_json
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
    # json_file='2021_09_07_driving.json'
    # root_path = 'data/hozon_mono_2d'
    # param_dict = dict()
    # param_dict['date_folders'] = [
    #     'driving/2022_05_13_1v_2k',
    #     'driving/2022_06_22_6v_1w',
    #     'driving/2022_08_22_7v_3w']
    date_folders = param_dict['date_folders']
    
    combine_list = ['train', 'val', 'all']
    for combine_mode in combine_list:
        json_list = []
        for date_folder in date_folders:
            if combine_mode == 'all':
                dst_file = os.path.join(root_path,'annotations_combine', json_file)
                src_file = date_folder.split('/')[-1] + '.json'
            else:
                dst_file = os.path.join(root_path,'annotations_combine', combine_mode + '_' + json_file)
                src_file = combine_mode + '_' + date_folder.split('/')[-1] + '.json'
            json_list.append(os.path.join(root_path,'annotations',date_folder, src_file))
        combine_json_list(json_list, dst_file)
