from fileinput import filename
from logging import root
from pathlib import Path
import pickle
import os
import os.path as osp
import mmcv
import json
import argparse 
from utils.file_io import dump_to_json,parse_config_json
from utils.json_utils import combine_json_list

def combine_pkl_db(file_list):
    print(file_list)
    all_db_infos = dict()
    for file in file_list:
        with open(file, 'rb') as f:
            db_infos =  pickle.load(f)
            for k, v in db_infos.items():
                print('k',k)
                if k in all_db_infos:
                    all_db_infos[k].extend(v)
                else:
                    all_db_infos[k] = v
    for k, v in all_db_infos.items():
        print(f'load {len(v)} {k} database infos')
    return all_db_infos

def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file', help='the dir to save logs and models')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    root_path = args.root_path
    json_file = args.json_file
    # root_path = '/home/lengjing/Documents/code/dl_framework/data/hozon_dataset'
    # json_file = 'train_20221110_data_occlude_7v_resize.json'
    dst_folder = 'dbinfos_train_pkl'
    file_path = os.path.join(root_path,'ImageSet',json_file)
    param_dict = parse_config_json(file_path)
    date_folders = param_dict['date_folders']
    filter_mode = param_dict['filter_mode']
    data_folder = param_dict['data_folder']
    train_val_ratio = param_dict['train_val_ratio']
    nviews = param_dict['nview']
    trainval = param_dict['trainval']
    obtain_suffix = param_dict['obtain_suffix']
    dataset_type = param_dict['dataset_type']

    total_frame_nums = 0
    file_list_pkl = []
    for date_folder in date_folders:
        out_folder_name = date_folder + '_' + data_folder + '_' + filter_mode  + '_' + str(nviews) + 'v_' + obtain_suffix + '_' + dataset_type+'.pkl'    
        file = os.path.join(root_path, 'dbinfos_train', out_folder_name)
        print(file)
        file_list_pkl.append(file)
    Path(root_path, dst_folder).mkdir(exist_ok=True,parents=True)
    db_info_save_path = os.path.join(root_path, dst_folder, json_file.rsplit('.',1)[0]+'.pkl')
    combined_pkl = combine_pkl_db(file_list_pkl)
    with open(db_info_save_path, 'wb') as f:
        pickle.dump(combined_pkl, f)
