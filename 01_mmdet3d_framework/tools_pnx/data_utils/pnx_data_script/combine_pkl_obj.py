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
from mmengine import load, dump
def get_top5_name(category_counter, pre_fix):
    category_counter =  sorted(category_counter.items(), key= lambda d:d[1], reverse=True)
    filter_category = dict()
    pkl_name = ''
    for items in category_counter:
        filter_category[items[0]] = items[1]
    for i, key in enumerate(filter_category.keys()):
        if i >=5:
            break
        pkl_name += '{}_{}_'.format(key, filter_category[key])
    pkl_name = pkl_name[:-1]
    pkl_name = '{}_{}'.format(pre_fix, pkl_name)
    return pkl_name

def combine_pkl(file_list):
    combined_pkl = []
    for file in file_list:
        with open(file, 'rb') as f:
            data =  pickle.load(f)
            metainfo = data['metainfo']
        combined_pkl.extend(data['data_list'])
    return combined_pkl, metainfo

def combine_json(file_list):
    combined_date = []
    combined_category = {}
    frame_nums=0
    for file in file_list:
        with open(file, 'rb') as f:
            data =  json.load(f)
            for date_folder in data['date_folder']:
                combined_date.append(date_folder)
            for key, value in data['category_nums'].items():
                if key not in combined_category:
                    combined_category[key] = int(value)
                else:
                    combined_category[key] += int(value)
            frame_nums += data['frame_nums']
    combined_json = dict(
        date_folder=combined_date,
        category_nums=combined_category,
        frame_nums=frame_nums
    )
    return combined_json

def combine(file_list_pkl, file_list_json, file_list_coco_json, dst_path, pre_fix, nview=6):
    combined_pkl, metainfo = combine_pkl(file_list_pkl)
    combined_json = combine_json(file_list_json)
    pkl_name = get_top5_name(combined_json['category_nums'], pre_fix)
    data = dict(data_list=combined_pkl, metainfo=metainfo)
    info_path = osp.join(dst_path, '{}.pkl'.format(pkl_name))
    dump(data, info_path)
    dump_to_json(combined_json, dst_path, pkl_name)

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
    dst_folder = 'trainval_pkl_obj'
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
    pc_range = param_dict['pc_range']
    # use_bezier = param_dict['use_bezier']
    # bezier_method =  param_dict['bezier_method']
    # bezier_control_points = param_dict['bezier_control_points']
    if trainval == 'trainval':
        combine_modes = ['train', 'val']
    elif trainval == 'train':
        combine_modes = ['train']
    elif trainval == 'test':
        combine_modes = ['test']

    total_frame_nums = 0
    for combine_mode in combine_modes:
        file_list_pkl = []
        file_list_json = []
        file_list_coco_json = []
        for date_folder in date_folders:
            out_folder_name = date_folder + '_' + data_folder + '_' + filter_mode  + '_' + str(nviews) + 'v_' + obtain_suffix + '_' + dataset_type

            out_dir = os.path.join(root_path, 'pkl', out_folder_name)
            file_list = list(Path(out_dir).iterdir())
            for file in file_list:
                if file.suffix == '.pkl' and combine_mode in str(file):
                    file_list_pkl.append(file)
                if file.suffix == '.json' and 'coco' not in str(file) and combine_mode in str(file):
                    file_list_json.append(file)
                if 'coco' in str(file) and combine_mode in str(file):
                    file_list_coco_json.append(file)

        dst_path = os.path.join(root_path, dst_folder, json_file.rsplit('.',1)[0])
        Path(dst_path).mkdir(exist_ok=True, parents=True)
        combine(file_list_pkl, file_list_json,file_list_coco_json, dst_path, combine_mode, nviews)