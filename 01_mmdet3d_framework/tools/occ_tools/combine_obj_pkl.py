from fileinput import filename
from logging import root
from pathlib import Path
import pickle
import os
import os.path as osp
import mmcv
import json
import argparse 
from mmengine import load, dump
import glob
import shutil
import random

def dump_to_json(category_counter, root_path, pkl_name):
    json_name = os.path.join(root_path, '{}.json'.format(pkl_name))
    with open(json_name, 'w') as f:
        f.write(json.dumps(category_counter, indent=4))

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

def combine(file_list_pkl, file_list_json, dst_path, pre_fix):
    combined_pkl, metainfo = combine_pkl(file_list_pkl)
    combined_json = combine_json(file_list_json)
    pkl_name = get_top5_name(combined_json['category_nums'], pre_fix)
    pkl_name = "{}_{}".format(pkl_name, len(combined_pkl))
    random.shuffle(combined_pkl)
    data = dict(data_list=combined_pkl, metainfo=metainfo)
    info_path = osp.join(dst_path, '{}.pkl'.format(pkl_name))
    dump(data, info_path)
    dump_to_json(combined_json, dst_path, pkl_name)
    print(f"save data to {info_path}")
    print(f"save json to {dst_path}/{pkl_name}.json")

    
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file', help='the dir to save logs and models')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    
    train_obj_paths = [
        "/vepfs_for_algorithm_from_nas/nas_occ/train_data/occ_data/train_pkl/train_obj_0530/anno_edge_25d_with_obj",
        "/vepfs_for_algorithm_from_nas/nas_occ/train_data/occ_data/train_pkl/train_obj_0530/anno_occ_obj_720x256_25d"
    ]
    dst_path = "/vepfs_for_algorithm_from_nas/nas_occ/wenhui/dl_0502/data/occ_data/train_pkl/train_obj_0530/balance_combine/"
    
    # for combine_mode in ["train", "val"]:
    for combine_mode in ["val"]:
        pkl_list = []
        json_list = []
    
        for path in train_obj_paths:
            for file in os.listdir(path):
                if combine_mode not in file:
                    continue
                if "pkl" in file:
                    pkl_file_path = os.path.join(path, file)
                    print(f"pkl path : {pkl_file_path}")
                    pkl_list.append(pkl_file_path)
                    
                if "json" in file:
                    json_file_path = os.path.join(path, file)
                    print(f"json path: {json_file_path}")
                    json_list.append(json_file_path)
        print("================================")
        print(combine_mode)
        print(f"pkl num : {len(pkl_list)}")
        print(f"json num: {len(json_list)}")
        
        combine(pkl_list, json_list, dst_path, combine_mode)
        
    print("done.")

        