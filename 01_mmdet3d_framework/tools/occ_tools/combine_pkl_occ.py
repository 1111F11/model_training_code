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
    args = parse_args()
    root_path = args.root_path
    json_file = args.json_file
    
    file_path = os.path.join(root_path,'ImageSet',json_file)

    with open(str(file_path),'r') as fp:
        data_dict_json = json.load(fp)
    anno_folder = data_dict_json['anno_occ_path']
    dst_path = os.path.join(root_path, 'train_pkl', json_file.rsplit('.',1)[0], anno_folder)
    if os.path.exists(dst_path):
        os.system(f"rm -r {dst_path}")
    os.makedirs(dst_path)
    
    pkl_path = os.path.join(root_path, 'pkl/pkl_occ', anno_folder)
    
    for combine_mode in ["train", "val"]:
        pkl_list = []
        json_list = []
    
        for path in glob.glob(f"{pkl_path}/*"):
            for file in os.listdir(path):
                if combine_mode not in file:
                    continue
                if "pkl" in file:
                    pkl_list.append(os.path.join(path, file))
                if "json" in file:
                    json_list.append(os.path.join(path, file))
        print("================================")
        print(combine_mode)
        print(f"pkl num : {len(pkl_list)}")
        print(f"json num: {len(json_list)}")
        
        combine(pkl_list, json_list, dst_path,combine_mode)
        
    print("done.")

        