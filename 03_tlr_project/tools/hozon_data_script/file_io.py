import os
import json
import mmcv

def read_txt(filename):
    filenames=[]
    with open(filename, 'r') as f:
        lines = f.readlines()
    for line in lines:
        filenames.append(line.strip('\n'))
    return filenames

def dump_to_json(category_counter, root_path, pkl_name):
    json_name = os.path.join(root_path, '{}.json'.format(pkl_name))
    with open(json_name, 'w') as f:
        f.write(json.dumps(category_counter, indent=4))

def load_json(filename):
    return mmcv.load(filename, 'json')

def parse_config_txt(filename):
    filenames = read_txt(filename)
    param_dict=  {}
    date_folders = []
    for filename in filenames:
        filename = filename.split(',')
        date_folders.append(filename[0])
    param_dict = {
        'date_folders': date_folders,
        'filter_mode': filename[1],
        'data_folder' : filename[2],
        'nview' : int(filename[3]),
    }
    return param_dict

def parse_config_json(filename):
    with open(str(filename),'r') as obj:
        date_params_folders = json.load(obj)
    # date_params_folders = mmcv.load(filename, 'json')
    param_dict = {
        'date_folders': date_params_folders['date_folders'],
    }
    return param_dict