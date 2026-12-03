import os
import json
import mmcv
import argparse
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    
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
        'filter_mode': date_params_folders['filter_mode'],
        'data_folder' : date_params_folders['data_folder'],
        'nview' : int(date_params_folders['nview']),
        'trainval' : date_params_folders['trainval'],
        'intrinsic_scale': date_params_folders['intrinsic_scale']
    }
    if 'param_type' not in date_params_folders:
        param_dict['param_type'] = 'SensorCalibration'
    else:
        param_dict['param_type'] = date_params_folders['param_type']
    if 'folder_mode' not in date_params_folders:
        param_dict['folder_mode'] = 'sync'
    else:
        param_dict['folder_mode'] = date_params_folders['folder_mode']
    
    if 'train_val_ratio' not in date_params_folders:
        param_dict['train_val_ratio'] = 0.99
    else:
        param_dict['train_val_ratio'] = date_params_folders['train_val_ratio']
    if 'use_2d' not in date_params_folders:
        param_dict['use_2d'] = False
    else:
        param_dict['use_2d'] = date_params_folders['use_2d']
    if 'param_name' not in date_params_folders:
        param_dict['param_name'] = None
    else:
        param_dict['param_name'] = date_params_folders['param_name']
    if 'obtain_suffix' not in date_params_folders:
        param_dict['obtain_suffix'] = 'resize'
    else:
        param_dict['obtain_suffix'] = date_params_folders['obtain_suffix']
    if 'dataset_type' not in date_params_folders:
        param_dict['dataset_type'] = 'HozonData'
    else:
        param_dict['dataset_type'] = date_params_folders['dataset_type']
    if 'pc_range' not in date_params_folders:
        param_dict['pc_range'] = [-100,150,-100,100,-10,10]
    else:
        param_dict['pc_range'] = date_params_folders['pc_range']
    # if 'use_bezier' not in date_params_folders:
    #     param_dict['use_bezier'] = False
    # else:
    #     param_dict['use_bezier'] = str2bool(date_params_folders['use_bezier'])
    # if 'bezier_method' not in date_params_folders:
    #     param_dict['bezier_method'] = 'bezier_Endpointfixed'
    # else:
    #     param_dict['bezier_method'] = date_params_folders['bezier_method']
    return param_dict