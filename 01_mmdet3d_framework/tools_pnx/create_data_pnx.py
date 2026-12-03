# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import mmcv
import random
from os import path as osp
from pathlib import Path
from mmengine.utils import mkdir_or_exist


from tools_pnx.dataset_converters.update_infos_to_obj import update_pkl_infos_obj
from tools_pnx.dataset_converters import pnx_converter as pnx_converter
from tools_pnx.data_utils.pnx_data_script.split_trainval import split_train_val
from tools_pnx.data_utils.pnx_data_script.utils.file_io import parse_config_json

def pnx_data_prep_obj(root_path, json_file, dataset_name=None, dbinfos_type=None):
    """Prepare data related to Pnx dataset.

    Related data consists of '.pkl' files recording basic infos,
    2D annotations and groundtruth database.

    Args:
        root_path (str): Path of dataset root.
        json_file (str): The json file path.
        dataset_name (str): The dataset class name.
        dbinfos_type (str): The type of groundtruth database.
    """

    random.seed(0)
    file_path = os.path.join(root_path,'ImageSet',json_file)
    param_dict = parse_config_json(file_path)

    date_folders = param_dict['date_folders']
    filter_mode = param_dict['filter_mode']
    data_folder = param_dict['data_folder']
    nviews = param_dict['nview']
    trainval = param_dict['trainval']
    intrinsic_scale = param_dict['intrinsic_scale']
    param_type = param_dict['param_type']
    folder_mode = param_dict['folder_mode']
    train_val_ratio = param_dict['train_val_ratio']
    use_2d = param_dict['use_2d']
    obtain_suffix = param_dict['obtain_suffix']
    dataset_type = param_dict['dataset_type']
    pc_range = param_dict['pc_range']
    
    if trainval == 'trainval':
        is_test = False
        train_val_ratio = train_val_ratio
        pre_fix = 'train'
    elif trainval == 'train':
        is_test = False
        train_val_ratio = 1.0
        pre_fix = 'train'
    elif trainval == 'test':
        train_val_ratio = 1.0
        is_test = True
        pre_fix=  'test'
        
    for date_folder in date_folders:
        anno_file_list_ = []
        if not is_test:
            bags_bag = list(Path(root_path, 'anno', date_folder).rglob('*.bag'))
            bags_mcap = list(Path(root_path, 'anno', date_folder).rglob('*.mcap'))
            bags=bags_bag+bags_mcap
            for bag in bags:
                if not Path(bag, 'label_file').exists():
                    continue
                for anno_file in sorted(Path(bag, 'label_file').iterdir()):
                    if str(anno_file).endswith('json'):
                        anno_file_list_.append(anno_file)

            train_list, val_list = split_train_val(anno_file_list_, train_val_ratio)
        else:
            train_list = []
            val_list = []
        print(data_folder, ' ' , filter_mode)
        if use_2d:
            out_folder_name = date_folder + '_' + data_folder + '_' + filter_mode  + '_' + str(nviews) + '_v_use2d_'+ obtain_suffix + '_' + dataset_type
        else:    
            out_folder_name = date_folder + '_' + data_folder + '_' + filter_mode  + '_' + str(nviews) + 'v_' + obtain_suffix + '_' + dataset_type
        print('process: ', out_folder_name)
        out_dir = os.path.join(root_path, 'pkl', out_folder_name)
        # if not Path(out_dir).exists():
        if True:
            mkdir_or_exist(out_dir)
            if param_dict['param_name'] == None:
                param_name = date_folder
            else:
                param_name = param_dict['param_name']
      
            train_pkl_name = pnx_converter.create_pnx_infos(
                root_path, out_dir, date_folder, None, filter_mode, param_type, param_name, 
                data_folder, is_test=is_test, intrinsic_scale=intrinsic_scale, nviews=nviews,
                anno_folder_seq=train_list, pre_fix=pre_fix,folder_mode=folder_mode, use_2d=use_2d, obtain_suffix=obtain_suffix,
                            dataset_type=dataset_type,pc_range=pc_range,use_bezier=False, bezier_method=None,
                            bezier_control_points=None)
            
            if len(val_list)!=0:
                val_pkl_name = pnx_converter.create_pnx_infos(
                    root_path, out_dir, date_folder, None, filter_mode, param_type, param_name, 
                    data_folder, is_test=is_test, intrinsic_scale=intrinsic_scale, nviews=nviews,
                    anno_folder_seq=val_list, pre_fix='val',folder_mode=folder_mode, use_2d=use_2d, obtain_suffix=obtain_suffix,
                            dataset_type=dataset_type,pc_range=pc_range,use_bezier=False, bezier_method=None,
                            bezier_control_points=None)
        else:
            files = list(Path(out_dir).iterdir())
            for file in files:
                if 'train' in str(file) and 'pkl' in str(file):
                    train_pkl_name = file.stem
                if 'val' in str(file) and 'pkl' in str(file):
                    val_pkl_name =  file.stem

        update_pkl_infos_obj('pnx', out_dir=out_dir, pkl_path=out_dir + '/' + train_pkl_name+ '.pkl')
        update_pkl_infos_obj('pnx', out_dir=out_dir, pkl_path=out_dir + '/' + val_pkl_name+ '.pkl')



parser = argparse.ArgumentParser(description='Data converter arg parser')
parser.add_argument('dataset', metavar='kitti', help='name of the dataset')
parser.add_argument(
    '--root-path',
    type=str,
    default='./data/kitti',
    help='specify the root path of dataset')
parser.add_argument(
    '--version',
    type=str,
    default='v1.0',
    required=False,
    help='specify the dataset version, no need for kitti')
parser.add_argument(
    '--max-sweeps',
    type=int,
    default=10,
    required=False,
    help='specify sweeps of lidar per example')
parser.add_argument(
    '--with-plane',
    action='store_true',
    help='Whether to use plane information for kitti.')
parser.add_argument(
    '--out-dir',
    type=str,
    default='./data/kitti',
    required=False,
    help='name of info pkl')
parser.add_argument('--extra-tag', type=str, default='kitti')
parser.add_argument(
    '--workers', type=int, default=4, help='number of threads to be used')
parser.add_argument(
    '--only-gt-database',
    action='store_true',
    help='Whether to only generate ground truth database.')
parser.add_argument(
    '--json-file',type=str,default='data.json',required=False,help='which date folder to generate')
parser.add_argument(
    '--dbinfos_type',type=str,default=None,required=False,help='which date folder to generate')

args = parser.parse_args()

if __name__ == '__main__':
    from mmdet3d.utils import register_all_modules
    register_all_modules()


    if args.dataset == 'pnx_obj':
        pnx_data_prep_obj(
            root_path=args.root_path,
            json_file=args.json_file,
            dataset_name=args.dataset,
            dbinfos_type=args.dbinfos_type
        )
    else:
        raise NotImplementedError(f'Don\'t support {args.dataset} dataset.')