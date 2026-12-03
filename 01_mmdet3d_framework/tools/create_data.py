# Copyright (c) OpenMMLab. All rights reserved.
import argparse
from os import path as osp

from tools.dataset_converters import indoor_converter as indoor
from tools.dataset_converters import kitti_converter as kitti
from tools.dataset_converters import lyft_converter as lyft_converter
from tools.dataset_converters import nuscenes_converter as nuscenes_converter
from tools.dataset_converters import semantickitti_converter
from tools.dataset_converters.create_gt_database import (
    GTDatabaseCreater, create_groundtruth_database)
from tools.dataset_converters.update_infos_to_v4 import update_pkl_infos
from tools.dataset_converters.update_infos_to_obj import update_pkl_infos_obj
from tools.dataset_converters import hozon_converter as hozon_converter

from tools.data_utils.hozon_data_script.split_trainval import split_train_val, split_train_val_occ
from pathlib import Path
from tools.data_utils.hozon_data_script.utils.file_io import parse_config_json
from mmengine.utils import mkdir_or_exist
def hozon_data_prep_obj(root_path, json_file,dataset_name=None, dbinfos_type=None):
    """Prepare data related to nuScenes dataset.

    Related data consists of '.pkl' files recording basic infos,
    2D annotations and groundtruth database.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        version (str): Dataset version.
        dataset_name (str): The dataset class name.
        out_dir (str): Output directory of the groundtruth database info.
        max_sweeps (int): Number of input consecutive frames. Default: 10
    """
    import mmcv
    import os
    import random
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
        if not Path(out_dir).exists():
            mkdir_or_exist(out_dir)
            if param_dict['param_name'] == None:
                param_name = date_folder
            else:
                param_name = param_dict['param_name']
      
            train_pkl_name = hozon_converter.create_hozon_infos(
                root_path, out_dir, date_folder, None,filter_mode,param_type,param_name, 
                data_folder,is_test=is_test, intrinsic_scale=intrinsic_scale, nviews=nviews,
                anno_folder_seq=train_list, pre_fix=pre_fix,folder_mode=folder_mode, use_2d=use_2d, obtain_suffix=obtain_suffix,
                            dataset_type=dataset_type,pc_range=pc_range,use_bezier=False, bezier_method=None,
                            bezier_control_points=None)
            
            if len(val_list)!=0:
                val_pkl_name = hozon_converter.create_hozon_infos(
                    root_path, out_dir, date_folder, None,filter_mode,param_type,param_name, 
                    data_folder,is_test=is_test, intrinsic_scale=intrinsic_scale, nviews=nviews,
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

        update_pkl_infos_obj('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + train_pkl_name+ '.pkl')
        update_pkl_infos_obj('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + val_pkl_name+ '.pkl')
        # update_pkl_infos('nuscenes', out_dir=out_dir, pkl_path=info_train_path)
        # update_pkl_infos('nuscenes', out_dir=out_dir, pkl_path=info_val_path)
        # if (nviews == 1 or nviews == 2) and pre_fix!= 'test':
        #     info_train_path = osp.join(out_dir, '{}.pkl'.format(train_pkl_name))
        #     hozon_converter.export_2d_annotation(info_train_path, nviews=nviews,pre_fix='train')
            
        #     if len(val_list)!=0:
        #         info_val_path = osp.join(out_dir, '{}.pkl'.format(val_pkl_name))
        #         hozon_converter.export_2d_annotation(info_val_path, nviews=nviews,pre_fix='val')
        # out_dir_db = osp.join(root_path, 'gt_database', f'{out_folder_name}')
        # if not Path(out_dir_db).exists():
        #     if dbinfos_type == 'None':
        #         from tools.data_converter.create_gt_database import (
        #             GTDatabaseCreater, create_groundtruth_database)
        #     elif dbinfos_type == 'CMT':
        #         from tools.data_converter.create_gt_database_cmt_hozon import create_groundtruth_database

        #         create_groundtruth_database(dataset_name, root_path, out_folder_name,
        #                                     f'{out_dir}/{train_pkl_name}.pkl')













def hozon_data_prep_lane(root_path, json_file,dataset_name=None, dbinfos_type=None):
    """Prepare data related to nuScenes dataset.

    Related data consists of '.pkl' files recording basic infos,
    2D annotations and groundtruth database.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        version (str): Dataset version.
        dataset_name (str): The dataset class name.
        out_dir (str): Output directory of the groundtruth database info.
        max_sweeps (int): Number of input consecutive frames. Default: 10
    """
    import mmcv


    import os
    import random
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
    
    if dataset_type == 'HozonDataObj':
        local_folder = 'label_file'
        dst_folder = 'pkl/pkl_obj'
        anno_folder = 'anno_obj'
    elif dataset_type == 'HozonDataObjLane':
        local_folder = 'label_file'
        dst_folder = 'pkl/pkl_obj_lane'
        anno_folder = 'anno_obj_bevlane'
    elif dataset_type == 'HozonDataLane':
        # local_folder = 'local'
        local_folder = 'label_file'
        dst_folder = 'pkl/pkl_bevlane'
        # anno_folder = 'anno_bevlane'
        anno_folder = 'anno/anno_bevlane'
    elif dataset_type == 'HozonDataLaneArrow':
        # local_folder = 'local'
        local_folder = 'label_file'
        dst_folder = 'pkl/pkl_bevlane_arrow'
        # anno_folder = 'anno_bevlane'
        anno_folder = 'anno/anno_bevlane'
    elif dataset_type == 'HozonDataLaneArrowSplit':
        # local_folder = 'local'
        local_folder = 'label_file'
        # anno_folder = 'anno_bevlane_refine'
        # dst_folder = 'pkl/pkl_bevlane_arrow_split'
        # anno_folder = 'anno_bevlane_refine_test'
        # dst_folder = 'pkl/pkl_bevlane_arrow_split_test'
        anno_folder = 'anno/anno_bevlane_refine_v102'
        dst_folder = 'pkl/pkl_bevlane_arrow_split_v102_pointattr_1108'
        # anno_folder = 'anno_hdmap_refine_v102'
        # dst_folder = 'pkl/pkl_hdmap_arrow_split_v102_1106' # hdmap
        # anno_folder = 'test_data/anno'
        # dst_folder = 'test_data/pickle'
        # anno_folder = 'anno_hdmap_refine' # hdmap
    if is_test:
        dst_folder = 'pkl/pkl_case'

    for date_folder in date_folders:
        anno_file_list_ = []
        if not is_test:
            # anno_file_list_ = list(Path(root_path, anno_folder, date_folder).rglob('*.json')) # hdmap 
            bags = list(Path(root_path, anno_folder, date_folder).rglob('*.bag'))
            for bag in bags:
                if not Path(bag, local_folder).exists():
                    continue
                for anno_file in sorted(Path(bag, local_folder).iterdir()):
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
        out_dir = os.path.join(root_path, dst_folder, out_folder_name)
        # if not Path(out_dir).exists():
        mkdir_or_exist(out_dir)
        if param_dict['param_name'] == None:
            param_name = date_folder
        else:
            param_name = param_dict['param_name']
        train_pkl_name = hozon_converter.create_hozon_infos(
            root_path, out_dir, date_folder, None,filter_mode,param_type,param_name, 
            data_folder,is_test=is_test, intrinsic_scale=intrinsic_scale, nviews=nviews,
            anno_folder_seq=train_list, pre_fix=pre_fix,folder_mode=folder_mode, use_2d=use_2d, obtain_suffix=obtain_suffix,
                        dataset_type=dataset_type,pc_range=pc_range,use_bezier=False, bezier_method=None,
                        bezier_control_points=None)
    
        if len(val_list)!=0:
            val_pkl_name = hozon_converter.create_hozon_infos(
                root_path, out_dir, date_folder, None,filter_mode,param_type,param_name, 
                data_folder,is_test=is_test, intrinsic_scale=intrinsic_scale, nviews=nviews,
                anno_folder_seq=val_list, pre_fix='val',folder_mode=folder_mode, use_2d=use_2d, obtain_suffix=obtain_suffix,
                        dataset_type=dataset_type,pc_range=pc_range,use_bezier=False, bezier_method=None,
                        bezier_control_points=None)
            if dataset_type == 'HozonDataObj':
                update_pkl_infos_obj('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + train_pkl_name+ '.pkl')
                update_pkl_infos_obj('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + val_pkl_name+ '.pkl')
            else:
                update_pkl_infos('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + train_pkl_name+'.pkl')
                update_pkl_infos('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + val_pkl_name+'.pkl')
        if is_test:
            update_pkl_infos('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + train_pkl_name+'.pkl')

def hozon_data_prep_occ(root_path, json_file,dataset_name=None, dbinfos_type=None):
    """Prepare data related to nuScenes dataset.

    Related data consists of '.pkl' files recording basic infos,
    2D annotations and groundtruth database.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        version (str): Dataset version.
        dataset_name (str): The dataset class name.
        out_dir (str): Output directory of the groundtruth database info.
        max_sweeps (int): Number of input consecutive frames. Default: 10
    """
    import mmcv
    import json
    import os
    import random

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
    
    with open(str(file_path),'r') as fp:
        data_dict_json = json.load(fp)
    local_folder = 'label_file'
    anno_folder = data_dict_json['anno_occ_path']
    dst_folder = f'pkl/pkl_occ/{anno_folder}'

    for date_folder in date_folders:
        anno_file_list_ = []
        if not is_test:
            # anno_file_list_ = list(Path(root_path, anno_folder, date_folder).rglob('*.json')) # hdmap 
            bags = list(Path(root_path, anno_folder, date_folder).rglob('*.bag'))
            mcaps = list(Path(root_path, anno_folder, date_folder).rglob('*.mcap'))
            bags = bags + mcaps
            for bag in bags:
                if not Path(bag, local_folder).exists():
                    continue
                for anno_file in list(Path(bag, local_folder).rglob("*.json")):
                    occ_file = Path(str(anno_file).replace(".json", "_25d.npy"))
                    if not occ_file.exists():
                        continue
                    anno_file_list_.append(anno_file)

            train_list, val_list = split_train_val_occ(anno_file_list_, train_val_ratio)
        else:
            train_list = []
            val_list = []
        print(data_folder, ' ' , filter_mode)
        if use_2d:
            out_folder_name = date_folder + '_' + data_folder + '_' + filter_mode  + '_' + str(nviews) + '_v_use2d_'+ obtain_suffix + '_' + dataset_type
        else:
            out_folder_name = date_folder + '_' + data_folder + '_' + filter_mode  + '_' + str(nviews) + 'v_' + obtain_suffix + '_' + dataset_type
        print('process: ', out_folder_name)
        out_dir = os.path.join(root_path, dst_folder, out_folder_name)
        mkdir_or_exist(out_dir)

        if param_dict['param_name'] == None:
            param_name = date_folder
        else:
            param_name = param_dict['param_name']

        train_pkl_name = hozon_converter.create_hozon_infos(
            root_path, out_dir, date_folder, None,filter_mode,param_type,param_name, 
            data_folder,is_test=is_test, intrinsic_scale=intrinsic_scale, nviews=nviews,
            anno_folder_seq=train_list, pre_fix=pre_fix,folder_mode=folder_mode, use_2d=use_2d,
            obtain_suffix=obtain_suffix, dataset_type=dataset_type, pc_range=pc_range,
            use_bezier=False, bezier_method=None, bezier_control_points=None)
        
        if len(val_list)!=0:
            val_pkl_name = hozon_converter.create_hozon_infos(
                root_path, out_dir, date_folder, None,filter_mode,param_type,param_name, 
                data_folder,is_test=is_test, intrinsic_scale=intrinsic_scale, nviews=nviews,
                anno_folder_seq=val_list, pre_fix='val',folder_mode=folder_mode, use_2d=use_2d, obtain_suffix=obtain_suffix,
                        dataset_type=dataset_type,pc_range=pc_range,use_bezier=False, bezier_method=None,
                        bezier_control_points=None)
        if dataset_type == 'HozonDataObj' or dataset_type == 'HozonDataOcc':
            update_pkl_infos_obj('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + train_pkl_name+ '.pkl')
            if len(val_list)!=0:
                update_pkl_infos_obj('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + val_pkl_name+ '.pkl')
        else:
            update_pkl_infos('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + train_pkl_name+'.pkl')
            update_pkl_infos('hozon', out_dir=out_dir, pkl_path=out_dir + '/' + val_pkl_name+'.pkl')

def kitti_data_prep(root_path,
                    info_prefix,
                    version,
                    out_dir,
                    with_plane=False):
    """Prepare data related to Kitti dataset.

    Related data consists of '.pkl' files recording basic infos,
    2D annotations and groundtruth database.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        version (str): Dataset version.
        out_dir (str): Output directory of the groundtruth database info.
        with_plane (bool, optional): Whether to use plane information.
            Default: False.
    """
    kitti.create_kitti_info_file(root_path, info_prefix, with_plane)
    kitti.create_reduced_point_cloud(root_path, info_prefix)

    info_train_path = osp.join(out_dir, f'{info_prefix}_infos_train.pkl')
    info_val_path = osp.join(out_dir, f'{info_prefix}_infos_val.pkl')
    info_trainval_path = osp.join(out_dir, f'{info_prefix}_infos_trainval.pkl')
    info_test_path = osp.join(out_dir, f'{info_prefix}_infos_test.pkl')
    update_pkl_infos('kitti', out_dir=out_dir, pkl_path=info_train_path)
    update_pkl_infos('kitti', out_dir=out_dir, pkl_path=info_val_path)
    update_pkl_infos('kitti', out_dir=out_dir, pkl_path=info_trainval_path)
    update_pkl_infos('kitti', out_dir=out_dir, pkl_path=info_test_path)
    create_groundtruth_database(
        'KittiDataset',
        root_path,
        info_prefix,
        f'{info_prefix}_infos_train.pkl',
        relative_path=False,
        mask_anno_path='instances_train.json',
        with_mask=(version == 'mask'))


def nuscenes_data_prep(root_path,
                       info_prefix,
                       version,
                       dataset_name,
                       out_dir,
                       max_sweeps=10):
    """Prepare data related to nuScenes dataset.

    Related data consists of '.pkl' files recording basic infos,
    2D annotations and groundtruth database.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        version (str): Dataset version.
        dataset_name (str): The dataset class name.
        out_dir (str): Output directory of the groundtruth database info.
        max_sweeps (int, optional): Number of input consecutive frames.
            Default: 10
    """
    nuscenes_converter.create_nuscenes_infos(
        root_path, info_prefix, version=version, max_sweeps=max_sweeps)

    if version == 'v1.0-test':
        info_test_path = osp.join(out_dir, f'{info_prefix}_infos_test.pkl')
        update_pkl_infos('nuscenes', out_dir=out_dir, pkl_path=info_test_path)
        return

    info_train_path = osp.join(out_dir, f'{info_prefix}_infos_train.pkl')
    info_val_path = osp.join(out_dir, f'{info_prefix}_infos_val.pkl')
    update_pkl_infos('nuscenes', out_dir=out_dir, pkl_path=info_train_path)
    update_pkl_infos('nuscenes', out_dir=out_dir, pkl_path=info_val_path)
    create_groundtruth_database(dataset_name, root_path, info_prefix,
                                f'{info_prefix}_infos_train.pkl')


def lyft_data_prep(root_path, info_prefix, version, max_sweeps=10):
    """Prepare data related to Lyft dataset.

    Related data consists of '.pkl' files recording basic infos.
    Although the ground truth database and 2D annotations are not used in
    Lyft, it can also be generated like nuScenes.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        version (str): Dataset version.
        max_sweeps (int, optional): Number of input consecutive frames.
            Defaults to 10.
    """
    lyft_converter.create_lyft_infos(
        root_path, info_prefix, version=version, max_sweeps=max_sweeps)
    if version == 'v1.01-test':
        info_test_path = osp.join(root_path, f'{info_prefix}_infos_test.pkl')
        update_pkl_infos('lyft', out_dir=root_path, pkl_path=info_test_path)
    elif version == 'v1.01-train':
        info_train_path = osp.join(root_path, f'{info_prefix}_infos_train.pkl')
        info_val_path = osp.join(root_path, f'{info_prefix}_infos_val.pkl')
        update_pkl_infos('lyft', out_dir=root_path, pkl_path=info_train_path)
        update_pkl_infos('lyft', out_dir=root_path, pkl_path=info_val_path)


def scannet_data_prep(root_path, info_prefix, out_dir, workers):
    """Prepare the info file for scannet dataset.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        out_dir (str): Output directory of the generated info file.
        workers (int): Number of threads to be used.
    """
    indoor.create_indoor_info_file(
        root_path, info_prefix, out_dir, workers=workers)
    info_train_path = osp.join(out_dir, f'{info_prefix}_infos_train.pkl')
    info_val_path = osp.join(out_dir, f'{info_prefix}_infos_val.pkl')
    info_test_path = osp.join(out_dir, f'{info_prefix}_infos_test.pkl')
    update_pkl_infos('scannet', out_dir=out_dir, pkl_path=info_train_path)
    update_pkl_infos('scannet', out_dir=out_dir, pkl_path=info_val_path)
    update_pkl_infos('scannet', out_dir=out_dir, pkl_path=info_test_path)


def s3dis_data_prep(root_path, info_prefix, out_dir, workers):
    """Prepare the info file for s3dis dataset.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        out_dir (str): Output directory of the generated info file.
        workers (int): Number of threads to be used.
    """
    indoor.create_indoor_info_file(
        root_path, info_prefix, out_dir, workers=workers)
    splits = [f'Area_{i}' for i in [1, 2, 3, 4, 5, 6]]
    for split in splits:
        filename = osp.join(out_dir, f'{info_prefix}_infos_{split}.pkl')
        update_pkl_infos('s3dis', out_dir=out_dir, pkl_path=filename)


def sunrgbd_data_prep(root_path, info_prefix, out_dir, workers):
    """Prepare the info file for sunrgbd dataset.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        out_dir (str): Output directory of the generated info file.
        workers (int): Number of threads to be used.
    """
    indoor.create_indoor_info_file(
        root_path, info_prefix, out_dir, workers=workers)
    info_train_path = osp.join(out_dir, f'{info_prefix}_infos_train.pkl')
    info_val_path = osp.join(out_dir, f'{info_prefix}_infos_val.pkl')
    update_pkl_infos('sunrgbd', out_dir=out_dir, pkl_path=info_train_path)
    update_pkl_infos('sunrgbd', out_dir=out_dir, pkl_path=info_val_path)


def waymo_data_prep(root_path,
                    info_prefix,
                    version,
                    out_dir,
                    workers,
                    max_sweeps=5):
    """Prepare the info file for waymo dataset.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        out_dir (str): Output directory of the generated info file.
        workers (int): Number of threads to be used.
        max_sweeps (int, optional): Number of input consecutive frames.
            Default: 5. Here we store pose information of these frames
            for later use.
    """
    from tools.dataset_converters import waymo_converter as waymo

    splits = [
        'training', 'validation', 'testing', 'testing_3d_camera_only_detection'
    ]
    for i, split in enumerate(splits):
        load_dir = osp.join(root_path, 'waymo_format', split)
        if split == 'validation':
            save_dir = osp.join(out_dir, 'kitti_format', 'training')
        else:
            save_dir = osp.join(out_dir, 'kitti_format', split)
        converter = waymo.Waymo2KITTI(
            load_dir,
            save_dir,
            prefix=str(i),
            workers=workers,
            test_mode=(split
                       in ['testing', 'testing_3d_camera_only_detection']))
        converter.convert()

    from tools.dataset_converters.waymo_converter import \
        create_ImageSets_img_ids
    create_ImageSets_img_ids(osp.join(out_dir, 'kitti_format'), splits)
    # Generate waymo infos
    out_dir = osp.join(out_dir, 'kitti_format')
    kitti.create_waymo_info_file(
        out_dir, info_prefix, max_sweeps=max_sweeps, workers=workers)
    info_train_path = osp.join(out_dir, f'{info_prefix}_infos_train.pkl')
    info_val_path = osp.join(out_dir, f'{info_prefix}_infos_val.pkl')
    info_trainval_path = osp.join(out_dir, f'{info_prefix}_infos_trainval.pkl')
    info_test_path = osp.join(out_dir, f'{info_prefix}_infos_test.pkl')
    update_pkl_infos('waymo', out_dir=out_dir, pkl_path=info_train_path)
    update_pkl_infos('waymo', out_dir=out_dir, pkl_path=info_val_path)
    update_pkl_infos('waymo', out_dir=out_dir, pkl_path=info_trainval_path)
    update_pkl_infos('waymo', out_dir=out_dir, pkl_path=info_test_path)
    GTDatabaseCreater(
        'WaymoDataset',
        out_dir,
        info_prefix,
        f'{info_prefix}_infos_train.pkl',
        relative_path=False,
        with_mask=False,
        num_worker=workers).create()


def semantickitti_data_prep(info_prefix, out_dir):
    """Prepare the info file for SemanticKITTI dataset.

    Args:
        info_prefix (str): The prefix of info filenames.
        out_dir (str): Output directory of the generated info file.
    """
    semantickitti_converter.create_semantickitti_info_file(
        info_prefix, out_dir)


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

    if args.dataset == 'kitti':
        if args.only_gt_database:
            create_groundtruth_database(
                'KittiDataset',
                args.root_path,
                args.extra_tag,
                f'{args.extra_tag}_infos_train.pkl',
                relative_path=False,
                mask_anno_path='instances_train.json',
                with_mask=(args.version == 'mask'))
        else:
            kitti_data_prep(
                root_path=args.root_path,
                info_prefix=args.extra_tag,
                version=args.version,
                out_dir=args.out_dir,
                with_plane=args.with_plane)
    elif args.dataset == 'nuscenes' and args.version != 'v1.0-mini':
        if args.only_gt_database:
            create_groundtruth_database('NuScenesDataset', args.root_path,
                                        args.extra_tag,
                                        f'{args.extra_tag}_infos_train.pkl')
        else:
            train_version = f'{args.version}-trainval'
            nuscenes_data_prep(
                root_path=args.root_path,
                info_prefix=args.extra_tag,
                version=train_version,
                dataset_name='NuScenesDataset',
                out_dir=args.out_dir,
                max_sweeps=args.max_sweeps)
            test_version = f'{args.version}-test'
            nuscenes_data_prep(
                root_path=args.root_path,
                info_prefix=args.extra_tag,
                version=test_version,
                dataset_name='NuScenesDataset',
                out_dir=args.out_dir,
                max_sweeps=args.max_sweeps)
    elif args.dataset == 'nuscenes' and args.version == 'v1.0-mini':
        if args.only_gt_database:
            create_groundtruth_database('NuScenesDataset', args.root_path,
                                        args.extra_tag,
                                        f'{args.extra_tag}_infos_train.pkl')
        else:
            train_version = f'{args.version}'
            nuscenes_data_prep(
                root_path=args.root_path,
                info_prefix=args.extra_tag,
                version=train_version,
                dataset_name='NuScenesDataset',
                out_dir=args.out_dir,
                max_sweeps=args.max_sweeps)
    elif args.dataset == 'lyft':
        train_version = f'{args.version}-train'
        lyft_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            version=train_version,
            max_sweeps=args.max_sweeps)
        test_version = f'{args.version}-test'
        lyft_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            version=test_version,
            max_sweeps=args.max_sweeps)
    elif args.dataset == 'waymo':
        waymo_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            version=args.version,
            out_dir=args.out_dir,
            workers=args.workers,
            max_sweeps=args.max_sweeps)
    elif args.dataset == 'scannet':
        scannet_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            out_dir=args.out_dir,
            workers=args.workers)
    elif args.dataset == 's3dis':
        s3dis_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            out_dir=args.out_dir,
            workers=args.workers)
    elif args.dataset == 'sunrgbd':
        sunrgbd_data_prep(
            root_path=args.root_path,
            info_prefix=args.extra_tag,
            out_dir=args.out_dir,
            workers=args.workers)
    elif args.dataset == 'semantickitti':
        semantickitti_data_prep(
            info_prefix=args.extra_tag, out_dir=args.out_dir)
    elif args.dataset == 'hozon_lane':
        hozon_data_prep_lane(
            root_path=args.root_path,
            json_file=args.json_file,
            dataset_name=args.dataset ,
            dbinfos_type=args.dbinfos_type
        )
    elif args.dataset == 'hozon_obj':
        hozon_data_prep_obj(
            root_path=args.root_path,
            json_file=args.json_file,
            dataset_name=args.dataset,
            dbinfos_type=args.dbinfos_type
        )
    elif args.dataset == 'hozon_obj_lane':
        hozon_data_prep_lane(
            root_path=args.root_path,
            json_file=args.json_file,
            dataset_name=args.dataset,
            dbinfos_type=args.dbinfos_type
        )
    elif args.dataset == 'hozon_occ':
        hozon_data_prep_occ(
            root_path=args.root_path,
            json_file=args.json_file,
            dataset_name=args.dataset ,
            dbinfos_type=None
        )
    else:
        raise NotImplementedError(f'Don\'t support {args.dataset} dataset.')