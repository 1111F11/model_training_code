
from pathlib import Path
import json
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion
import argparse
import numpy as np
from distutils.util import strtobool
import mmcv
from glob import glob
from tqdm import tqdm
import os
import pickle
from projects.mmdet3d_plugin.datasets.hozon_dataset import HozonDataset
from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4 import HozonDataV4 as HozonData
from tools.data_converter.hozon_converter import _fill_trainval_infos
from mmcv import Config
from pathlib import Path
from argparse import ArgumentParser
class HozonDataFolder:
    """
    class NuscData: load nusc pkl

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """
    def __init__(self, config, args, save_pkl_folder='./pkl_test'):
        
        # self.info_path_list = []
        # self.datasets = []
        # pkl_path = os.path.join(config.data_root, config.val_pkl)
        # info_path = pkl_path
        # print('info_path: ', info_path)
        # self.data_infos = pickle.load(open(info_path, 'rb'))['infos']
        del config.data.val['type']
        del config.data.train['type']
        self.hozon_data = HozonData(args.root_dir, args.date_folder, filter_folder=None, is_test=args.test, 
                filter_mode='occlude', param_type='SensorCalibration', param_name=args.param_name, data_folder='data', 
                intrinsic_scale=(0.5, 0.5, 0, 0), nviews=args.nviews, anno_folder_seq=None)
        train_hozon_infos = _fill_trainval_infos(self.hozon_data, is_test=args.test, dataset_type=config.dataset_type)
        metadata = dict(version='test')
        data = dict(infos=train_hozon_infos, metadata=metadata)
        Path(save_pkl_folder).mkdir(parents=True, exist_ok=True)
        info_path = Path(save_pkl_folder, args.date_folder + '.pkl')
        mmcv.dump(data, info_path)
        config.data.val.ann_file = info_path
        config.data.val.test_mode = True
        self.data_infos = HozonDataset(**config.data.val)
        self.cam_sort_type = self.hozon_data.cam_sort_id
        
    def get_example(self, index):
        return self.data_infos[index]

    def get_frame_nums(self):
        return len(self.data_infos)

    
    def get_cam_dist(self, index):
        return None
    
    def get_lidar_path(self, index):
        input_dict = self.data_infos[index]
        return input_dict['img_metas'][0].data['pts_filename']

    def get_gt_bbox(self, index):
        boxes = self.hozon_data.get_boxes(index)
        boxes_token = [b.token for b in boxes]
        annotations = self.hozon_data.get_annotations(index)
        locs = np.array([b.center for b in boxes]).reshape(-1, 3) #x,y,z
        if len(boxes) == 0:
            dims = np.zeros((0,3))
        else:
            dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)

        rots = np.array([b.orientation.yaw_pitch_roll[0]
                            for b in boxes]).reshape(-1, 1)
        velocity = np.array(
            [(0.0,0.0) for anno in annotations])
        valid_flag = np.array(
            [(anno['num_lidar_pts']) > 0
                for anno in annotations],
            dtype=bool).reshape(-1)
        names = [b.name for b in boxes]
        gt_names_3d = np.array(names)
        #gt_boxes is : (x,y,z, l, w, h)
        gt_boxes = np.concatenate([locs, dims[:, [1, 0, 2]], rots], axis=1)
        assert len(gt_boxes) == len(
            annotations), f'{len(gt_boxes)}, {len(annotations)}'
        gt_labels_3d = []
        for cat in gt_names_3d:
            if cat in self.hozon_data.CLASSES:
                gt_labels_3d.append(self.hozon_data.CLASSES.index(cat))
            else:
                gt_labels_3d.append(-1)
            # assert cat in self.CLASSES
        gt_labels_3d = np.array(gt_labels_3d)
        gt_bboxes = dict()
        gt_bboxes['gt_bboxes_3d'] = gt_boxes
        gt_bboxes['gt_labels_3d'] = gt_labels_3d
        gt_bboxes['global_id'] = boxes_token
        return gt_bboxes
    
def parse_args():
    parser = ArgumentParser(description='Train a detector')
    parser.add_argument('root_dir', help='train config file path')
    parser.add_argument('date_folder', help='the dir to save logs and models')
    parser.add_argument('config', help='Config file')
    parser.add_argument(
        '--test',
        action='store_true',
        help='show online visualization results')
    parser.add_argument('--param-name', type=str, default='demo', help='dir to save results')
    parser.add_argument('--nviews', type=int, default=7, help='bev or mono3d')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    # args = parse_args()
    import sys
    cur_dir = os.getcwd()
    sys.path.append(cur_dir+'/tools')
    parser = ArgumentParser(description='Train a detector')
    args = parser.parse_args()
    args.root_dir='data/hozon_dataset'
    args.date_folder='20220928_82_special_car'
    args.config='projects/configs/bevod_3_403/bevod_3_r50_c5_800x480_h4_l3_q900_20230403_7v_class7_range150_v4_dir_w5_binary_clshead.py'
    args.test=False
    args.param_name='20220928_82_special_car'
    args.nviews = 7
    cfg = Config.fromfile(args.config)
    hozon_data = HozonDataFolder(cfg, args)
    for i in range(hozon_data.get_frame_nums()):
        example = hozon_data.get_example(i)
        
    
    
    # print(data.get_category_counter())
    # param_data = data.get_params_data()
    # for i in range(len(data.image_path_list)):
    # #     boxes = data.get_boxes(i)
    # #     # print(boxes)
    #     image_path = data.get_sort_image_paths(i)
    #     print(image_path)