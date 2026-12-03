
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
from projects.BEVLane.lane.dataset.hozon_local_map_dataset import HozonLocalMapDataset
from projects.BEVLane.lane.dataset.hozon_local_map_dataset_v2 import HozonLocalMapDatasetV2
from projects.BEVLane.lane.dataset.hozon_local_map_dataset_v3 import HozonLocalMapDatasetV3
from projects.BEVLane.lane.dataset.hozon_local_map_senmantic_dataset_v2 import HozonLocalMapSemanticDatasetV2
from mmengine import Config
from mmengine import build_from_cfg
class HozonDataLane:
    """
    class NuscData: load nusc pkl

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """
    def __init__(self, config, nviews=2, use_seg=False, show_gt=True):
        
        # self.info_path_list = []
        # self.datasets = []
        # pkl_path = os.path.join(config.data_root, config.val_pkl)
        # info_path = pkl_path
        # print('info_path: ', info_path)
        # self.data_infos = pickle.load(open(info_path, 'rb'))['infos']
        if show_gt == True:
            dataset_type=config.val_dataloader.dataset['type']
            del config.val_dataloader.dataset['type']
            config.val_dataloader.dataset['test_mode']=False
            dataset = config.val_dataloader.dataset
        else:
            del config.test_dataloader.dataset['type']
            config.test_dataloader.dataset['test_mode']=True
            dataset = config.test_dataloader.dataset
            dataset.load_eval_anns = False
        # self.img_norm_cfg = config.img_norm_cfg
        if use_seg:
            self.data_infos = HozonLocalMapSemanticDatasetV2(**dataset)
        else:
            self.data_infos = HozonLocalMapDatasetV3(**dataset)
        # self.data_infos = build_from_cfg(**config.val_dataloader.dataset)
        # self.data_infos = self.data_infos_map['data_infos']
        # data_info = self.data_infos[0]
        if nviews == 2:
            self.cam_sort_type = ['front_wide', 'front_narrow']
        elif nviews == 7:
            self.cam_sort_type = ['front_wide', 'front_narrow', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
    
    def get_example(self, index):
        return self.data_infos[index]

    def get_frame_nums(self):
        return len(self.data_infos)

    def get_sort_lidar2cam_img(self):
        """get_sort_lidar2cam_img.
         Returns:
            dict: list of lidar2img[4x4], lidar2cam[4x4], intrinsics[4x4]
        """
        info = self.data_infos[0]
        lidar2cam_rts = []
        lidar2img_rts = []
        cam_intrinsics = []
        cam_dists = []
        
        for cam_type, cam_info in info['cams'].items():
            lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
            lidar2cam_t = cam_info[
                'sensor2lidar_translation'] @ lidar2cam_r.T
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = lidar2cam_r.T
            lidar2cam_rt[3, :3] = -lidar2cam_t
            intrinsic = cam_info['cam_intrinsic']
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            lidar2img_rt = (viewpad @ lidar2cam_rt.T)
            cam_intrinsics.append(viewpad)
            lidar2img_rts.append(lidar2img_rt)
            lidar2cam_rts.append(lidar2cam_rt)
            # self.cam_sort_type.append(cam_type)
        return lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists

    
    def get_lidar_path(self, index):
        return []

    def get_can_bus(self, index):
        info = self.data_infos[index]
        return info['can_bus']

    def get_gt_lanes(self, index):
        gt_labels = self.data_infos[index]['gt_labels_3d_lane'].data.numpy()
        if self.data_infos.lane_method_para == 'polyline':
            gt_shifts_pts = self.data_infos[index]['gt_bboxes_3d_lane'].data.shift_fixed_num_sampled_points_v2
        elif self.data_infos.lane_method_para == 'bezier':
            gt_shifts_pts =  self.data_infos.bezier_lane.get_points(self.data_infos[index]['gt_bboxes_3d_lane'].data, 11, point_dim=self.data_infos.code_size)
        return gt_shifts_pts

    def get_image_path(self, index):
        return self.data_infos[index]['img_metas'][0].data['filename']

    # def get_next(self, count):

    # def get_prev(self, count):

    # def get_image_token(self, index, cam_type):
    #     return self.image_token_list[index][cam_type]

    # def get_image_id(self, index, cam_type):
    #     return self.image_token_list[index][cam_type]

    def get_sort_image_paths(self, index):
        info = self.data_infos[index]
        image_paths = []
        for cam_type, cam_info in info['cams'].items():
            image_paths.append(cam_info['data_path'])
        return image_paths

    
    
# def parse_args():
#     parser = argparse.ArgumentParser(description='Train a detector')
#     parser.add_argument('root_path', help='train config file path')
#     parser.add_argument('date_folder', help='the dir to save logs and models')
#     args = parser.parse_args()
#     return args

if __name__ == '__main__':
    data_root = './data/nuscenes'
    pkl_file='nuscenes_infos_temporal_train.pkl'
    # filter_mode= 'None'
    config = '/home/lengjing/Documents/code/dl_framework/projects/configs/bevlane_1/bevlane_1_nus/bevlane_1_tiny_r50_nus.py'
    cfg = Config.fromfile(config)
    nusc_data = NuscDataLane(cfg)
    lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists = nusc_data.get_sort_lidar2cam_img()
    for i in range(nusc_data.get_frame_nums()):
        lidar_path = nusc_data.get_lidar_path(i)
        # input camera sort: ['23','27','25', '33','26', '28']
        image_paths = nusc_data.get_sort_image_paths(i)
        imgs = []
        for name in image_paths:
            if name == 'None':
                img = np.zeros((1080,1920,3), np.uint8)
            else:
                img = mmcv.imread(name)
            imgs.append(img)
        imgs = np.stack(imgs, axis=-1)
        
    
    
    # print(data.get_category_counter())
    # param_data = data.get_params_data()
    # for i in range(len(data.image_path_list)):
    # #     boxes = data.get_boxes(i)
    # #     # print(boxes)
    #     image_path = data.get_sort_image_paths(i)
    #     print(image_path)