# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser
# from mmcv import Config
from mmengine.config import Config, ConfigDict, DictAction
import os
import sys
sys.path.append(os.path.abspath('./'))
from mmdet3d.apis import inference_mono_3d_detector, init_model
import mmengine
from mmdet3d.apis import convert_SyncBN
from mmengine.runner import load_checkpoint
from mmdet3d.registry import DATASETS, MODELS
from typing import Optional, Sequence, Union
from inference import inference_detector, prepare_data, prepare_data_nusc, inference_bev_nusc
from tools.data_utils.hozon_data_script.data_converter.hozon_data_occ import HozonDataOcc as HozonData
from tools.dataset_converters.hozon_converter import _fill_trainval_infos
from tools.dataset_converters.update_infos_to_obj import get_empty_standard_data_info,get_empty_img_info,clear_data_info_unused_keys
from mmdet3d.datasets.utils import convert_quaternion_to_matrix
from copy import deepcopy
from mmengine.dataset import Compose, pseudo_collate
from tools.visual.vis_bev_box import VisualBevBox
from tools.visual.show_detection import show_proj_det_result_meshlab2
from mmdet3d.structures import (CameraInstance3DBoxes, DepthInstance3DBoxes, Box3DMode,
                                Det3DDataSample, LiDARInstance3DBoxes,
                                PointData)

import numpy as np
import mmcv
import datetime
from pathlib import Path
import torch
import cv2
import json
from glob import glob
import open3d as o3d
from tqdm import tqdm
from PIL import UnidentifiedImageError
from tools.demo.tos_utils import TosDataHandler
tos_data_handler = TosDataHandler()
import math
from scipy.signal import argrelextrema

class_map = {'smallvehicle':0,'bigtruck':1,'middletruck':2,'minitruck':3,'bigbus':4,'middlebus':5,'minibus':6,'bicycle':7,'emotorbicycle':8,'cyclist':9,'emotorbicyclist':10,'pedestrian':11,'tricyclist':12, 'cone':13, 'waterhorse':14,'crashbarrels':15}
camera_types = ['front_wide', 'front_narrow', 'front_right', 'front_left', 'back', 'back_left', 'back_right']

occ_map_color = [
    [128, 128, 128, 255], # 0, other
    [240, 252, 255, 255], # 1, 路面(Ground), 雪白
    [255,  33,  33, 255], # 2, 交通栅栏(Fence), 大红
    [240, 194,  57, 255], # 3, 路沿(RoadSide), 浅黄色
    [  0, 229,   0, 255], # 4, 自然(Nature), 绿色
    [ 80,  97, 109, 255], # 5, 影响行驶其他凸起物, 墨色
    [158, 217,   0, 255], # 6, 人行道(Sidewalk), 葱绿
    [255, 164,   0, 255], # 0, vehicle, 橙黄
    [141,  75, 187, 255], # 1, pedestrian, 紫色
    [115, 151, 171, 255], # 2, bicyclist, 苍青
    [149,  85,  57, 255], # 3, trafficbarrier, 赭色
]
point_cloud_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
voxel_size = 0.3

def get_bag_list(root):
    bag_list = []
    for root, dirs, files in os.walk(root, topdown=True):
        for name in dirs:
            if name.endswith('.mcap') or name.endswith('.bag'):
                bag_list.append(os.path.join(root, name))
    return bag_list

def get_bag_list_from_file(file_path):
    with open(file_path, 'r') as f:
        bag_list = f.readlines()
    bag_list = [item.strip() for item in bag_list]
    return bag_list

def generate_bag_list(root_dir, data_folder=None, data_txt=None, tos_txt=None, start_index=0, end_index=100000):
    if data_txt != None:
        bag_list = get_bag_list_from_file(data_txt)
    elif tos_txt != None:
        bag_list = get_bag_list_from_file(tos_txt)
    elif data_folder != None:
        bag_list = get_bag_list(os.path.join(root_dir, data_folder))

    mcap_path_list = [item for item in bag_list if item.endswith(".mcap")]
    mcap_path_list = [item.rstrip("/") + "/" for item in bag_list]
    mcap_path_list = mcap_path_list[start_index: end_index]
    
    use_tos = False
    if tos_txt != None:
        use_tos = True
    return mcap_path_list, use_tos

def get_params_data(param_type, params, use_tos):
    intrinsic_scale = (1,1,0,0)

    intrinsics_dict = dict()
    extrinsics_dict = dict()
    cam_dist_dict = dict()
    if param_type == 'SensorCalibration':
        if use_tos:
            param_files = tos_data_handler.ls(params, ['.json'])
        else:
            param_files = glob(f"{params}*.json")
        param_files = [os.path.basename(item) for item in param_files]
        # check param file valid
        for camera_name in camera_types:
            camera_name_extrinsic = 'top_center_lidar-to-' + camera_name + '-extrinsic'
            camera_name_intrinsic = camera_name + '-intrinsic'
            if camera_name_extrinsic+'.json' not in param_files or \
                camera_name_intrinsic+'.json' not in param_files:
                return None
        for camera_name in camera_types:
            camera_name_extrinsic = 'top_center_lidar-to-' + camera_name + '-extrinsic'
            camera_name_intrinsic = camera_name + '-intrinsic'
            extrinsic_path = f"{params}{camera_name_extrinsic}.json"
            intrinsic_path = f"{params}{camera_name_intrinsic}.json"
            if use_tos:
                content = tos_data_handler.read_file(extrinsic_path)
                json_dict_extrinsic = json.loads(content)
                content = tos_data_handler.read_file(intrinsic_path)
                json_dict_intrinsic = json.loads(content)
            else:
                with open(extrinsic_path) as f:
                    json_dict_extrinsic = json.load(f)
                with open(intrinsic_path) as f:
                    json_dict_intrinsic = json.load(f)
            
            extrinsic_mat = np.array(json_dict_extrinsic[camera_name_extrinsic]['param']['sensor_calib']['data'])
            lidar2cam_t = extrinsic_mat[:3,3]
            lidar2cam_r = extrinsic_mat[:3,:3]

            extrinsics=dict(
                    translation=lidar2cam_t,
                    rotation=lidar2cam_r
            ) #cam2ego
            extrinsics_dict[camera_name] = extrinsics

            intrinsic_mat = np.array(json_dict_intrinsic[camera_name_intrinsic]['param']['cam_K']['data'])
            cam_dist = np.array(json_dict_intrinsic[camera_name_intrinsic]['param']['cam_dist']['data'])
            cam_dist_dict[camera_name] = cam_dist
            if camera_name == 'front_wide':
                intrinsic_mat[0,:] *= intrinsic_scale[0] # scale_x
                intrinsic_mat[1,:] *= intrinsic_scale[1] # scale_y
                intrinsic_mat[0,2] -= intrinsic_scale[2] # crop_x
                intrinsic_mat[1,2] -= intrinsic_scale[3] # crop_y
            if camera_name == 'front_narrow':
                intrinsic_mat[0,:] *= 0.5 # scale_x
                intrinsic_mat[1,:] *= 0.5 # scale_y
            intrinsics_dict[camera_name] = intrinsic_mat

    param_data = dict(
        intrinsics=intrinsics_dict,
        extrinsics=extrinsics_dict,
        cam_distort=cam_dist_dict
    )
    # for key in extrinsics_dict:
    #     print(key, extrinsics_dict[key])
    return param_data

def rewrite_pcd(pcd_path):
    if ":" in pcd_path:
        tensor = tos_data_handler.read_pcd(pcd_path)
    else:
        tensor = o3d.t.io.read_point_cloud(pcd_path)
    
    point_xyz = tensor.point['positions'].numpy()
    point_intensity = tensor.point['intensity'].numpy()

    if (point_intensity.max() > 1):
        point_intensity = point_intensity / 255.
    
    points = np.concatenate((point_xyz, point_intensity), axis=1)
    points = points.reshape(-1, 4).astype(np.float32)

    bin_path = pcd_path.replace('.pcd', '.bin')

    if ":" in bin_path:
        tos_data_handler.put_pcd_bin(bin_path, points)
    else:
        points.tofile(bin_path)
    return bin_path

def rewrite_img(img_path):
    if ":" in img_path:
        img = tos_data_handler.read_img(img_path)
    else:
        img = mmcv.imread(img_path)
    scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')

    new_file = img_path.rsplit('.',1)[0] + '.resize.jpg'
    if ":" in img_path:
        tos_data_handler.put_img(new_file, scaled_img)
    else:
        mmcv.imwrite(scaled_img, new_file)
    return new_file

def check_data_valid(seq_path):
    if ":" in seq_path:
        file_list = tos_data_handler.ls(seq_path)
    else:
        file_list = [e for e in glob(f'{seq_path}/*')]
    path_dict = {
        71: None,
        73: None,
        75: None,
        76: None,
        77: None,
        78: None,
        83: None,
        'dds_10': None,
        'st': None,
    }

    cam_ids = [73, 71, 78, 76, 83, 75, 77]
    for idx, cam_id in enumerate(cam_ids):
        for file in file_list:
            if cam_id == 71 or cam_id == 73:
                if f"camera-{cam_id}" in file and "resize.jpg" in file:
                    path_dict[cam_id] = file
                    break
                elif f"camera-{cam_id}" in file and path_dict[cam_id] == None:
                    path_dict[cam_id] = file
            else:
                if f"camera-{cam_id}" in file:
                    path_dict[cam_id] = file
                    break
    for file in file_list:
        if ('point-cloud-dds-10' in file or 'hesai-lidar' in file) and ".bin" in file:
            path_dict['dds_10'] = file
            break
        elif 'point-cloud-dds-10' in file or 'hesai-lidar' in file:
            path_dict['dds_10'] = file
    
    for file in file_list:
        if 'st-lidar' in file and ".pcd" in file:
            path_dict['st'] = file
            break

    valid = True
    for cam_id in cam_ids:
        valid = valid & (path_dict[cam_id] != None)
    valid = valid & (path_dict['dds_10'] != None)

    if valid:
        if "resize.jpg" not in path_dict[71]:
            path_dict[71] = rewrite_img(path_dict[71])
        if "resize.jpg" not in path_dict[73]:
            path_dict[73] = rewrite_img(path_dict[73])
        if ".bin" not in path_dict['dds_10']:
            path_dict['dds_10'] = rewrite_pcd(path_dict['dds_10'])

    return valid, path_dict

def getHozonData(root_dir, filter_mode='occlude', param_type='SensorCalibration', mcap_path_list=[], use_tos=False):

    camera_map = {
        'front_wide': 73,
        'front_narrow': 71,
        'front_right': 78,
        'front_left': 76,
        'back': 83,
        'back_left': 75,
        'back_right': 77
    }
    
    train_hozon_infos = []
    print("create data info...")
    for idx, mcap_path in enumerate(tqdm(mcap_path_list)):
        params = f"{mcap_path}param/"
        params_data = get_params_data(param_type, params, use_tos)
        if params_data == None:
            continue
        if use_tos:
            seq_list = tos_data_handler.lsd_cmd(f"{mcap_path}label_file/")
            seq_list.sort()
        else:
            seq_list = glob(f"{mcap_path}/label_file/*")
            seq_list.sort()
        for seq_idx, seq in enumerate(seq_list):
            valid, path_dict = check_data_valid(seq)
            # data数据不完整
            if not valid:
                continue
            
            info_token = seq.replace('/','-')
            tmp_data_info = {
                'lidar_path': path_dict['dds_10'],
                'token': info_token,
                'cams': dict(),
                'lidar2ego_translation': np.zeros(3),
                'lidar2ego_rotation':np.array([1.0, 0.0, 0.0, 0.0]), 
                'ego2global_translation': np.zeros(3),
                'ego2global_rotation': np.array([1.0, 0.0, 0.0, 0.0]),
                'timestamp': os.path.basename(seq),
            }
            for cam in camera_types:
                tmp_data_info['cams'][cam] = {
                    'sensor2ego_translation': np.zeros(3),
                    'sensor2ego_rotation':np.array([1.0, 0.0, 0.0, 0.0]), 
                    'lidar2sensor_translation': np.zeros(3),
                    'lidar2sensor_rotation':np.array([1.0, 0.0, 0.0, 0.0])
                }
                tmp_data_info['cams'][cam]['data_path'] = path_dict[camera_map[cam]]
                tmp_data_info['cams'][cam]['type'] = cam
                tmp_data_info['cams'][cam]['timestamp'] = os.path.basename(seq)
                tmp_data_info['cams'][cam]['image_token'] = os.path.basename(tmp_data_info['cams'][cam]['data_path'])
                tmp_data_info['cams'][cam]['image_id'] = os.path.basename(tmp_data_info['cams'][cam]['data_path'])
                tmp_data_info['cams'][cam]['lidar2sensor_rotation'] = params_data['extrinsics'][cam]['rotation']
                tmp_data_info['cams'][cam]['lidar2sensor_translation'] = params_data['extrinsics'][cam]['translation']
                tmp_data_info['cams'][cam]['cam_intrinsic'] = params_data['intrinsics'][cam]
                tmp_data_info['cams'][cam]['cam_distortion'] = params_data['cam_distort'][cam]
            train_hozon_infos.append(tmp_data_info)
    print(f"create data info done: {len(train_hozon_infos)}")

    return train_hozon_infos

def main():
    parser = ArgumentParser()
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
    parser.add_argument(
        '--root_dir', type=str, default=None, help='image_folder')
    parser.add_argument(
        '--data_folder', type=str, default=None, help='image_folder')
    parser.add_argument(
        '--data_txt', type=str, default=None,  help='bag list')
    parser.add_argument(
        '--tos_txt', type=str, default=None,  help='tos bag list')
    parser.add_argument(
        '--anno_folder', type=str, default=None, help='obj anno folder')
    parser.add_argument(
        '--show_dir', type=str, default=None, help='dir to save results')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--filter_score_thr_file', type=str, default=0.2, help='bbox score threshold')
    parser.add_argument(
        '--param-name', type=str, default='param', help='param')
    parser.add_argument(
        '--mode', type=str, default='bev', help='bev or mono3d')
    parser.add_argument(
        '--nviews', type=int, default=7, help='bev or mono3d')
    parser.add_argument(
        '--scale_factor', type=int, default=2, help='bev or mono3d')
    parser.add_argument(
        '--scale_factor_img', type=int, default=2, help='bev or mono3d')
    parser.add_argument(
        '--canva_size', type=tuple, default=(2000,5600), help='bev or mono3d')
    parser.add_argument(
        '--show_range', type=tuple, default=(30,30), help='bev or mono3d')
    # parser.add_argument(
    #     '--input-shape', type=tuple, default=(1280,800), help='bev or mono3d')
    parser.add_argument(
        '--input-shape', type=tuple, default=(800,480), help='bev or mono3d')
    parser.add_argument(
        '--interval', type=int, default=10, help='bev or mono3d')
    parser.add_argument(
        '--show',
        action='store_true',
        help='show online visualization results')
    parser.add_argument(
        '--test',
        action='store_true',
        help='show online visualization results')
    parser.add_argument(
        '--vis-bev',
        action='store_true',
        help='show online visualization results')
    parser.add_argument(
        '--draw-gt',
        action='store_true',
        help='show groundtruth')
    parser.add_argument(
        '--use_preprocess',
        action='store_true',
        help='use_preprocess ')
    parser.add_argument(
        '--draw-pred',
        action='store_true',
        help='show groundtruth')
    parser.add_argument(
        '--show-lidar',
        action='store_true',
        help='show groundtruth')
    parser.add_argument(
        '--show-sigle-view',
        action='store_true',
        help='show online visualization results')
    parser.add_argument(
        '--snapshot',
        action='store_true',
        help='whether to save online visualization results')
    parser.add_argument(
        '--start_index', type=int, default=0, help='start index')
    parser.add_argument(
        '--end_index', type=int, default=100000, help='end index')
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)

    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)

    mcap_path_list, use_tos = generate_bag_list(args.root_dir, data_folder=args.data_folder, data_txt=args.data_txt, tos_txt=args.tos_txt)
    start_index = args.start_index
    end_index = min(args.end_index, len(mcap_path_list))

    print('Start inference')
    for index in range(start_index, end_index):
        print(index, '/', start_index, '-', end_index)

        train_hozon_infos = getHozonData(args.root_dir, filter_mode='occlude', param_type='SensorCalibration', 
                                mcap_path_list=mcap_path_list[index: index+1], use_tos=use_tos)

        converted_list = []
        for i, ori_info_dict in enumerate(train_hozon_infos):
            temp_data_info = get_empty_standard_data_info(
                camera_types=camera_types)
            # temp_data_info['map_location'] = ori_info_dict['map_location']
            temp_data_info['sample_idx'] = i
            temp_data_info['token'] = ori_info_dict['token']
            temp_data_info['ego2global'] = convert_quaternion_to_matrix(
                ori_info_dict['ego2global_rotation'],
                ori_info_dict['ego2global_translation'])
            temp_data_info['lidar_points']['num_pts_feats'] = ori_info_dict.get(
                'num_features', 5)
            temp_data_info['lidar_points']['lidar_path'] = Path(
                ori_info_dict['lidar_path'])
            temp_data_info['lidar_points'][
                'lidar2ego'] = convert_quaternion_to_matrix(
                    ori_info_dict['lidar2ego_rotation'],
                    ori_info_dict['lidar2ego_translation'])
            # bc-breaking: Timestamp has divided 1e6 in pkl infos.
            temp_data_info['timestamp'] = float(ori_info_dict['timestamp']) / 1e6
            temp_data_info['images'] = {}

            bboxes_3d_type='lidar'
            bbox_3d_class = {
                'lidar': LiDARInstance3DBoxes,
                'depth': DepthInstance3DBoxes,
                'cam': CameraInstance3DBoxes
            }
            temp_data_info['box_type_3d'] = bbox_3d_class[bboxes_3d_type]

            for cam in ori_info_dict['cams']:
                empty_img_info = get_empty_img_info()
                empty_img_info['img_path'] = Path(
                    ori_info_dict['cams'][cam]['data_path'])
                empty_img_info['cam2img'] = ori_info_dict['cams'][cam][
                    'cam_intrinsic'].tolist()
                # empty_img_info['sample_data_token'] = ori_info_dict['cams'][cam][
                #     'sample_data_token']
                # bc-breaking: Timestamp has divided 1e6 in pkl infos.
                empty_img_info[
                    'timestamp'] = float(ori_info_dict['cams'][cam]['timestamp']) / 1e6
                empty_img_info['cam2ego'] = convert_quaternion_to_matrix(
                    ori_info_dict['cams'][cam]['sensor2ego_rotation'],
                    ori_info_dict['cams'][cam]['sensor2ego_translation'])
                lidar2sensor = np.eye(4)
                # rot = ori_info_dict['cams'][cam]['sensor2lidar_rotation']
                # trans = ori_info_dict['cams'][cam]['sensor2lidar_translation']
                # lidar2sensor[:3, :3] = rot.T
                # lidar2sensor[:3, 3:4] = -1 * np.matmul(rot.T, trans.reshape(3, 1))
                rot = ori_info_dict['cams'][cam]['lidar2sensor_rotation']
                trans = ori_info_dict['cams'][cam]['lidar2sensor_translation']
                lidar2sensor[:3, :3] = rot
                lidar2sensor[:3, 3:4] = trans.reshape(3,1)
                empty_img_info['lidar2cam'] = lidar2sensor.astype(
                    np.float32).tolist()
                temp_data_info['images'][cam] = empty_img_info
                
            ignore_class_name = set()
            temp_data_info, _ = clear_data_info_unused_keys(temp_data_info)
            converted_list.append(temp_data_info)

        # build the data pipeline
        test_pipeline = deepcopy(cfg.test_dataloader.dataset.pipeline)
        test_pipeline = Compose(test_pipeline)
        
        print(f"start inference: {len(converted_list)} ...")
        for idx, item_info in enumerate(tqdm(converted_list)):
            out_folder = str(item_info['images']['front_wide']['img_path'].parent)
            seq_name = item_info['images']['front_wide']['img_path'].parent.name
            save_npy_file = os.path.join(out_folder, seq_name + "_occ25d.npy")

            if use_tos:
                if tos_data_handler.exist(save_npy_file):
                    continue
            else:
                if os.path.exists(save_npy_file):
                    continue
            
            data_ = test_pipeline(item_info)
                
            results, data_new = inference_bev_nusc(model, data_)

            if args.anno_folder != None:
                gt_npy_path = out_folder.replace(os.path.join(args.root_dir, args.data_folder), 
                                            os.path.join(args.root_dir, args.anno_folder)).rstrip("/") + "_25d.npy"
                save_to_img(os.path.join(out_folder, seq_name + "_occ25d.png"), results[0].pred_occ, item_info=item_info, gt_npy_path=gt_npy_path)
            else:
                save_to_img(os.path.join(out_folder, seq_name + "_occ25d.png"), results[0].pred_occ, item_info=item_info, use_tos=use_tos)
            save_to_npy(save_npy_file, results[0].pred_occ, use_tos=use_tos)

            if args.show_dir:
                infer_folder = os.path.dirname(out_folder).replace(os.path.join(args.root_dir, args.data_folder),
                                                                    os.path.join(args.root_dir, args.show_dir))
                Path(infer_folder).mkdir(exist_ok=True, parents=True)
                os.system(f"cp {os.path.join(out_folder, seq_name + '_occ25d.png')} {infer_folder}")
    print(f"start inference done")


def get_7v_img(item_info, occ_size):
    if ":" in str(item_info['images']["front_wide"]["img_path"]):
        img_73 = tos_data_handler.read_img(str(item_info['images']["front_wide"]["img_path"]))
        img_71 = tos_data_handler.read_img(str(item_info['images']["front_narrow"]["img_path"]))
        img_83 = tos_data_handler.read_img(str(item_info['images']["back"]["img_path"]))
    else:
        img_73 = cv2.imread(str(item_info['images']["front_wide"]["img_path"]))
        img_71 = cv2.imread(str(item_info['images']["front_narrow"]["img_path"]))
        img_83 = cv2.imread(str(item_info['images']["back"]["img_path"]))

    img_cat = np.concatenate([img_73, img_71, img_83], axis=0)
    resize_ratio = min(occ_size[0] / img_cat.shape[0], occ_size[1] / img_cat.shape[1])
    resize_w, reseize_h = int(resize_ratio * img_cat.shape[0]), int(resize_ratio * img_cat.shape[1])
    img_cat = cv2.resize(img_cat, (reseize_h, resize_w))
    img_cat = cv2.copyMakeBorder(img_cat, 0, occ_size[0] - img_cat.shape[0], 0, occ_size[1] - img_cat.shape[1], 0)
     
    return img_cat

def draw_center_cross(img, center):
    img[-center[0]-30:-center[0]+30, center[1]:center[1]+1, :] = [33,33,255]
    img[-center[0]:-center[0]+1, center[1]-30:center[1]+30, :] = [33,33,255]
    
def points_to_img(lidar_pc_st, pc_range, occ_size, voxel_size):
    lidar_pc_st = lidar_pc_st.cpu().numpy()
    mask = (lidar_pc_st[:, 0] > pc_range[0]) & (lidar_pc_st[:, 0] < (pc_range[3]) - 1) & \
                (lidar_pc_st[:, 1] > pc_range[1]) & (lidar_pc_st[:, 1] < (pc_range[4]) - 1) & \
                (lidar_pc_st[:, 2] > pc_range[2]) & (lidar_pc_st[:, 2] < (pc_range[5]) - 1)
    lidar_pc_st = lidar_pc_st[mask]

    lidar_pc_st_2d = np.zeros([occ_size[0], occ_size[1]])
    pcd_np_st = lidar_pc_st
    pcd_np_st[:, 0] = (pcd_np_st[:, 0] - pc_range[0]) / voxel_size
    pcd_np_st[:, 1] = (pcd_np_st[:, 1] - pc_range[1]) / voxel_size
    pcd_np_st = np.floor(pcd_np_st).astype(np.int32)

    lidar_pc_st_2d[pcd_np_st[:, 0], pcd_np_st[:, 1]] = 1
    lidar_pc_st_2d = (lidar_pc_st_2d) * 255
    lidar_pc_st_cv = np.repeat(lidar_pc_st_2d[:,:,np.newaxis], repeats=3, axis=2).astype(np.uint8)
    return lidar_pc_st_cv

def zoom_in_img(img, center, scale=4):
    height, width = img.shape[:2]
    # pc_range
    front = math.ceil((height - center[0]) / scale)
    back = center[0] // scale
    left = (width - center[1]) // scale
    right = center[1] // scale
    img_part = img[(center[0] - back) : (center[0] + front), (center[1] - left) : (center[1] + right)]

    upsampled_img = np.repeat(np.repeat(img_part, scale, axis=0), scale, axis=1)
    return upsampled_img

def get_roadside(roadside_values):
    roadside = np.zeros_like(roadside_values)
    tmp = roadside_values.copy()
    tmp[roadside_values < 0.5] = 0
    for idx, row in enumerate(tmp):
        max_ind = argrelextrema(row, np.greater)
        roadside[idx][max_ind] = 1
    return roadside

def save_to_img(file_path, pred, item_info=None, gt_npy_path=None, use_tos=False, use_line_center=True):

    C, H, W = pred['output_fine'].shape

    occ_size = [W, H]
    center = (np.array([-point_cloud_range[0], -point_cloud_range[1]]) * np.array(occ_size) / \
        np.array([point_cloud_range[3] - point_cloud_range[0], point_cloud_range[4] - point_cloud_range[1]])).astype(np.int32)

    img_7v = get_7v_img(item_info, occ_size)
    
    max_indices = np.argmax(pred['output_fine'], axis=0)
    max_values = np.max(pred['output_fine'], axis=0)
    indices = max_indices[np.newaxis, :, :].transpose(2, 1, 0)
    scores = max_values[np.newaxis, :, :].transpose(2, 1, 0)
    img = np.zeros((W, H, 3), dtype=np.uint8)
    for i in range(W):
        for j in range(H):
            score = scores[i, j, 0]
            lb = 0 if score < 0.1 else indices[i, j, 0]
            img[i, j, :] = occ_map_color[lb][:3]
    img_dt = img[:,:,::-1]

    roadside_values = pred['output_roadside_fine'][1, :, :].transpose(1, 0)
    if use_line_center:
        roadside_values = get_roadside(roadside_values)

    img = np.zeros((W, H, 3), dtype=np.uint8)
    for i in range(W):
        for j in range(H):
            score = roadside_values[i, j]
            img[i, j, :] = [0, 0, 0] if score > 0.6 else [255, 255, 255]
    img_dt_roadside = img[:,:,::-1]

    zoom_in_occ = zoom_in_img(img_dt, center)
    zoom_in_roadside = zoom_in_img(img_dt_roadside, center)
    compare_occ_roadside = cv2.addWeighted(zoom_in_occ, 0.5, zoom_in_roadside, 0.5, 0)

    # img_height_dt
    pred_h_fine = pred['output_height_fine'].transpose(2, 1, 0)
    pred_h_fine = 255 * (pred_h_fine - pred_h_fine.min()) / (pred_h_fine.max() - pred_h_fine.min())
    pred_h_fine = np.repeat(pred_h_fine.astype(np.uint8), 3, axis=2)

    # hesai points img
    img_hesai_pts = points_to_img(item_info['points'], point_cloud_range, occ_size, voxel_size)

    if gt_npy_path != None and os.path.exists(gt_npy_path):
        # label gt
        data_2d_gt = np.load(gt_npy_path)
        label_gt = data_2d_gt[:, :, 0].astype(np.int32)
        img = np.zeros((W, H, 3), dtype=np.uint8)
        for i in range(W):
            for j in range(H):
                img[i, j, :] = occ_map_color[label_gt[i, j]][:3]
        img_gt = img[:,:,::-1]

        # height gt
        img_gt_height = (data_2d_gt[:, :, 1] + 3) * 255 / 8
        img_gt_height_cv = np.repeat(max_img[:,:,np.newaxis], repeats=3, axis=2).astype(np.uint8)[::-1,::-1,:]

        img_list = [img_dt[::-1,::-1], img_dt_roadside[::-1,::-1], pred_h_fine[::-1,::-1], compare_occ_roadside[::-1,::-1], \
            img_gt[::-1,::-1], img_gt_height_cv[::-1,::-1], img_hesai_pts[::-1,::-1], img_7v]
        for img in img_list[:-1]:
            draw_center_cross(img, center)
        img_all = np.concatenate(img_list, axis=1)
    else:
        img_list = [img_dt[::-1,::-1], img_dt_roadside[::-1,::-1], pred_h_fine[::-1,::-1], compare_occ_roadside[::-1,::-1], \
            img_hesai_pts[::-1,::-1], img_7v]
        for img in img_list[:-1]:
            draw_center_cross(img, center)
        img_all = np.concatenate(img_list, axis=1)

    if use_tos:
        tos_data_handler.put_img(file_path, img_all)
    else:
        cv2.imwrite(file_path, img_all)

def save_to_npy(file_path, pred, use_tos=False):

    C, H, W = pred['output_fine'].shape
    
    max_indices = np.argmax(pred['output_fine'], axis=0)
    max_values = np.max(pred['output_fine'], axis=0)
    indices = max_indices[np.newaxis, :, :].transpose(2, 1, 0)
    scores = max_values[np.newaxis, :, :].transpose(2, 1, 0)
    pred_label = np.zeros((W, H), dtype=np.int32)
    for i in range(W):
        for j in range(H):
            score = scores[i, j, 0]
            lb = 0 if score < 0.1 else indices[i, j, 0]
            pred_label[i, j] = lb

    roadside_values = pred['output_roadside_fine'][1, :, :].transpose(1, 0)
    pred_roadside = np.zeros((W, H), dtype=np.int32)
    for i in range(W):
        for j in range(H):
            score = roadside_values[i, j]
            pred_roadside[i, j] = 1 if score > 0.6 else 0

    # img_height_dt
    pred_h_fine = pred['output_height_fine'].transpose(2, 1, 0)
    pred_h_fine = np.squeeze(pred_h_fine, axis=2)

    pred_occ_25d = np.concatenate([pred_label[:,:,np.newaxis], 
                                        pred_h_fine[:,:,np.newaxis],
                                        pred_roadside[:,:,np.newaxis],
                                        ], axis=2)

    if use_tos:
        tos_data_handler.put_npy(file_path, pred_occ_25d)
    else:
        np.save(file_path, pred_occ_25d)

if __name__ == '__main__':
    main()
