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
from tools.data_utils.hozon_data_script.data_converter.hozon_data_obj import HozonDataObj as HozonData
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

# class_map = {'smallvehicle':0, 'bigvehicle':1,'bicycle':2, 'bicyclist':3, 'pedestrian':4, 'tricyclist':5, 'cone':6, 'waterhorse':7 ,'crashbarrels':8}
class_map = {'smallvehicle':0,'bigtruck':1,'middletruck':2,'minitruck':3,'bigbus':4,'middlebus':5,'minibus':6,'bicycle':7,'emotorbicycle':8,'cyclist':9,'emotorbicyclist':10,'pedestrian':11,'tricyclist':12, 'cone':13, 'waterhorse':14,'crashbarrels':15}
camera_types = ['front_wide', 'front_narrow', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
def create_anno_info(data, idx, info):
    boxes = data.get_boxes(idx)
    locs = np.array([b.center for b in boxes]).reshape(-1, 3) #x,y,z
    if len(boxes) == 0:
        dims = np.zeros((0,3))
    else:
        dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)

    rots = np.array([b.orientation.yaw_pitch_roll[0]
                    for b in boxes]).reshape(-1, 1)

    names = [class_map[b.name] for b in boxes]
    names = np.array(names)
    #gt_boxes is : (x,y,z, l, w, h)
    gt_boxes = np.concatenate([locs, dims[:, [1, 0, 2]], rots], axis=1)
    gt_boxes = LiDARInstance3DBoxes(
                gt_boxes,
                box_dim=gt_boxes.shape[-1],
                origin=(0.5, 0.5, 0.5)).convert_to(Box3DMode.LIDAR)
    info['data_samples'][0].gt_instances_3d.bboxes_3d = gt_boxes
    info['data_samples'][0].gt_instances_3d.labels_3d = names
    return info

def main():
    parser = ArgumentParser()
    parser.add_argument('root_dir', help='image_folder')
    parser.add_argument('date_folder', help='image_folder')
    # parser.add_argument('ann', help='ann file')
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--filter_score_thr_file', type=str, default=0.2, help='bbox score threshold')
    parser.add_argument(
        '--show-dir', type=str, default='demo', help='dir to save results')
    parser.add_argument(
        '--param-name', type=str, default='demo', help='dir to save results')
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
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)

    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print("_module_path_",_module_path)   
                #plg_lib = importlib.import_module(_module_path)
                import sys
                sys.path.append(os.path.abspath('.'))
                plg_lib = importlib.import_module(_module_path)
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)
 
    hozon_data = HozonData(args.root_dir, args.date_folder, filter_folder=None, is_test=args.test, 
                filter_mode='occlude', param_type='SensorCalibration', param_name=args.param_name, data_folder='data', 
                intrinsic_scale=(0.5, 0.5, 0, 0), nviews=args.nviews, anno_folder_seq=None)

    if os.path.isdir(os.path.join(args.root_dir, 'anno')):
        for idx in range(len(hozon_data.lidar_path)):
            lidar_path = hozon_data.get_lidar_path(idx)
            lidar_head, _ = os.path.split(lidar_path)
            json_path = lidar_head.replace('data/test-data', 'anno/test-data') + '.json'
            ret = hozon_data.load_anno(json_path, 'occlude')
            hozon_data.boxes_list.append(ret[0])

    train_hozon_infos = _fill_trainval_infos(hozon_data , is_test=True)


    print('Start updating:')
    converted_list = []
    for i, ori_info_dict in enumerate(
            mmengine.track_iter_progress(train_hozon_infos)):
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
   

    define_config(args, cfg)
    visual_bev = VisualBevBox(config=args, is_load=False, cam_sort=hozon_data.cam_sort_type,use_raw_shape=False)

    for i in range(len(converted_list)):
        T1 = datetime.datetime.now()
        log_dir = Path(args.show_dir,'log')
        log_dir.mkdir(parents=True, exist_ok=True)
        data_1=converted_list[i]
        data_ = test_pipeline(data_1)
        result, data_new = inference_bev_nusc(model, data_)
        
        if 0:
            save_pt_json_QA(data_1,result)
        
        T2 = datetime.datetime.now()
        if len(hozon_data.boxes_list) > 0:
            data_new = create_anno_info(hozon_data, i, data_new)
            visual_bev.draw_gt = True
        Path(args.show_dir).mkdir(exist_ok=True, parents=True)

        img_ob = show_proj_det_result_meshlab2(data_new, result, visual_bev, lidar_path= str(data_1['lidar_points']['lidar_path']))
        print("--------s-----", T2-T1)



def define_config(args, cfg):
    args.draw_pred = args.draw_pred
    args.draw_gt = args.draw_gt
    args.show_lidar = args.show_lidar
    args.format = 'image'
   
    args.save_path = args.show_dir
    args.dataset_type = 'hozon'
    args.show_range = (cfg.point_cloud_range[0], cfg.point_cloud_range[1],cfg.point_cloud_range[3],cfg.point_cloud_range[4])
    # args.show_range = (cfg.point_cloud_range[3], cfg.point_cloud_range[4]) 
    # args.show_range = (30, 30)
    # args.interval = cfg.voxel_size[0]
    args.interval = 1.0
    
    args.filter_score_thr = mmengine.load(args.filter_score_thr_file, 'json')['filter_score_thr']
    args.class_names =  cfg.class_names         


def  save_pt_json_QA(data_1, result):
    #save to jsom
	    # 将 Tensor 转换为 list
        boxes_3d_list = result[0].pred_instances_3d.bboxes_3d.tensor.tolist()
        scores_3d_list = result[0].pred_instances_3d.scores_3d.tolist()
        labels_3d_list = result[0].pred_instances_3d.labels_3d.tolist()
        # 构造 JSON 数据
        json_data = {
			"extra": {
				"label": {
					"3D": []
				}
			}
		}

        for j in range(len(labels_3d_list)):
            if scores_3d_list[j] >= 0.2:
                label = {
                    "globalID": j,
                    "position": {
                        "x": boxes_3d_list[j][0],
                        "y": boxes_3d_list[j][1],
                        "z": boxes_3d_list[j][2]
                    },
                    "rotation": {
                        "pitch": "0.0",
                        "roll": "0.0",
                        "yaw": boxes_3d_list[j][6]
                    },
                    "score": scores_3d_list[j],
                    "size": {
                        "length": boxes_3d_list[j][3],
                        "width": boxes_3d_list[j][4],
                        "height":boxes_3d_list[j][5]
                    },
                    "type": HozonData.CLASSES[labels_3d_list[j]],
                }
                json_data["extra"]["label"]["3D"].append(label)

	    # 将数据保存为 JSON 文件
        imglist_filename = str(data_1['filename'][0]).rsplit('/',1)[0]+".json"
        imglist_filename_json_pt=imglist_filename.replace("test-data","anno_pt")
        
        save_path=imglist_filename_json_pt.rsplit('/',1)[0]
        if not os.path.exists(save_path):
            os.makedirs(save_path)
  
        with open(imglist_filename_json_pt, "w") as f:
           json.dump(json_data, f, indent=4)      
        print(f"JSON 数据已保存至 {imglist_filename_json_pt}")






if __name__ == '__main__':
    main()
