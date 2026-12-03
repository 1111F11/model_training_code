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
# from mmdet3d.models import build_model
from mmdet3d.registry import DATASETS, MODELS
from typing import Optional, Sequence, Union
from inference import inference_detector, prepare_data, prepare_data_nusc, inference_bev_nusc
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v2 import HozonData
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v3ts import HozonDataV3TS as HozonData
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v3 import parse_args, HozonData
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4 import  HozonDataV4 as HozonData
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4_lane import  HozonDataLane as HozonDataLane
from tools.visual.show_detection import show_proj_seg_result,show_proj_det_result_meshlab2,show_proj_lane_result,show_proj_lane_result_v2,show_proj_lane_result_v3
import numpy as np
import mmcv
import datetime
from pathlib import Path
import torch
from tools.visual.vis_bev_box import VisualBevBox
from tools.visual.vis_bev_lane_new_v2 import VisualBevLaneV2 as VisualBevLane
from tools.visual.vis_bev_seg import VisualBevSeg
from shapely import geometry as geo
from projects.BEVLane.lane.dataset.hozon_local_map_dataset import LiDARInstanceLines
from tools.data_utils.nusc_data_script.nusc_data_utils_lanes import NuscDataLane
from tools.data_utils.nusc_data_script.nusc_data_utils_boxes import NuscDataBox
import cv2
from tools.data_utils.hozon_data_script.hozon_data_utils_lanes import HozonDataLane
# from tools.data_utils.hozon_data_script.argo_data_utils_lanes import ArgoDataLane
# from tools.data_utils.hozon_data_script.hozon_data_utils_ob_folder import HozonDataFolder
from tools.data_utils.hozon_data_script.hozon_data_utils_ob import HozonDataOb
# from tools.data_utils.hozon_data_script.openlane_data_utils import OpenlaneData
from mmdet3d.structures import (CameraInstance3DBoxes, DepthInstance3DBoxes,
                                Det3DDataSample, LiDARInstance3DBoxes,
                                PointData)
def main():
    parser = ArgumentParser()
    parser.add_argument('--root_dir', default='data', help='image_folder')
    parser.add_argument('--date_folder', default='data', help='image_folder')
    # parser.add_argument('ann', help='ann file')
    parser.add_argument('--config', help='Config file')
    parser.add_argument('--checkpoint', help='Checkpoint file')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--filter_score_thr_file', type=str, default=0.2, help='bbox score threshold')
    parser.add_argument(
        '--show-dir', type=str, default='demo', help='dir to save results')
    parser.add_argument(
        '--param-name', type=str, default='demo', help='dir to save results')
    # parser.add_argument(
    #     '--mode', type=str, default='mono3d_bev', help='bev or mono3d')
    parser.add_argument(
        '--nviews', type=int, default=7, help='bev or mono3d')
    parser.add_argument(
        '--scale_factor', type=int, default=2, help='bev or mono3d')
    parser.add_argument(
        '--scale_factor_img', type=int, default=2, help='bev or mono3d')
    parser.add_argument(
        '--canva_size', type=tuple, default=(4000,4000), help='bev or mono3d')
    parser.add_argument(
        '--show_range', type=tuple, default=(30,30), help='bev or mono3d')
    # parser.add_argument(
    #     '--input-shape', type=tuple, default=(1280,800), help='bev or mono3d')
    # parser.add_argument(
    #     '--input-shape', type=tuple, default=(800,480), help='bev or mono3d')
    parser.add_argument(
        '--input-shape', nargs=2, type=int, help='bev or mono3d')
    # parser.add_argument(
    #     '--input-shape', type=tuple, default=(960,544), help='bev or mono3d')
    parser.add_argument(
        '--code-size', type=int, default=2, help='pts code_size')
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
        '--save-log',
        action='store_true',
        help='whether to save log results')
    parser.add_argument(
        '--model-type', type=str, default='bevod', help='bevod or bevlane')
    parser.add_argument(
        '--dataset-type', type=str, default='hozon', help='bevod or bevlane') # nusc
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    args.class_names = cfg.class_names

    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)
    # model = init_model(args.config, None, device=args.device)
    if args.save_log:
        model.pts_bbox_head.save_log = True
        export_path = os.environ.get('EXPORTPATH', './onnx_model')
        Path(export_path).mkdir(exist_ok=True, parents=True)
        print("==================save_log status: on")
        print(f"==================save_log path: {export_path}")
        print(f"==================save_log vis: {args.show_dir}")
    show_gt = True if args.draw_gt else False
    if args.model_type == 'bevod' and args.dataset_type == 'hozon':
        data = HozonDataOb(cfg)
    elif args.model_type == 'bevlane' and args.dataset_type == 'hozon':
        data = HozonDataLane(cfg, args.nviews,use_seg=False,show_gt=show_gt)
    elif args.model_type == 'bevlane' and args.dataset_type == 'nusc':
        data = NuscDataLane(cfg)
    elif args.model_type == 'bevlane' and args.dataset_type == 'argo':
        data = ArgoDataLane(cfg)
    elif args.model_type == 'bevlane' and args.dataset_type == 'openlane':
        data = OpenlaneData(cfg)
    elif args.model_type == 'bevod_lane' and args.dataset_type == 'hozon':
        data = HozonDataLane(cfg, nviews=args.nviews, use_seg=False, show_gt=show_gt)
    elif args.model_type == 'bevod_lane_seg' and args.dataset_type == 'hozon':
        data = HozonDataLane(cfg, nviews=args.nviews, use_seg=True, show_gt=show_gt)
    elif args.model_type == 'bevseg' and args.dataset_type == 'hozon':
        data = HozonDataLane(cfg, nviews=args.nviews, use_seg=True, show_gt=show_gt)
    elif args.model_type == 'bevod' and args.dataset_type == 'nusc':
        data = NuscDataBox(cfg)
    elif args.model_type == 'bevod_lane' and args.dataset_type == 'nusc':
        data = NuscDataLane(cfg)
    elif args.model_type == 'bevod_lane_seg' and args.dataset_type == 'nusc':
        data = NuscDataLane(cfg, use_seg=True)
    define_config(args, cfg)
    if args.model_type == 'bevod':
        visual_bev = VisualBevBox(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False)
    elif args.model_type == 'bevlane':
        visual_lane = VisualBevLane(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False)
    elif args.model_type == 'bevod_lane':
        # visual_ob = VisualBev(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False)
        visual_ob = VisualBevBox(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False)
        visual_lane = VisualBevLane(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False)
    elif args.model_type == 'bevseg':
        visual_seg = VisualBevSeg(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False, dataset_type=args.dataset_type)
    elif args.model_type == 'bevod_lane_seg':
        visual_ob = VisualBevBox(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False)
        visual_lane = VisualBevLane(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False)
        visual_seg = VisualBevSeg(config=args, is_load=False, cam_sort=data.cam_sort_type,use_raw_shape=False, dataset_type=args.dataset_type)
    for i in range(data.get_frame_nums()):    
        T1 = datetime.datetime.now()
        example = data.get_example(i)
        tmp_meta = example['data_samples'].metainfo.copy()
        tmp_meta.update({"box_type_3d":LiDARInstance3DBoxes})
        example['data_samples'].set_metainfo(tmp_meta)
        result, data_new = inference_bev_nusc(model, example, args.save_log)
        T2 = datetime.datetime.now()
        Path(args.show_dir).mkdir(exist_ok=True, parents=True)
        # step3: show result box to image
        if args.model_type == 'bevod':
            img_ob = show_proj_det_result_meshlab2(
                    data_new,
                    result,
                    visual_bev)
        elif args.model_type == 'bevlane':
            # img_lane, file_name1 = show_proj_lane_result(
            img_lane, file_name1 = show_proj_lane_result_v3(
                    data_new,
                    result,
                    visual_lane,
					args.dataset_type,
                    args.img_norm_cfg,
                    clean_img=False)
            img = img_lane
            visual_lane.write_file(file_name1, img)
        elif args.model_type == 'bevod_lane':
            img_ob, file_name1 = show_proj_det_result_meshlab2(
                    data_new,
                    result,
                    visual_ob,
                    clean_img=False)
            img_lane, file_name2 = show_proj_lane_result_v3(
            # img_lane, file_name2 = show_proj_lane_result_v2(
                    data_new,
                    result,
                    visual_lane,
					args.dataset_type,
                    args.img_norm_cfg,
                    clean_img=True)
            img = img_ob + img_lane
            visual_lane.write_file(file_name1, img)
        elif args.model_type == 'bevseg':
            img_seg, file_name_seg = show_proj_seg_result(
                    data_new,
                    result,
                    visual_seg,
					args.dataset_type)
            visual_seg.write_file(file_name_seg, img_seg)
        elif args.model_type == 'bevod_lane_seg':
            img_ob, file_name1 = show_proj_det_result_meshlab2(
                    data_new,
                    result,
                    visual_ob,
                    clean_img=False)
            img_lane, file_name2 = show_proj_lane_result_v2(
            # img_lane, file_name2 = show_proj_lane_result(
                    data_new,
                    result,
                    visual_lane,
					args.dataset_type,
                    clean_img=True)
            img_seg, file_name_seg = show_proj_seg_result(
                    data_new,
                    result,
                    visual_seg,
					args.dataset_type)
            img = img_ob + img_lane
            # extra_img = np.zeros((img.shape[0], img_seg.shape[1],3))
            # extra_img[img.shape[0]-img_seg.shape[0]:,...] = img_seg
            scale = img.shape[0]/img_seg.shape[0]
            img_seg = cv2.resize(img_seg, (0,0), fx=scale*4, fy=scale)
            # img = np.concatenate((img, extra_img), axis=1)
            img = np.concatenate((img, img_seg), axis=1)
            visual_ob.write_file(file_name1, img)
            # visual_ob.write_file(file_name_seg, img_seg)

        # T2 = datetime.datetime.now()
        print("--------s-----", T2-T1)
        if args.save_log:
            exit(0)

def define_config(args, cfg):
    args.format = 'image'
    args.save_path = args.show_dir
    # args.dataset_type = 'hozon'
    # args.show_range = (cfg.point_cloud_range[3]- cfg.point_cloud_range[0], cfg.point_cloud_range[4]- cfg.point_cloud_range[1]) 
    args.show_range = (cfg.point_cloud_range[0], cfg.point_cloud_range[1],cfg.point_cloud_range[3],cfg.point_cloud_range[4])
    # args.interval = cfg.voxel_size[0]
    args.interval = 1.0
    args.filter_score_thr = mmengine.load(args.filter_score_thr_file, 'json')['filter_score_thr']
    
    if args.model_type== 'bevod':
        args.class_names =  cfg.class_names
    elif args.model_type=='bevlane':
        if 'map_lane_type_classes' in cfg:
            args.class_names = cfg.map_lane_type_classes
        else:
            args.class_names = cfg.class_names
    if args.model_type== 'bevod_lane':
        args.class_names =  cfg.class_names

    if 'fixed_ptsnum_per_gt_line' in cfg:
        args.fix_num_per_lane = cfg.fixed_ptsnum_per_gt_line
    
    if 'img_norm_cfg' in cfg:
        args.img_norm_cfg = cfg.img_norm_cfg
    else:
        args.img_norm_cfg = None

if __name__ == '__main__':
    main()
