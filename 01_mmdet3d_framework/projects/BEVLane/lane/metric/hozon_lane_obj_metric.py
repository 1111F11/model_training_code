# Copyright (c) OpenMMLab. All rights reserved.
import cv2
import math
from functools import wraps
import time
import gc
import io as sysio
import numba
import os
import glob
import pickle
from collections import defaultdict, namedtuple
from scipy.optimize import linear_sum_assignment as lsa
import pandas as pd
import matplotlib.pyplot as plt
import tempfile
from os import path as osp
from typing import Dict, List, Optional, Sequence, Tuple, Union

import mmengine as mme
import numpy as np
import pyquaternion
import torch
from mmengine import Config, load
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger

from mmdet3d.models.layers import box3d_multiclass_nms
from mmdet3d.registry import METRICS
from mmdet3d.structures import (CameraInstance3DBoxes, LiDARInstance3DBoxes,
                                bbox3d2result, xywhr2xyxyr)

car_sim_thres = 0.2
other_sim_thres = 0.2
distances = [60, 100]
score_thresholds = [0.35] * 13
base_class_names = ['smallvehicle', 'bigvehicle', 'bicycle', 'bicyclist', 'pedestrian', 'tricyclist', 'cone', 'waterhorse','crashbarrels']
clz_names = ['smallvehicle', 'bigvehicle','bicycle', 'bicyclist', 'pedestrian', 'tricyclist', 'cone', 'waterhorse','crashbarrels', 'vehicle', 'all']
statistic_clz = [[0], [1], [2], [3], [4], [5], [6],[7],[8], [0, 1], [0, 1, 2, 3, 4, 5, 6, 7, 8]]
iou_thresholds = [car_sim_thres] * 2 + [other_sim_thres] * 11

clz_name_id_map = {n: i for i, n in enumerate(clz_names)}
clz_id_name_map = {i: n for i, n in enumerate(clz_names)}
clz_ids = [v for k, v in clz_name_id_map.items()]

map_lane_type_classes = ['normal', 'fishbone', 'stop_line',  'cross_guide_line']
map_classes_polygon = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'no_parking_zone', 'slow_down']
map_classes_edge = ['road_edge']

# task_type = 'lane' # object | lane
# task_type = 'object' # object | lane
# task_type = ['lane', 'object']
task_type = os.getenv('EVALTASK', 'lane')

def timing(func):
    """
    计时装饰器
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        """
        装饰函数
        """
        start = time.clock()
        r = func(*args, **kwargs)
        end = time.clock()
        print('[' + func.__name__ + ']used:' + str(end - start))
        return r

    return wrapper


@METRICS.register_module()
class HozonLaneObjMetric(BaseMetric):
    """Hozon evaluation metric.

    Args:
        data_root (str): Path of dataset root.
        ann_file (str): Path of annotation file.
        metric (str or List[str]): Metrics to be evaluated. Defaults to 'bbox'.
        modality (dict): Modality to specify the sensor data used as input.
            Defaults to dict(use_camera=False, use_lidar=True).
        prefix (str, optional): The prefix that will be added in the metric
            names to disambiguate homonymous metrics of different evaluators.
            If prefix is not provided in the argument, self.default_prefix will
            be used instead. Defaults to None.
        format_only (bool): Format the output results without perform
            evaluation. It is useful when you want to format the result to a
            specific format and submit it to the test server.
            Defaults to False.
        jsonfile_prefix (str, optional): The prefix of json files including the
            file path and the prefix of filename, e.g., "a/b/prefix".
            If not specified, a temp file will be created. Defaults to None.
        eval_version (str): Configuration version of evaluation.
            Defaults to 'detection_cvpr_2019'.
        collect_device (str): Device name used for collecting results from
            different ranks during distributed training. Must be 'cpu' or
            'gpu'. Defaults to 'cpu'.
        backend_args (dict, optional): Arguments to instantiate the
            corresponding backend. Defaults to None.
    """

    def __init__(self,
                 data_root: str,
                 ann_file: str,
                 modality: dict = dict(use_camera=False, use_lidar=True),
                 limit_range: list = None,
                 prefix: Optional[str] = None,
                 jsonfile_prefix: Optional[str] = None,
                 collect_device: str = 'cpu',
                 backend_args: Optional[dict] = None,
                 out_file_path: Optional[str] = None) -> None:
        self.default_prefix = 'NuScenes metric'
        super(HozonLaneObjMetric, self).__init__(
            collect_device=collect_device, prefix=prefix)
        if modality is None:
            modality = dict(
                use_camera=False,
                use_lidar=True,
            )
        self.ann_file = ann_file
        self.data_root = data_root
        self.modality = modality
        self.limit_range = limit_range
        self.jsonfile_prefix = jsonfile_prefix
        self.backend_args = backend_args
        self.out_file_path = out_file_path

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Process one batch of data samples and predictions.

        The processed results should be stored in ``self.results``, which will
        be used to compute the metrics when all batches have been processed.

        Args:
            data_batch (dict): A batch of data from the dataloader.
            data_samples (Sequence[dict]): A batch of outputs from the model.
        """
        for data_sample in data_samples:
            result = dict()
            if task_type == "lane":
                # 车道线预测
                result['vectors'] = []
                # result['vectors_roadedge'] = []
                # result['vectors_polygon'] = []
                # result['vectors_splitpoint'] = []

                pts_3d = data_sample['pred_instances_lane'][0]['pts_3d'].cpu().numpy()
                scores_3d = data_sample['pred_instances_lane'][0]['scores_3d'].cpu().numpy()
                labels_3d = data_sample['pred_instances_lane'][0]['labels_3d'].cpu().numpy()

                scores_shape = data_sample['pred_instances_lane'][1]['attr'][0][0].cpu().numpy()
                labels_shape = data_sample['pred_instances_lane'][1]['attr'][0][1].cpu().numpy()

                scores_color = data_sample['pred_instances_lane'][1]['attr'][1][0].cpu().numpy()
                labels_color = data_sample['pred_instances_lane'][1]['attr'][1][1].cpu().numpy()

                scores_split = data_sample['pred_instances_lane'][1]['attr'][2][0].cpu().numpy()
                labels_split = data_sample['pred_instances_lane'][1]['attr'][2][1].cpu().numpy()

                # roadedge_pts_3d = data_sample['pred_instances_lane_roadedge'][0]['pts_3d'].cpu().numpy()
                # roadedge_labels_3d = data_sample['pred_instances_lane_roadedge'][0]['labels_3d'].cpu().numpy()
                # roadedge_scores_3d = data_sample['pred_instances_lane_roadedge'][0]['scores_3d'].cpu().numpy()
                # roadedge_attr_score = data_sample['pred_instances_lane_roadedge'][1]['attr'][0][0]
                # roadedge_attr_label = data_sample['pred_instances_lane_roadedge'][1]['attr'][0][1]

                # polygon_pts_3d = data_sample['pred_instances_lane_polygon'][0]['pts_3d'].cpu().numpy()
                # polygon_labels_3d = data_sample['pred_instances_lane_polygon'][0]['labels_3d'].cpu().numpy()
                # polygon_scores_3d = data_sample['pred_instances_lane_polygon'][0]['scores_3d'].cpu().numpy()
                # polygon_attr_score = data_sample['pred_instances_lane_polygon'][1]['attr'][0][0]
                # polygon_attr_label = data_sample['pred_instances_lane_polygon'][1]['attr'][0][1]

                # splitpoint_pts_3d = data_sample['pred_instances_lane_splitpoint'][0]['pts_3d'].cpu().numpy()
                # splitpoint_labels_3d = data_sample['pred_instances_lane_splitpoint'][0]['labels_3d'].cpu().numpy()
                # splitpoint_scores_3d = data_sample['pred_instances_lane_splitpoint'][0]['scores_3d'].cpu().numpy()
                # splitpoint_attr_score = data_sample['pred_instances_lane_splitpoint'][1]['attr'][0][0]
                # splitpoint_attr_label = data_sample['pred_instances_lane_splitpoint'][1]['attr'][0][1]

                for index, item in enumerate(pts_3d):
                    lane = {
                        'pts' : item.tolist(),
                        'type': labels_3d[index],
                        'cls_name': map_lane_type_classes[labels_3d[index]],
                        'confidence_level': scores_3d[index],
                        'shape_type': labels_shape[index],
                        'shape_confidence_level': scores_shape[index],
                        'color_type': labels_color[index],
                        'color_confidence_level': scores_color[index],
                        'split_type': labels_split[index],
                        'split_confidence_level': scores_split[index],
                    }
                    result['vectors'].append(lane)
                    sample_idx = data_sample['sample_idx']
                    result['sample_idx'] = sample_idx
                # 车道线真值
                result['gt_vectors'] = []
                # result['gt_vectors_roadedge'] = []
                # result['gt_vectors_polygon'] = []
                # result['gt_vectors_splitpoint'] = []
                if 'lanes_3d' not in data_sample['gt_instances_lane'] or len(data_sample['gt_instances_lane']['lanes_3d']) == 0:
                    print(data_sample['lidar_path'].rsplit('/',1)[0])
                else:
                    gt_pts_3d = data_sample['gt_instances_lane']['lanes_3d'].shift_fixed_num_sampled_points_v2[:, 0].cpu().numpy()
                    gt_labels_3d = data_sample['gt_instances_lane']['lanes_label'].cpu().numpy()
                    gt_labels_shape = data_sample['gt_instances_lane']['lanes_attr'][:, 0].cpu().numpy()
                    gt_labels_color = data_sample['gt_instances_lane']['lanes_attr'][:, 1].cpu().numpy()
                    gt_labels_split = data_sample['gt_instances_lane']['lanes_attr'][:, 2].cpu().numpy()

                    # gt_roadedge_pts_3d = data_sample['gt_instances_lane_roadedge']['lanes_3d'].cpu().numpy()
                    # gt_roadedge_labels_3d = data_sample['gt_instances_lane_roadedge']['lanes_label'].cpu().numpy()
                    # gt_roadedge_attr = data_sample['gt_instances_lane_roadedge']['lanes_attr'].cpu().numpy()

                    # gt_polygon_pts_3d = data_sample['gt_instances_lane_polygon']['lanes_3d']
                    # gt_polygon_labels_3d = data_sample['gt_instances_lane_polygon']['lanes_label']
                    # gt_polygon_attr = data_sample['gt_instances_lane_polygon']['lanes_attr']

                    # gt_polygon_pts_3d = data_sample['gt_instances_lane_splitpoint']['lanes_3d']
                    # gt_polygon_labels_3d = data_sample['gt_instances_lane_splitpoint']['lanes_label']
                    # gt_polygon_attr = data_sample['gt_instances_lane_splitpoint']['lanes_attr']

                    for index, item in enumerate(gt_pts_3d):
                        lane = {
                            'pts' : item.tolist(),
                            'type': gt_labels_3d[index],
                            'cls_name': map_lane_type_classes[gt_labels_3d[index]],
                            'shape_type': gt_labels_shape[index],
                            'color_type': gt_labels_color[index],
                            'split_type': gt_labels_split[index],
                        }
                        result['gt_vectors'].append(lane)

                # for index, item in enumerate(roadedge_pts_3d):
                #     lane = {
                #         'pts' : item.tolist(),
                #         'type': roadedge_labels_3d[index],
                #         'confidence_level': roadedge_scores_3d[index]
                #     }
                #     result['vectors_roadedge'].append(lane)

                # for index, item in enumerate(polygon_pts_3d):
                #     lane = {
                #         'pts' : item.tolist(),
                #         'type': polygon_labels_3d[index],
                #         'confidence_level': polygon_scores_3d[index],
                #         'attr_type': polygon_attr_label[index],
                #         'attr_confidence_level': polygon_attr_score[index]
                #     }
                #     result['vectors_polygon'].append(lane)

                # for index, item in enumerate(splitpoint_pts_3d):
                #     lane = {
                #         'pts' : item.tolist(),
                #         'type': splitpoint_labels_3d[index],
                #         'confidence_level': splitpoint_scores_3d[index],
                #         'attr_type': splitpoint_attr_label[index],
                #         'attr_confidence_level': splitpoint_attr_score[index]
                #     }
                #     result['vectors_splitpoint'].append(lane)

            elif task_type == "object":
                # 障碍物
                pred_3d = data_sample['pred_instances_3d']
                pred_2d = data_sample['pred_instances']
                for attr_name in pred_3d:
                    pred_3d[attr_name] = pred_3d[attr_name].to('cpu')
                result['pred_instances_3d'] = pred_3d
                for attr_name in pred_2d:
                    pred_2d[attr_name] = pred_2d[attr_name].to('cpu')
                result['pred_instances'] = pred_2d
                sample_idx = data_sample['sample_idx']
                result['sample_idx'] = sample_idx

            self.results.append(result)

    def compute_metrics(self, results: List[dict], thr=0.35) -> Dict[str, float]:
        """Compute the metrics from processed results.
        Args:
            results (List[dict]): The processed results of each batch.
        Returns:
            Dict[str, float]: The computed metrics. The keys are the names of
            the metrics, and the values are corresponding results.
        """
        logger: MMLogger = MMLogger.get_current_instance()
        if self.out_file_path is not None:
            dt = self.get_dets(results, thr=0.1)
            mme.dump(dt, self.out_file_path)
            metric_dict = {}
            return metric_dict

        if task_type == "lane":
            # 车道线
            from .map_utils.bevlane_evaluator import Bevlane_Evaluator
            evaloator = Bevlane_Evaluator()
            gt = self.get_annotations(results)
            # for thr in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]:
            for thr in [0.35, ]:
                print('-*'*10+f'score threshhold:{thr}'+'-*'*10)
                dt = self.get_dets(results.copy(), thr=thr)
                metric_dict = evaloator.evaluate_single(dt, gt)
                metric_dict = {}
        elif task_type == "object":
            # 障碍物
            gt = self.get_annotations()
            dt = self.get_dets(results)
            eval_hozon_voc(gt, dt, save_result_path=".")
            metric_dict = {}
        return metric_dict

    def format_gt_results(self, gt_list, limit_range):
        gt_all_data = []
        if task_type == "lane":
            # 车道线
            for gts in gt_list:
                gt_lanes = {
                    'vectors': []
                }
                for gt in gts:
                    gt_lane = {
                        'pts': [e[:2] for e in gt['pts']],
                        'type': gt['type'],
                        'cls_name': map_lane_type_classes[gt['type']]
                    }
                    gt_lanes['vectors'].append(gt_lane)
                gt_all_data.append(gt_lanes)
        elif task_type == "object":
            # 障碍物
            for gts in gt_list:
                data = defaultdict(list)
                for gt in gts:
                    name = gt['bbox_label']
                    bbox = gt['bbox_3d']

                    x = float(bbox[0])
                    y = float(bbox[1])
                    z = float(bbox[2])
                    dx = float(bbox[3])  # [TODO: check order, lwh / wlh]
                    dy = float(bbox[4])
                    dz = float(bbox[5])
                    if x < limit_range[0] or x > limit_range[3]:
                        continue
                    if y < limit_range[1] or y > limit_range[4]:
                        continue
                    if z < limit_range[2] or z >limit_range[5]:
                        continue
                    rotation_y = float(bbox[6])

                    data['name'].append(name)
                    data['location'].append([x, y, z])
                    data['dimensions'].append([dx, dy, dz])
                    data['rotation_y'].append(rotation_y)
                    data['score'].append(0.0)
                for k, v in data.items():
                    data[k] = np.array(v)
                gt_all_data.append(data)
        return gt_all_data

    def convert_format_to_metrics(self, kitti_anno_formats):
        ret_all_frame = []
        for i, kaf in enumerate(kitti_anno_formats):
            ret = {}
            for j, n in enumerate(kaf["name"]):
                # class_id = self.CLASSES.index(n)
                class_ids = class_judge(n)

                if len(class_ids) == 0:
                    continue
                for class_id in class_ids:
                    if class_id not in ret.keys():
                        ret[class_id] = {"3dbbox": [], "scores": []}
                    bbox_3d = [*(kaf['location'][j]), *(kaf['dimensions'][j]), kaf['rotation_y'][j]]
                    ret[class_id]["3dbbox"].append(bbox_3d)
                    ret[class_id]["scores"].append(kaf['score'][j])
            ret_all_frame.append(ret)
        return ret_all_frame

    def get_annotations(self, results=None):
        if task_type == "lane":
            # 车道线
            anno_list = []
            for data in results:
                anno_list.append(data['gt_vectors'])
            gt = self.format_gt_results(anno_list, self.limit_range)
        elif task_type == "object":
            # 障碍物
            anno_list = []
            info = pickle.load(open((os.path.join(self.data_root, self.ann_file)), 'rb'))
            for data in info['data_list']:
                anno_list.append(data['instances'])
            gt = self.format_gt_results(anno_list, self.limit_range)
            gt = self.convert_format_to_metrics(gt)
        return gt

    def get_dets(self, results, thr=0.0):
        dt_all_data = []
        if task_type == "lane":
            # 车道线
            for result in results:
                result['vectors'] = [e for e in result['vectors'] if e['confidence_level'] >= thr]
                if 'vectors_roadedge' in result:
                    result['vectors_roadedge'] = [e for e in result['vectors_roadedge'] if e['confidence_level'] >= thr]
                if 'vectors_polygon' in result:
                    result['vectors_polygon'] = [e for e in result['vectors_polygon'] if e['confidence_level'] >= thr]
                if 'vectors_splitpoint' in result:
                    result['vectors_splitpoint'] = [e for e in result['vectors_splitpoint'] if e['confidence_level'] >= thr]
                dt_all_data.append(result)
        elif task_type == "object":
            # 障碍物
            for result in results:
                preds = result['pred_instances_3d']
                bboxes_3d = preds['bboxes_3d'].tensor.cpu().numpy()
                labels_3d = preds['labels_3d'].cpu().numpy()
                scores_3d = preds['scores_3d'].cpu().numpy()
                data = defaultdict(list)
                for idx in range(len(bboxes_3d)):
                    bbox = bboxes_3d[idx]
                    label = labels_3d[idx]
                    score = scores_3d[idx]
                    x = float(bbox[0])
                    y = float(bbox[1])
                    z = float(bbox[2])
                    dx = float(bbox[3])  # [TODO: check order, lwh / wlh]
                    dy = float(bbox[4])
                    dz = float(bbox[5])
                    rotation_y = float(bbox[6])

                    data['name'].append(label)
                    data['location'].append([x, y, z])
                    data['dimensions'].append([dx, dy, dz])
                    data['rotation_y'].append(rotation_y)
                    data['score'].append(score)
                for k, v in data.items():
                    data[k] = np.array(v)

                dt_all_data.append(data)

            dt_all_data = self.convert_format_to_metrics(dt_all_data)
        return dt_all_data


def apply_parallel(func_name, param_list, num_worker=10):
    from concurrent import futures as futures

    with futures.ThreadPoolExecutor(num_worker) as executor:
        executor.map(func_name, param_list)


def apply_parallel_with_ret(func_name, param_list, num_worker=10):
    import multiprocessing as mp
    pool = mp.Pool(processes=num_worker)
    ret = pool.map(func_name, param_list)
    pool.close()
    pool.join()
    return ret


def iou_rotate_calculate(boxes1, boxes2, criterion=-1):
    """

    criterion (int, optional): Indicate different type of iou.
        -1 indicate `area_inter / (area1 + area2 - area_inter)`,
        0 indicate `area_inter / area1`,
        1 indicate `area_inter / area2`.
    """
    area1 = boxes1[:, 2] * boxes1[:, 3]
    area2 = boxes2[:, 2] * boxes2[:, 3]
    # convert radius to angle
    boxes1[:, 4] = (180 / np.pi) * boxes1[:, 4]
    boxes2[:, 4] = (180 / np.pi) * boxes2[:, 4]

    N, K = boxes1.shape[0], boxes2.shape[0]
    ious = np.zeros((N, K), dtype=np.float)

    for i, box1 in enumerate(boxes1):
        r1 = ((box1[0], box1[1]), (box1[2], box1[3]), box1[4])
        for j, box2 in enumerate(boxes2):
            r2 = ((box2[0], box2[1]), (box2[2], box2[3]), box2[4])

            int_pts = cv2.rotatedRectangleIntersection(r1, r2)[1]
            if int_pts is not None:
                order_pts = cv2.convexHull(int_pts, returnPoints=True)

                int_area = cv2.contourArea(order_pts)
                if criterion == -1:
                    inter = int_area * 1.0 / (area1[i] + area2[j] - int_area)
                elif criterion == 0:
                    inter = int_area * 1.0 / area1[i]
                elif criterion == 1:
                    inter = int_area * 1.0 / area2[j]
                else:
                    inter = int_area * 1.0
            else:
                inter = 0.0
            ious[i, j] = inter

    return ious


@numba.jit(nopython=True)
def lidar_3d_box_overlap_kernel(boxes, qboxes, rinc, incriterion=1, criterion=-1, z_axis=2, z_center=0.5):
    # support overlap in lidar.
    # TODO: change to use prange for parallel mode, should check the difference
    N, K = boxes.shape[0], qboxes.shape[0]
    for i in numba.prange(N):
        for j in numba.prange(K):

            if rinc[i, j] > 0:
                min_z = min(
                    boxes[i, z_axis] + boxes[i, z_axis + 3] * (1 - z_center),
                    qboxes[j, z_axis] + qboxes[j, z_axis + 3] * (1 - z_center))
                max_z = max(
                    boxes[i, z_axis] - boxes[i, z_axis + 3] * z_center,
                    qboxes[j, z_axis] - qboxes[j, z_axis + 3] * z_center)
                iw = min_z - max_z
                if iw > 0:
                    area1 = boxes[i, 3] * boxes[i, 4] * boxes[i, 5]
                    area2 = qboxes[j, 3] * qboxes[j, 4] * qboxes[j, 5]
                    assert incriterion == 1
                    inc = iw * rinc[i, j] * qboxes[j, 3] * qboxes[j, 4]

                    if criterion == -1:
                        ua = (area1 + area2 - inc)
                    elif criterion == 0:
                        ua = area1
                    elif criterion == 1:
                        ua = area2
                    else:
                        ua = 1.0
                    rinc[i, j] = inc / ua
                else:
                    rinc[i, j] = 0.0
            else:
                rinc[i, j] = 0.0


def temperary_adjustify_dt_3d_box(bbox_3d_full):
    # KITTI FULL format 15 elements each row
    is_list = False
    if isinstance(bbox_3d_full, list):
        bbox_3d_full = np.array(bbox_3d_full)
        is_list = True
    bbox_3d = bbox_3d_full[:, 8:15]
    bbox_3d = bbox_3d.astype(np.float)

    bbox_3d[:, 6] = bbox_3d[:, 6] + np.pi / 2  # dimision(0, 1, 2) location(3, 4, 5) theta(6)
    bbox_3d[:, 6] = np.arctan2(np.sin(bbox_3d[:, 6]), np.cos(bbox_3d[:, 6])) * -1 + np.pi / 2
    bbox_3d[:, 6] = np.arctan2(np.sin(bbox_3d[:, 6]), np.cos(bbox_3d[:, 6]))
    # bbox_3d[:, [0, 1]] = bbox_3d[:, [1, 0]]
    bbox_3d[:, 5] = bbox_3d[:, 5] + bbox_3d[:, 2] / 2
    bbox_3d_full[:, 8:15] = bbox_3d
    if is_list:
        bbox_3d_full = bbox_3d_full.tolist()
    return bbox_3d_full


def temperary_adjustify_dt_3d_box_7(bbox_3d):
    # 3d bbox format, 7 elements each row  locations + dimensions + [rotation_z]
    if isinstance(bbox_3d, list):
        bbox_3d = np.array(bbox_3d)
    bbox_3d = bbox_3d.astype(np.float)

    bbox_3d[:, 6] = bbox_3d[:, 6] + np.pi / 2  # location(0, 1, 2) dimision(3, 4, 5) theta(6)

    bbox_3d[:, 6] = np.arctan2(np.sin(bbox_3d[:, 6]), np.cos(bbox_3d[:, 6])) * -1 + np.pi / 2
    bbox_3d[:, 6] = np.arctan2(np.sin(bbox_3d[:, 6]), np.cos(bbox_3d[:, 6]))
    # bbox_3d[:, [3, 4]] = bbox_3d[:, [4, 3]]
    bbox_3d[:, 2] = bbox_3d[:, 2] + bbox_3d[:, 5] / 2

    return bbox_3d


def lidar_3d_box_overlap(gt_boxes, dt_boxes, criterion=-1, z_center=0.5):
    """
    args:
        gt_boxes (np.ndarray [N, 7])
        dt_boxes (np.ndarray [M, 7])
    return:
        overlaps (np.ndarray [N, M])
    """
    rinc = iou_rotate_calculate(gt_boxes[:, [0, 1, 3, 4, 6]],
                                dt_boxes[:, [0, 1, 3, 4, 6]], 1)
    lidar_3d_box_overlap_kernel(gt_boxes, dt_boxes, rinc, criterion=criterion, z_center=z_center)
    return rinc


def class_judge(clazz):
    if clazz >= len(base_class_names):
        return []
    ret_clz_ids = []
    clz_idx = clazz
    for i, clzs in enumerate(statistic_clz):
        if clz_idx in clzs:
            ret_clz_ids.append(i)
    return ret_clz_ids


def get_label_single(label_path):
    assert os.path.exists(label_path), "{} dont exists.".format(label_path)

    with open(label_path, 'r') as f:
        lines = f.readlines()

        rets = defaultdict(dict)

        for line in lines:
            line = line.strip().split()
            class_name = line[0]
            if class_name not in base_class_names:
                print("{} dont contains in base_class_names".format(class_name))
                continue
            class_ids = class_judge(class_name)

            if len(class_ids) == 0:
                print("{} has no class ids".format(class_name))
                continue

            truncated = float(line[1])
            occluded = float(line[2])
            alpha = float(line[3])
            bbox = list(map(float, line[4:8]))
            dimensions = list(map(float, line[8:11]))
            locations = list(map(float, line[11:14]))
            rotation_z = float(line[14])
            score = 0 if len(line) < 16 else float(line[-1])
            for class_id in class_ids:
                if "3dbbox" not in rets[class_id].keys():
                    rets[class_id]["3dbbox"] = []
                if "scores" not in rets[class_id].keys():
                    rets[class_id]["scores"] = []
                rets[class_id]["3dbbox"].append(locations + dimensions + [rotation_z])
                rets[class_id]["scores"].append(score)
    return rets


def get_label_datas(label_paths):
    ret = []
    for lp in label_paths:
        ret.append(get_label_single(lp))
    return ret


def get_labels_gt(all_gt_datas):
    """[get all gt labels classfied by class_id]

    Args:
        gt_paths ([list]): [gt path list]

    Returns:
        [dict]: [formated gt labels]
    """
    gt_all = defaultdict(dict)  # class_id, bbox_flag, frame_id, data
    for frame_name, single_ret in enumerate(all_gt_datas):
        # frame_name = os.path.basename(gp).split('.')[0]
        # single_ret = get_label_single(gp)
        for class_id in clz_name_id_map.values():
            if class_id in single_ret.keys():
                class_gt_datas = gt_all[class_id]
                if "frame_infos" not in class_gt_datas.keys():
                    class_gt_datas["frame_infos"] = {}
                if "npos" not in class_gt_datas.keys():
                    class_gt_datas["npos"] = 0

                frame_class_3dbbox = single_ret[class_id]["3dbbox"]

                obj_info = {"3dbbox": np.array(frame_class_3dbbox),
                            "det_flag": np.array([False] * len(frame_class_3dbbox))}

                class_gt_datas["frame_infos"][frame_name] = obj_info
                class_gt_datas["npos"] += len(frame_class_3dbbox)

    return gt_all


def get_labels_dt(all_gt_datas, offline=True):
    dt_rets = defaultdict(dict)
    for frame_name, single_ret in enumerate(all_gt_datas):
        # frame_name = os.path.basename(dp).split('.')[0]
        # single_ret = get_label_single(dp)
        for class_id in clz_name_id_map.values():
            if class_id in single_ret.keys():
                class_infos = dt_rets[class_id]
                if "3dbboxs" not in class_infos.keys():
                    class_infos["3dbboxs"] = []
                if "scores" not in class_infos.keys():
                    class_infos["scores"] = []
                if "frame_names" not in class_infos.keys():
                    class_infos["frame_names"] = []

                class_frame_bboxs = single_ret[class_id]["3dbbox"]
                if not offline:
                    class_frame_bboxs = temperary_adjustify_dt_3d_box_7(class_frame_bboxs)
                class_infos["3dbboxs"].append(class_frame_bboxs)
                class_infos["scores"].append(single_ret[class_id]["scores"])
                class_infos["frame_names"].append([frame_name] * len(class_frame_bboxs))
    return dt_rets


def get_label_all(root_path, gt_folder='gt', dt_folder='dt', offline=True):
    """[get gt && dt labels]

    Args:
        root_path ([str]): [root path of gt and dt folder]
        gt_folder (str, optional): [gt folder prefix]. Defaults to 'gt'.
        dt_folder (str, optional): [dt folder prefix]. Defaults to 'dt'.

    Returns:
        [list]: [gt and dt labels]
    """
    whole_gt_paths = glob.glob(os.path.join(root_path, gt_folder, '*.txt'))
    dt_paths = []
    gt_paths = []
    for i, gp in enumerate(whole_gt_paths):
        basename = os.path.basename(gp)
        dt_path = os.path.join(root_path, dt_folder, basename)
        if not os.path.exists(dt_path):
            print("[EVAL_ADU]: {} not exists.".format(dt_path))
            continue
        dt_paths.append(dt_path)
        gt_paths.append(gp)

    gt = get_labels_gt(get_label_datas(gt_paths))
    dt = get_labels_dt(get_label_datas(dt_paths), offline=offline)
    return gt, dt


def filter_dt_by_distance(dt_3dbboxs, dt_scores, dt_frame_names, distances):
    if not isinstance(distances, list):
        distances = [distances]
    if isinstance(dt_3dbboxs, list):
        dt_3dbboxs = np.concatenate(dt_3dbboxs)
    if isinstance(dt_scores, list):
        dt_scores = np.concatenate(dt_scores)
    if isinstance(dt_frame_names, list):
        dt_frame_names = np.concatenate(dt_frame_names)
    # from IPython import embed
    # embed()
    bbox_distances = np.sqrt(dt_3dbboxs[:, 0] * dt_3dbboxs[:, 0] + dt_3dbboxs[:, 1] * dt_3dbboxs[:, 1])

    new_dt_3dbboxs, new_dt_scores, new_dt_frame_names = [], [], []

    for dis in distances:
        dis_idx = bbox_distances < dis
        new_dt_3dbboxs.append(dt_3dbboxs[dis_idx])
        new_dt_scores.append(dt_scores[dis_idx])
        new_dt_frame_names.append(dt_frame_names[dis_idx])

    return new_dt_3dbboxs, new_dt_scores, new_dt_frame_names


def filter_gt_by_distances(gt_datas, distances):
    if not isinstance(distances, list):
        distances = [distances]

    def filter_gt_by_distances_single(gt_datas, distance):
        new_gt_datas = {"frame_infos": defaultdict(dict), "npos": 0}
        if "frame_infos" not in gt_datas.keys():
            return new_gt_datas
        for frame, obj in gt_datas["frame_infos"].items():
            bbox = obj["3dbbox"]
            bbox_distances = np.sqrt(bbox[:, 0] * bbox[:, 0] + bbox[:, 1] * bbox[:, 1])
            filterd_bbox = bbox[bbox_distances < distance]
            new_gt_datas["frame_infos"][frame]["3dbbox"] = filterd_bbox
            new_gt_datas["frame_infos"][frame]["det_flag"] = obj["det_flag"][bbox_distances < distance]
            new_gt_datas["npos"] += len(filterd_bbox)
        return new_gt_datas

    gt_datas_dis = []
    for dis in distances:
        gt_datas_dis.append(filter_gt_by_distances_single(gt_datas, dis))
    return gt_datas_dis


def voc_ap(rec, prec, aos):
    """ 
    ap = voc_ap(rec, prec)
    Compute VOC AP given precision and recall. per point
    """
    # correct AP calculation
    # first append sentinel values at the end
    mrec = np.concatenate(([0.], rec, [1.]))
    mpre = np.concatenate(([0.], prec, [0.]))
    maos = np.concatenate(([0.], aos, [0.]))
    # compute the precision envelope
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    # compute the average orientation similarity envelope
    for i in range(maos.size - 1, 0, -1):
        maos[i - 1] = np.maximum(maos[i - 1], maos[i])
    # to calculate area under PR curve, look for points
    # where X axis (recall) changes value
    i = np.where(mrec[1:] != mrec[:-1])[0]
    # and sum (\Delta recall) * prec
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    aos = np.sum((mrec[i + 1] - mrec[i]) * maos[i + 1])
    return ap, aos, mrec, mpre, maos


def eval_class_once(dt_3dbboxs, dt_scores, dt_frame_names, gt_frame_infos, score_thresh=0.5, iou_thresh=0.5,
                    z_center=0.5):
    frame_gt_3dbbox = gt_frame_infos["frame_infos"]
    npos = gt_frame_infos["npos"]
    # sort by confidence score
    sorted_idx = np.argsort(-dt_scores)

    dt_3dbboxs = dt_3dbboxs[sorted_idx, :]
    dt_frame_names = dt_frame_names[sorted_idx]

    # get position of confidence=ovthresh
    sorted_dt_scores = dt_scores[sorted_idx]
    pos_thres = len(sorted_dt_scores[sorted_dt_scores > score_thresh]) - 1

    tp = np.zeros(dt_scores.shape[0])
    fp = np.zeros(dt_scores.shape[0])
    aos_data = np.zeros(dt_scores.shape[0])

    for frame_name in frame_gt_3dbbox.keys():
        bboxs_gt = frame_gt_3dbbox[frame_name]["3dbbox"]
        det_flag = frame_gt_3dbbox[frame_name]["det_flag"]
        dt_idxs = (dt_frame_names == frame_name)
        dt_args_idxs = np.argwhere(dt_idxs)
        dt_idx_flag = [False] * dt_args_idxs.shape[0]
        bboxs_dt = dt_3dbboxs[dt_idxs]
        overlaps = lidar_3d_box_overlap(bboxs_gt[:, 0:7], bboxs_dt[:, 0:7], z_center=z_center)
        row_ind, col_ind = lsa(overlaps, maximize=True)
        for gt_idx, dt_idx in zip(row_ind, col_ind):
            dt_idx_flag[dt_idx] = True
            if overlaps[gt_idx, dt_idx] >= iou_thresh:
                if not det_flag[gt_idx]:  # TP
                    det_flag[gt_idx] = True
                    tp[dt_args_idxs[dt_idx]] = 1
                    aos_data[dt_args_idxs[dt_idx]] = (1.0 + np.cos(bboxs_gt[gt_idx][6] - bboxs_dt[dt_idx][6])) / 2.0
                else:  # FP
                    fp[dt_args_idxs[dt_idx]] = 1
            else:
                fp[dt_args_idxs[dt_idx]] = 1  # FP

        if col_ind.shape[0] < dt_args_idxs.shape[0]:  # FP
            for i, flag in enumerate(dt_idx_flag):
                if not flag:
                    fp[dt_args_idxs[i]] = 1

    result_recall = -1 if float(npos) == 0. else tp.sum() / float(npos)
    result_precision = -1 if float(tp.sum() + fp.sum()) == 0. else tp.sum() / (tp.sum() + fp.sum())
    fp = np.cumsum(fp)
    tp = np.cumsum(tp)
    aos_data = np.cumsum(aos_data)
    rec = tp / np.maximum(float(npos), np.finfo(np.float64).eps)
    # avoid divide by zero in case the first detection matches a difficult ground truth
    prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    aos_data = aos_data / np.maximum(tp + fp, np.finfo(np.float64).eps)
    ap, aos, mrec, mpre, maos = voc_ap(rec, prec, aos_data)
    # Result = namedtuple("result", "rec, prec, ap, aos, mrec, mpre, maos, pos_thres, result_recall, result_precision, dt_scores")
    result = {
        "rec": rec,
        "prec": prec,
        "ap": ap,
        "aos": aos,
        "mrec": mrec,
        "mpre": mpre,
        "maos": maos,
        "pos_thres": pos_thres,
        "result_recall": result_recall,
        "result_precision": result_precision,
        "dt_scores": sorted_dt_scores
    }
    return result


def eval_class(gt, dt, class_id, distances, score_thresh=0.5, iou_thresh=0.5, z_center=0.5):
    if "3dbboxs" not in dt[class_id].keys():
        return None
    dt_3dbboxs = dt[class_id]["3dbboxs"]
    dt_scores = dt[class_id]["scores"]
    dt_frame_names = dt[class_id]["frame_names"]

    gts = filter_gt_by_distances(gt[class_id], distances)
    new_dt_3dbboxs, new_dt_scores, new_dt_frame_names = filter_dt_by_distance(dt_3dbboxs, dt_scores, dt_frame_names,
                                                                              distances)
    ap_dis = []
    for dt_3dbboxs, dt_scores, dt_frame_names, gt_frame_infos in zip(new_dt_3dbboxs, new_dt_scores, new_dt_frame_names,
                                                                     gts):
        result = eval_class_once(dt_3dbboxs, dt_scores, dt_frame_names, gt_frame_infos, score_thresh, iou_thresh,
                                 z_center=z_center)
        ap_dis.append(result)

    return ap_dis


def save_result_for_vistool(result_for_vis, save_result_path='result_for_vis.yaml'):
    import yaml
    with open(save_result_path, 'w') as f:
        yaml.dump(result_for_vis, f)


def eval_wrapper(params):
    gt, dt, class_id, distances, score_threshold, iou_threshold, z_center = params
    return eval_class(gt, dt, class_id, distances, score_threshold, iou_threshold, z_center=z_center)


def eval(gt, dt, class_ids, score_thresholds, iou_thresholds, distances, offline=True, show_PR=True, show_index=0,
         save_result_path=".", z_center=0.5):
    # save result
    print("compute AP...")
    result_df = pd.DataFrame()
    result_for_vis = {}  # for vis tool
    mean_all = np.zeros((len(distances), 4))  # ap aos rec prec
    eval_params = []
    dis_rets_all = []
    for i in range(len(class_ids)):
        class_id = class_ids[i]
        eval_params.append([gt, dt, class_id, distances, score_thresholds[i], iou_thresholds[i], z_center])
        res = eval_class(gt, dt, class_id, distances, score_thresholds[i], iou_thresholds[i], z_center=z_center)
        dis_rets_all.append(res)
    # dis_rets_all = apply_parallel_with_ret(eval_wrapper, eval_params, num_worker=len(class_ids))

    for i in range(len(class_ids)):
        class_result_for_vis = {}  # for vis tool
        class_id = class_ids[i]
        # dis_rets = eval_class(gt, dt, class_id, distances, score_thresholds[i], iou_thresholds[i], z_center=z_center)
        dis_rets = dis_rets_all[i]
        if dis_rets is None:
            print("class {}  is NULL.".format(clz_id_name_map[class_id]))
            continue

        for j, dis in enumerate(distances):
            ret = dis_rets[j]
            pos_thres = ret["pos_thres"]

            thres_recall = -1 if ((pos_thres is None) or (pos_thres >= len(ret["rec"]) or pos_thres < 0)) else \
            ret["rec"][pos_thres]
            thres_precision = -1 if ((pos_thres is None) or (pos_thres >= len(ret["prec"]) or pos_thres < 0)) else \
            ret["prec"][pos_thres]
            if offline:
                try:
                    statistic_data = list(map(float, [dis, thres_recall, thres_precision, ret["ap"], ret["aos"]]))
                except:
                    statistic_data = list(map(float, [dis, 0, 0, ret["ap"], ret["aos"]]))
            else:
                statistic_data = list(
                    map(float, [dis, ret["result_recall"], ret["result_precision"], ret["ap"], ret["aos"]]))
            result_df = result_df.append(pd.Series(statistic_data, name=clz_id_name_map[class_id],
                                                   index=["Distance", "Recall", 'Precision', 'AP', 'AOS']))
            if i < len(base_class_names):
                mean_all[j, 0] += ret["ap"]
                mean_all[j, 1] += ret["aos"]
                mean_all[j, 2] += statistic_data[1]
                mean_all[j, 3] += statistic_data[2]
            class_result_for_vis[dis] = {"show_data": statistic_data, "recalls": ret["mrec"].tolist(),
                                         "precisions": ret["mpre"].tolist(), "dt_scores": ret["dt_scores"].tolist()}

        result_for_vis[clz_id_name_map[class_id]] = class_result_for_vis  # for vis tool

        if offline and show_PR:
            try:
                dis_ret = dis_rets[show_index]
                plt.plot(dis_ret["mrec"], dis_ret["mpre"], label=clz_id_name_map[class_id])
                # show recall and precision with thresh=0.5
                plt.scatter(dis_ret["rec"][dis_ret["pos_thres"]], dis_ret["prec"][dis_ret["pos_thres"]], linewidth=3)
            except:
                print("show pr pic except for cls {}.".format(clz_id_name_map[class_id]))

    mean_all /= len(base_class_names)
    for i, dis in enumerate(distances):
        result_df = result_df.append(
            pd.Series([dis, mean_all[i, 2], mean_all[i, 3], mean_all[i, 0], mean_all[i, 1]], name="mAP-{}".format(dis),
                      index=["Distance", "Recall", 'Precision', 'AP', 'AOS']))

    if not os.path.exists(save_result_path):
        os.system("mkdir -p {}".format(save_result_path))
        
    save_result_for_vistool(result_for_vis, save_result_path + '/result_for_vis.yaml')
    print("********************************")

    for n, v in result_df.groupby(result_df["Distance"]):
        print(v)

    # save results
    result_df.to_csv(save_result_path + "/result.csv", encoding='utf-8')
    if offline and show_PR:
        # plot PR curve
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title("P-R curve (confidence={})".format(" ".join(list(map(str, score_thresholds)))))
        plt.legend()
        plt.savefig(save_result_path + "/result.png")
        # plt.show()
    return result_df.to_string()


@timing
def pipeline(root_path, gt_folder, dt_folder, offline=True, save_result_path="."):
    try:
        gt, dt = get_label_all(root_path, gt_folder=gt_folder, dt_folder=dt_folder, offline=offline)
        eval(gt, dt, clz_ids, score_thresholds, iou_thresholds, distances, offline=offline,
             save_result_path=save_result_path, z_center=0.5)
    except:
        print("benchmark eval error!")


def eval_hozon_voc(all_gt_datas, all_dt_datas, save_result_path="."):
    ret_str = ""

    gt = get_labels_gt(all_gt_datas)
    dt = get_labels_dt(all_dt_datas, offline=True)
    if save_result_path is None:
        save_result_path = '.'
    ret_str = eval(gt, dt, clz_ids, score_thresholds, iou_thresholds, distances, offline=True,
                    show_PR=False, save_result_path=save_result_path, z_center=0.0)
    return ret_str
