# Copyright (c) HozonAuto. All rights reserved.
import numpy as np
import mmcv
import torch
# import pyquaternion
from os import path as osp
from mmdet.datasets import DATASETS
from mmdet.datasets.pipelines import Compose
from mmdet.datasets.custom import CustomDataset
import json
from collections import OrderedDict
from mmcv.utils import print_log
from ..core.evalution import eval_map_HonZon
from .hozon_element_dataset import HozonElementDataset

@DATASETS.register_module()
class HozonElemenArrowtDataset(HozonElementDataset):
    CLASSES = ('straight','straight_left','left', 'right', 'straight_right', \
               'turn_around', 'straight_turn_around', 'left_turn_around', 'left_right', \
               'left_flow', 'right_flow', 'three_direction', 
               )
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.arrow_corner_nums = 21 # arrow type num 

    def get_ann_info(self, idx):
        jsonfile = self.data_infos[idx]['jsonfile']
        gt_bboxes = []
        gt_labels = [] 
        gt_arrow_corners = []
        gt_bboxes_ignore = [] 

        with open(jsonfile, 'r') as fjson:
            json_cnt = json.load(fjson)
            image_width = json_cnt['imageWidth']
            image_height = json_cnt['imageHeight']
        
            # loading arrow info
            arrow_infos = json_cnt['arrow']
            if len(arrow_infos) != 0:
                for i, arrow_info in enumerate(arrow_infos):
                    x1,y1,x2,y2 = arrow_info['bbox']
                    bbox = [x1,y1,x2,y2]
                    gt_bboxes.append(bbox)
                    gt_labels.append(arrow_info["category_id"] - 1) # 标注类别从1开始的
                    corner_indexs = [0.0] * self.arrow_corner_nums * 2 
                    gt_per_img_arrow_corners= arrow_info['corners']
                    for j,gt_per_img_arrow_corner in enumerate(gt_per_img_arrow_corners):
                        corner_index = gt_per_img_arrow_corner[2] - 1  # 标注角点类别从1开始的
                        corner_indexs[corner_index*2:corner_index*2+2] = gt_per_img_arrow_corner[0:2]
                    gt_arrow_corners.append(corner_indexs)
            
        if gt_bboxes_ignore:
            gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
        else:
            gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)
        
        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.float32)
            gt_arrow_corners = np.array(gt_arrow_corners, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.zeros((0, 1), dtype=np.float32)
            gt_arrow_corners = np.zeros((0, self.arrow_corner_nums * 2), dtype=np.float32)
        
        return dict(
            bboxes = gt_bboxes,
            labels = gt_labels,
            arrow_corners = gt_arrow_corners,
            bboxes_ignore=gt_bboxes_ignore
        )

    def evaluate(self, results, metric='mAP', logger=None, iou_thr=0.5, scale_ranges=None):
        """
        Evaluate the results of the dataset
        
        Args:
        results(list): the length of the list is the imgs num, the item of the 
                       list is a dict{vehicle_bbox_results(list), element_bbox_results(list)}.
        metric (str | list[str]): Metrics to be evaluated.
        logger (logging.Logger | None | str): Logger used for printing
                related information during evaluation. Default: None.
        iou_thr (float | list[float]): IoU threshold. Default: 0.5.
        scale_ranges (list[tuple] | None): Range of scales to be evaluated,
            in the format [(min1, max1), (min2, max2), ...]. A range of
            (32, 64) means the area range between (32**2, 64**2).
            Default: None.
        distance_ranges(list[tuple] | None): Range of distance to be evaluated.
        """
        if not isinstance(metric, str):
            assert len(metric) == 1
            metric = metric[0]

        allowed_metrics = ['mAP']
        if metric not in allowed_metrics:
            raise KeyError(f'metric {metric} is not supported')
        Arrow_results = [result['Arrow'][0] for result in results]
        element_annotations = []
        for i in range(len(self)):
            annotations = self.get_ann_info(i)
            element_annotation = dict()
            element_annotation['bboxes'] = annotations['bboxes'] # 3,4
            element_annotation['bboxes_ignore'] = annotations['bboxes_ignore']
            
            if len(element_annotation['bboxes']) == 0:
                element_annotation['labels'] = np.zeros((0, 43), dtype=np.float32)
            else:
                labels = annotations['labels'].reshape(-1, 1)
                corners = annotations['arrow_corners']
                element_annotation['labels'] = np.concatenate((labels, corners), axis=1)
            element_annotations.append(element_annotation)
            
        # iou的阈值
        iou_thrs = [iou_thr] if isinstance(iou_thr, float) else iou_thr
        
        eval_results = OrderedDict()
        # 计算map指标
        if metric == 'mAP':
            assert isinstance(iou_thrs, list)
            mean_aps = []
            for iou_thr in iou_thrs:
                #计算map
                print_log(f'\n{"-" * 15}iou_thr: {iou_thr}{"-" * 15}')                
                mean_ap, map_eval_results = eval_map_HonZon(Arrow_results, element_annotations, scale_ranges=scale_ranges, iou_thr=iou_thr, dataset=self.CLASSES, logger=logger)
                if isinstance(mean_ap, list):
                    eval_results[f'AP{int(iou_thr*100):02d}'] = round(mean_ap[-1], 3)
                    mean_aps.append(mean_ap[-1])
                else:
                    eval_results[f'AP{int(iou_thr*100):02d}'] = round(mean_ap, 3)
                    mean_aps.append(mean_ap)
                #corner指标
                element_corner_eval_results = eval_Arrow_corners_Hozon(Arrow_results, element_annotations, map_eval_results, iou_thr, scale_ranges=scale_ranges, dataset=self.CLASSES, logger=logger)
                # eval_results[f'Attrs_Error{int(iou_thr*100):02d}'] = vru_attrs_eval_results
            eval_results['mAP'] = sum(mean_aps) / len(mean_aps)
        else:
            raise NotImplementedErrorp
        
        return eval_results


        


