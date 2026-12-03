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
from .hozon_tsr_pole_dataset import HozonTsrPoletDataset


@DATASETS.register_module()
class HozonPoleDataset(HozonTsrPoletDataset):
    CLASSES = ('pole')
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.pole_corner_nums = 2 # center 
        
    def get_ann_info(self, idx):
        jsonfile = self.data_infos[idx]['jsonfile']
        gt_bboxes = []
        gt_labels = [] 
        gt_pole_corners = []
        gt_bboxes_ignore = [] 

        with open(jsonfile, 'r') as fjson:
            json_cnt = json.load(fjson)
            image_width = json_cnt['ImageWidth']
            image_height = json_cnt['ImageHeight']
            # loading cricle info
            pole_infos = json_cnt['Pole']
            if len(pole_infos) != 0:
                for i,pole_info in enumerate(pole_infos):
                    x1,y1,x2,y2 = pole_info['Pl_bbox']
                    bbox = [x1,y1,x2,y2]
                    gt_bboxes.append(bbox)
                    # gt_labels.append(pole_info["category_id"])
                    gt_labels.append(0)
                    corner_indexs = [0.0] * self.pole_corner_nums * 2 # (xy两个点)
                    gt_per_img_pole_corners= pole_info['Pl_keypoints']
                    max_index = np.argmax(np.array(gt_per_img_pole_corners)[:,2])
                    min_index = np.argmin(np.array(gt_per_img_pole_corners)[:,2])
                    corner_indexs[0:2] = gt_per_img_pole_corners[min_index][0:2]
                    corner_indexs[2:4] = gt_per_img_pole_corners[max_index][0:2]
                    gt_pole_corners.append(corner_indexs)
    
        if gt_bboxes_ignore:
            gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
        else:
            gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)
        
        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.float32)
            gt_pole_corners = np.array(gt_pole_corners, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.zeros((0, 1), dtype=np.float32)
            gt_pole_corners = np.zeros((0, self.pole_corner_nums * 2), dtype=np.float32)
        
        return dict(
            bboxes = gt_bboxes,
            labels = gt_labels,
            pole_corners = gt_pole_corners,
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

        Ctrb_results = [result['Ctrb'][0] for result in results]
        element_annotations = []
        for i in range(len(self)):
            annotations = self.get_ann_info(i)
            element_annotation = dict()
            element_annotation['bboxes'] = annotations['bboxes'] # 3,4
            element_annotation['bboxes_ignore'] = annotations['bboxes_ignore']
            
            if len(element_annotation['bboxes']) == 0:
                element_annotation['labels'] = np.zeros((0, 19), dtype=np.float32)
            else:
                labels = annotations['labels'].reshape(-1, 1)
                corners = annotations['bum_cir_tri_rec_corners']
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
                mean_ap, map_eval_results = eval_map_HonZon(Ctrb_results, element_annotations, scale_ranges=scale_ranges, iou_thr=iou_thr, dataset=self.CLASSES, logger=logger)
                if isinstance(mean_ap, list):
                    eval_results[f'AP{int(iou_thr*100):02d}'] = round(mean_ap[-1], 3)
                    mean_aps.append(mean_ap[-1])
                else:
                    eval_results[f'AP{int(iou_thr*100):02d}'] = round(mean_ap, 3)
                    mean_aps.append(mean_ap)
                #corner指标
                element_corner_eval_results = eval_Ctrb_corners_Hozon(Ctrb_results, element_annotations, map_eval_results, iou_thr, scale_ranges=scale_ranges, dataset=self.CLASSES, logger=logger)
                # eval_results[f'Attrs_Error{int(iou_thr*100):02d}'] = vru_attrs_eval_results
            eval_results['mAP'] = sum(mean_aps) / len(mean_aps)
        else:
            raise NotImplementedErrorp
        
        return eval_results


        


