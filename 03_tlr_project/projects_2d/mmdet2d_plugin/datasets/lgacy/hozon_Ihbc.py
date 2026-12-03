# Copyright (c) HozonAuto. All rights reserved.
import numpy as np
import mmcv
import torch
import tempfile
import os
from os import path as osp
from mmdet.datasets import DATASETS
from mmdet.datasets.pipelines import Compose
from mmdet.datasets.custom import CustomDataset
import json
from collections import OrderedDict
from mmcv.utils import print_log
from .hozon_tsr_pole_dataset import HozonTsrPoletDataset
from .utils import  del_all
import sys
@DATASETS.register_module()
class HozonIhbcDataset(HozonTsrPoletDataset):
    CLASSES = ('headlight','taillight','Brakelight','unknown', 'roadlight')
    Sence_class = ('far_light', 'far_near_light', 'near_light', 'dusk_light')
    
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.sence_class_num = 4
       
    def get_ann_info(self, idx):
        jsonfile = self.data_infos[idx]['jsonfile']
        gt_bboxes = []
        gt_labels = [] 
        gt_sences  = []
        gt_bboxes_ignore = []

        with open(jsonfile, 'r') as fjson:
            json_cnt = json.load(fjson)
            image_width = json_cnt['ImageWidth']
            image_height = json_cnt['ImageHeight']
            ImageName = json_cnt['ImageName']
            Ihbc_infos = json_cnt['IHBC_light']
            if self.task_flag == 1:
                if '71_camera_' in ImageName:
                    if len(Ihbc_infos) != 0:
                        for i,Ihbc_info in enumerate(Ihbc_infos):
                            x1,y1,x2,y2 = Ihbc_info['Bbox']
                            bbox = [x1,y1,x2,y2]
                            gt_bboxes.append(bbox)
                            gt_labels.append(Ihbc_info["Category_id"])
            elif self.task_flag == 2:
                if '73_camera_' in ImageName:
                    gt_sences.append(json_cnt['IHBC'])

        if gt_bboxes_ignore:
            gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
        else:
            gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)
        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.zeros((0, 5), dtype=np.float32)
            
        if gt_sences:
            gt_sences = np.array(gt_sences, dtype=np.float32)
        else:
            gt_sences = np.zeros((0, self.sence_class_num), dtype=np.float32)

        return dict(
            bboxes = gt_bboxes,
            labels = gt_labels,
            sences = gt_sences,
            bboxes_ignore=gt_bboxes_ignore
        )
        
    def evaluate(self, results, metric='mAP', logger=None, iou_thr=0.5, scale_ranges=None, save_path=None,save_eval_name=None,save_json=None):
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
        if save_path:
            # if os.path.exists(save_path):
            #     del_all(save_path)
            os.makedirs(save_path,exist_ok=True)
            savedStdout = sys.stdout  #保存标准输出流
            f = open( os.path.join(save_path,save_eval_name),"a+")
            sys.stdout=f        
            
        allowed_metrics = ['mAP']
        if metric not in allowed_metrics:
            raise KeyError(f'metric {metric} is not supported')
    
        IHBC_results = [result['Ihbc'][0] for result in results]
        IHBC_annotations = []
        eval_results = OrderedDict()
        if save_json:
            json_save_path = os.path.join(save_path,'json_file')
            # if os.path.exists(json_save_path):
            #         del_all(json_save_path)
            os.makedirs(json_save_path,exist_ok=True)
            for i in range(len(self)):
                result_jsons = {}
                filname = os.path.basename(self.data_infos[i]['filename'])[:-4]
                save_path_pred = os.path.join(json_save_path,filname+'.json')
                for j in range(len(IHBC_results[i][0])):
                    class_name = self.CLASSES[j]
                    result_jsons[class_name] = IHBC_results[i][0][j].tolist()
                result_jsons['IHBC_sence'] =  []
                result_jsons['IHBC_sence'].append(IHBC_results[i][1][0].tolist())
                result_jsons['IHBC_sence'].append(IHBC_results[i][1][1].tolist())
                with open(save_path_pred, 'w') as f:
                    json.dump(result_jsons, f, indent=4)

        return eval_results

# @DATASETS.register_module()
# class HozonIhbcsenceDataset(HozonIHBCPoletDataset):
#     CLASSES = ('headlight','taillight','Brakelight','unknown')
#     Sence_class = ('far_light', 'far_near_light', 'near_light', 'dusk_light')
    
#     def __init__(self,**kwargs):
#         super().__init__(**kwargs)
#         self.sence_class_num = 4
       

#     def get_ann_info(self, idx):
#         jsonfile = self.data_infos[idx]['jsonfile']
#         gt_bboxes = []
#         gt_labels = [] 
#         gt_sences  = []
#         gt_bboxes_ignore = []

#         with open(jsonfile, 'r') as fjson:
#             json_cnt = json.load(fjson)
#             image_width = json_cnt['ImageWidth']
#             image_height = json_cnt['ImageHeight']
#             ImageName = json_cnt['ImageName']
#             gt_sences.append(json_cnt['IHBC'])

#         if gt_bboxes_ignore:
#             gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
#         else:
#             gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)
#         if gt_bboxes:
#             gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
#             gt_labels = np.array(gt_labels, dtype=np.float32)
#         else:
#             gt_bboxes = np.zeros((0, 4), dtype=np.float32)
#             gt_labels = np.zeros((0, 4), dtype=np.float32)        
#         if gt_sences:
#             gt_sences = np.array(gt_sences, dtype=np.float32)
#         else:
#             gt_sences = np.zeros((0, self.sence_class_num), dtype=np.float32)

#         return dict(
#             bboxes = gt_bboxes,
#             labels = gt_labels,
#             sences = gt_sences,
#             bboxes_ignore=gt_bboxes_ignore
#         )
        
#     def evaluate(self, results, metric='mAP', logger=None, iou_thr=0.5, scale_ranges=None, save_path=None,save_eval_name=None,save_json=None):
#         """
#         Evaluate the results of the dataset
        
#         Args:
#         results(list): the length of the list is the imgs num, the item of the 
#                        list is a dict{vehicle_bbox_results(list), element_bbox_results(list)}.
#         metric (str | list[str]): Metrics to be evaluated.
#         logger (logging.Logger | None | str): Logger used for printing
#                 related information during evaluation. Default: None.
#         iou_thr (float | list[float]): IoU threshold. Default: 0.5.
#         scale_ranges (list[tuple] | None): Range of scales to be evaluated,
#             in the format [(min1, max1), (min2, max2), ...]. A range of
#             (32, 64) means the area range between (32**2, 64**2).
#             Default: None.
#         distance_ranges(list[tuple] | None): Range of distance to be evaluated.
#         """
#         if not isinstance(metric, str):
#             assert len(metric) == 1
#             metric = metric[0]
#         if save_path:
#             if os.path.exists(save_path):
#                 del_all(save_path)
#             os.makedirs(save_path,exist_ok=True)
#             savedStdout = sys.stdout  #保存标准输出流
#             f = open( os.path.join(save_path,save_eval_name),"a+")
#             sys.stdout=f        
            
#         allowed_metrics = ['mAP']
#         if metric not in allowed_metrics:
#             raise KeyError(f'metric {metric} is not supported')
    
#         IHBC_results = [result['IHBC'][0] for result in results]
#         IHBC_annotations = []
#         for i in range(len(self)):
#             annotations = self.get_ann_info(i)
#             IHBC_annotation = dict()
#             IHBC_annotation['bboxes'] = annotations['bboxes'] # 3,4
#             IHBC_annotation['bboxes_ignore'] = annotations['bboxes_ignore']
            
#             if len(IHBC_annotation['bboxes']) == 0:
#                 IHBC_annotation['labels'] = np.zeros((0, 4), dtype=np.float32)
#             else:
#                 labels = annotations['labels'].reshape(-1, 1)
#                 proh_directions = annotations['proh_directions'].reshape(-1, 1)
#                 proh_objects = annotations['proh_objects'].reshape(-1, 1)
#                 limit_speeds = annotations['limit_speeds'].reshape(-1, 1)
#                 IHBC_annotation['labels'] = np.concatenate((labels, proh_directions,proh_objects,limit_speeds), axis=1)
#             IHBC_annotations.append(IHBC_annotation)
        
#         if save_json:
#             json_save_path = os.path.join(save_path,'json_file')
#             if os.path.exists(json_save_path):
#                     del_all(json_save_path)
#             os.makedirs(json_save_path,exist_ok=True)
#             for i in range(len(self)):
#                 result_jsons = {}
#                 filname = os.path.basename(self.data_infos[i]['filename'])[:-4]
#                 save_path_pred = os.path.join(json_save_path,filname+'.json')
#                 for j in range(len(IHBC_results[i])):
#                     class_name = self.CLASSES[j]
#                     result_jsons[class_name] = IHBC_results[i][j].tolist()
                    
#                 with open(save_path_pred, 'w') as f:
#                     json.dump(result_jsons, f, indent=4)
        
#         # iou的阈值
#         iou_thrs = [iou_thr] if isinstance(iou_thr, float) else iou_thr
        
#         eval_results = OrderedDict()
#         # 计算map指标
#         if metric == 'mAP':
#             assert isinstance(iou_thrs, list)
#             mean_aps = []
#             for iou_thr in iou_thrs:
#                 #计算map
#                 # print_log(f'\n{"-" * 15}iou_thr: {iou_thr}{"-" * 15}')                
#                 mean_ap, map_eval_results = eval_map_HonZon(IHBC_results, IHBC_annotations, scale_ranges=scale_ranges, iou_thr=iou_thr, dataset=self.CLASSES, logger=logger ,save_path=save_path)
        
#                 IHBC_eval_results = eval_IHBC_Hozon(IHBC_results, IHBC_annotations, map_eval_results, iou_thr, scale_ranges=scale_ranges, dataset=self.CLASSES, logger=logger,save_path=save_path)
#                 # eval_results[f'Attrs_Error{int(iou_thr*100):02d}'] = vru_attrs_eval_results
#             # eval_results['mAP'] = sum(mean_aps) / len(mean_aps)
   
#         if save_path:
#             # print(eval_results)
#             sys.stdout = savedStdout  #恢复标准输出流
#         print(eval_results)

#         return eval_results

