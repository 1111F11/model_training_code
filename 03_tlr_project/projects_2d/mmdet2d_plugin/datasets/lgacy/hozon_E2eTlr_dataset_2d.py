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
from ..core.evalution import eval_map_e2etlr2d
from .hozon_E2eTlr_basedatset_2d import hozonE2eTlrbasedatset2d
from .utils import  del_all
import sys

@DATASETS.register_module()
class HozonE2eDataset2d(hozonE2eTlrbasedatset2d):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.eval_class = ['Red_Turn_right', 'Red_Straight', 'Red_Turn_left', 'Red_Circle', 'Red_Turn_around', 
                        'Red_Allow_through', 'Red_Non_passage', 'Yellow_Turn_right',  'Yellow_Straight', 'Yellow_Turn_left', 'Yellow_Circle', 'Yellow_Turn_around', 
                        'Yellow_Allow_through',  'Yellow_Non_passage', 'Green_Turn_right',  'Green_Straight', 'Green_Turn_left', 'Green_Circle', 'Green_Turn_around', 
                        'Green_Allow_through',  'Green_Non_passage']
        self.epoch_start = 0
    def get_ann_info(self, idx):
        label_infos = self.data_infos[idx]['label_infos'][0]
        gt_bboxes = []
        gt_labels = [] 
        gt_colors = []
        gt_shapes = []
        for label_info in label_infos:
            gt_bboxes.append(label_info[:4])
            gt_labels.append(label_info[4])
            if label_info[4] < 7:
                gt_shapes.append(label_info[4])
                gt_colors.append(0.0)
            elif label_info[4] > 13:
                gt_shapes.append(label_info[4] - 14)
                gt_colors.append(2.0)                
            else:
                gt_shapes.append(label_info[4] - 7)
                gt_colors.append(1.0)
        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.float32)
            gt_colors = np.array(gt_colors, dtype=np.float32)
            gt_shapes = np.array(gt_shapes, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.zeros((0, 21), dtype=np.float32)
            gt_colors = np.zeros((0, 3), dtype=np.float32)
            gt_shapes = np.zeros((0, 7), dtype=np.float32)

        return dict(
            gt_bboxes = gt_bboxes,
            gt_labels = gt_labels,
            gt_colors = gt_colors,
            gt_shapes = gt_shapes
        )

    def evaluate(self, results, metrice2etlr=None, metrictlr2d=None, **kwargs):
        save_test_path = metrictlr2d['save_test_path']
        save_test_name = metrictlr2d['save_test_name']
        save_model_pred_result = metrictlr2d['save_model_pred_result']  
        scale_ranges = metrictlr2d['scale_ranges']

        if save_test_path: # 模型test时新建路径
            os.makedirs(save_test_path,exist_ok=True)
            savedStdout = sys.stdout  #保存标准输出流
            f = open( os.path.join(save_test_path, save_test_name),"a+")
            sys.stdout=f 

            Tlr2d_results = [result['tlr2d'][0] for result in results]
            Tlr2d_annotations = []
            for i in range(len(self)):
                annotations = self.get_ann_info(i)
                Tlr2d_annotation = dict()
                Tlr2d_annotation['bboxes'] = annotations['gt_bboxes'] # 3,4
                
                if len(Tlr2d_annotation['bboxes']) == 0:
                    Tlr2d_annotation['labels'] = np.zeros((0, 3), dtype=np.float32)
                else:
                    labels = annotations['gt_labels'].reshape(-1, 1)
                    gt_colors = annotations['gt_colors'].reshape(-1, 1)
                    gt_shapes = annotations['gt_shapes'].reshape(-1, 1)
                    Tlr2d_annotation['labels'] = np.concatenate((labels, gt_colors, gt_shapes), axis=1)
                Tlr2d_annotations.append(Tlr2d_annotation)
            
            if save_model_pred_result: #这个是test时保存模型推理结果
                os.makedirs(save_model_pred_result,exist_ok=True)
                for i in range(len(self)):
                    result_jsons = {}
                    filname = os.path.basename(self.data_infos[i]['filename'])[:-4]
                    save_path_pred = os.path.join(save_model_pred_result, filname+'.json')
                    for j in range(len(Tlr2d_results[i])):
                        class_name = self.eval_class[j]
                        result_jsons[class_name] = Tlr2d_results[i][j].tolist()
                    with open(save_path_pred, 'w') as f:
                        json.dump(result_jsons, f, indent=4)

            iou_thr = metrictlr2d['iou_thr']
            print_log(f'\n{"-" * 15}iou_thr: {iou_thr}{"-" * 15}')                
            mean_aps, map_eval_results = eval_map_e2etlr2d(Tlr2d_results, Tlr2d_annotations, scale_ranges=scale_ranges, iou_thr=iou_thr, dataset=self.eval_class, logger=None ,save_path=None)
            print("mean map",sum(mean_aps) / len(mean_aps))
            if save_test_path:
                sys.stdout = savedStdout
        
        # 记录训练过程
        if kwargs['train_records']:
            savedStdout = sys.stdout  
            f = open(kwargs['train_records'][0], "a+")
            sys.stdout=f
            print("The {}nd epoch评测结果:".format(self.epoch_start))

            Tlr2d_results = [result['tlr2d'][0] for result in results]
            Tlr2d_annotations = []
            for i in range(len(self)):
                annotations = self.get_ann_info(i)
                Tlr2d_annotation = dict()
                Tlr2d_annotation['bboxes'] = annotations['gt_bboxes'] # 3,4
                
                if len(Tlr2d_annotation['bboxes']) == 0:
                    Tlr2d_annotation['labels'] = np.zeros((0, 3), dtype=np.float32)
                else:
                    labels = annotations['gt_labels'].reshape(-1, 1)
                    gt_colors = annotations['gt_colors'].reshape(-1, 1)
                    gt_shapes = annotations['gt_shapes'].reshape(-1, 1)
                    Tlr2d_annotation['labels'] = np.concatenate((labels, gt_colors, gt_shapes), axis=1)
                Tlr2d_annotations.append(Tlr2d_annotation)

            if save_model_pred_result: 
                os.makedirs(save_model_pred_result,exist_ok=True)
                for i in range(len(self)):
                    result_jsons = {}
                    filname = os.path.basename(self.data_infos[i]['filename'])[:-4]
                    save_path_pred = os.path.join(save_model_pred_result, filname+'.json')
                    for j in range(len(Tlr2d_results[i])):
                        class_name = self.eval_class[j]
                        result_jsons[class_name] = Tlr2d_results[i][j].tolist()
                    with open(save_path_pred, 'w') as f:
                        json.dump(result_jsons, f, indent=4)

            iou_thr = metrictlr2d['iou_thr']
            print_log(f'\n{"-" * 15}iou_thr: {iou_thr}{"-" * 15}')                
            mean_aps, map_eval_results = eval_map_e2etlr2d(Tlr2d_results, Tlr2d_annotations, scale_ranges=scale_ranges, iou_thr=iou_thr, dataset=self.eval_class, logger=None ,save_path=None)
            self.epoch_start += kwargs['train_records'][1]
            if save_test_path:
                sys.stdout = savedStdout

        eval_results = OrderedDict()
        return eval_results

