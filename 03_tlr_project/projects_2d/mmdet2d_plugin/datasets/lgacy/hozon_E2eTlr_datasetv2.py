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
from .hozon_E2eTlr_basedatset import hozonE2eTlrbasedatset
from .utils import  del_all
import sys
from ..core.evalution.eval_e2etlr import *


@DATASETS.register_module()
class HozonE2eTlrDatasetv2(hozonE2eTlrbasedatset):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.straight = 3
        self.left = 3
        self.right = 2
        self.yellow = 2
        self.straight_name2num = {'allowstraight' : 0, 'unstraight' : 1, 'unknownstraight' : -1}
        self.left_name2num = {'allowleft' : 0, 'unleft' : 1, 'unknownleft' : -1}
        self.right_name2num = {'allowright' : 0, 'unright' : 1, 'unknownright' : -1}
        self.broadCategory_name2num = {'intersection' : 0, 'non_intersection' : 1, 'turning_data' : 2}

        self.straight_num2name = {0 : 'allowstraight', 1 : 'unstraight', -1 : 'unknownstraight'}
        self.left_num2name = {0 : 'allowleft', 1 : 'unleft', -1 : 'unknownleft'}
        self.right_num2name = {0 :'allowright', 1 :'unright', -1 : 'unknownright'}
        self.broadCategory_name2num = {0 : 'intersection', 1 : 'non_intersection', 2 : 'turning_data'}
        self.epoch_start = 0

    def get_ann_info(self, idx):
        seqlabels = self.data_infos[idx]['seqlabels']
        gt_labels = []
        gt_straight = seqlabels['straight']
        gt_left = seqlabels['left']
        gt_right = seqlabels['right']
        gt_broadCategory = seqlabels['broadCategory']

        gt_labels.append(self.straight_name2num[gt_straight])
        gt_labels.append(self.left_name2num[gt_left])
        gt_labels.append(self.right_name2num[gt_right])
        gt_labels.append(self.broadCategory_name2num[gt_broadCategory])
        gt_labels = np.array(gt_labels, dtype=np.float32)
        
        return dict(
            gt_labels = gt_labels
        )
        
    def evaluate(self, results,  metric='mAP',  save_test_path =None, save_test_name=None, **kwargs):
        if not isinstance(metric, str):
            assert len(metric) == 1
            metric = metric[0]
        
        E2etlr_results = [result['e2etlr'] for result in results]
        E2etlr_annotations = []
        for i in range(len(self)):
            annotations = self.get_ann_info(i)
            E2etlr_annotations.append(annotations['gt_labels'])
        
        result_jsons = []
        for i in range(len(self)):
            filname = os.path.basename(self.data_infos[i]['seqimgsname'])[:-4]
            eletlr_pred_result = E2etlr_results[i]
            st_max_scores, st_labels = torch.max(eletlr_pred_result[0], 1)
            lf_max_scores, lf_labels = torch.max(eletlr_pred_result[1], 1)
            st_scores = eletlr_pred_result[0].cpu().numpy()
            lf_scores = eletlr_pred_result[1].cpu().numpy()
            # print("pred_result", st_max_scores, lf_max_scores)
            st_max_scores = st_max_scores.cpu().numpy()
            lf_max_scores = lf_max_scores.cpu().numpy()
            st_pred_name = self.straight_num2name[st_labels.item()]
            lf_pred_name = self.left_num2name[lf_labels.item()]
            E2etlr_annotation = E2etlr_annotations[i]
            st_label = self.straight_num2name[int(E2etlr_annotation[0])]
            lf_label = self.left_num2name[int(E2etlr_annotation[1])]
            result = dict()
            result['data_name'] = filname
            result['straight_info'] = dict()
            result['straight_info']['straight_pred_name'] = st_pred_name
            result['straight_info']['straight_pred_scores'] =  str(st_scores[0][0]) + "," + str(st_scores[0][1])  
            result['straight_info']['straight_label'] =  st_label
            
            result['left_info'] = dict()
            result['left_info']['left_pred_name'] = lf_pred_name
            result['left_info']['left_pred_scores'] =  str(lf_scores[0][0]) +"," + str(lf_scores[0][1])  
            result['left_info']['left_label'] =  lf_label
            result_jsons.append(result)
        
        if save_test_path:
            if os.path.exists(save_test_path):
                del_all(save_test_path)
            os.makedirs(save_test_path,exist_ok=True)
            json_save_path = os.path.join(save_test_path, save_test_name)
            with open(json_save_path, 'w') as f:
                json.dump(result_jsons, f, indent=4)
            savedStdout = sys.stdout  #保存标准输出流
            f = open(json_save_path, "a+")
            sys.stdout=f
            print('\n')
            e2etlr_acc(result_jsons)
            e2etlr_precision_recall_f1(result_jsons)
            sys.stdout = savedStdout  #恢复标准输出流
            
        if kwargs['train_records']:
            savedStdout = sys.stdout  #保存标准输出流
            f = open(kwargs['train_records'][0], "a+")
            sys.stdout=f
            print("The {}nd epoch评测结果:".format(self.epoch_start))
            e2etlr_acc(result_jsons)
            e2etlr_precision_recall_f1(result_jsons)         
            self.epoch_start += kwargs['train_records'][1]
            sys.stdout = savedStdout  #恢复标准输出流

        return dict()


