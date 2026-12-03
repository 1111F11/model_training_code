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
from .hozon_E2eTlr_basedatse_mutil_taskv1 import hozonE2eTlrbasedatseMutilTaskv1
from .utils import  del_all
import sys
from ..core.evalution.eval_e2etlrv1 import *


@DATASETS.register_module()
class HozonE2eTlrDatasetMutilTaskv1(hozonE2eTlrbasedatseMutilTaskv1):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.turn_around = 3
        self.left = 3
        self.straight = 3
        self.right = 2
        self.load_scene = 2
        self.broadcategory_name2num = {'unempty' : 0, 'empty' : 1}
        self.turn_around_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ignore' : -1}
        self.left_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ignore' : -1}
        self.straight_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ignore' : -1}
        self.right_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ignore' : -1}
        
        self.broadcategory_num2name = { 0 : 'unempty', 1 : 'empty'}
        self.turn_around_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
        self.left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
        self.straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
        self.right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
        self.epoch_start = 0

    def get_tlr2d_ann_info(self, idx, index):
        label_infos = self.data_infos[idx]['tlr2d'][index]['label_infos'][0]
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

    def get_e2etlr_ann_info(self, idx):
        seqlabels = self.data_infos[idx]['e2etlr']['seqlabels']
        gt_labels = seqlabels
        gt_labels = np.array(gt_labels, dtype=np.float32)
        
        return dict(
            gt_labels = gt_labels
        )
        
    def evaluate(self, results,  metrice2etlr=None,  metrictlr2d=None, **kwargs):
        save_test_path = metrice2etlr['save_test_path']
        save_test_name = metrice2etlr['save_test_name']

        E2etlr_results = [result['e2etlr'] for result in results]
        E2etlr_annotations = []
        for i in range(len(self)):
            annotations = self.get_ann_info(i)
            E2etlr_annotations.append(annotations['gt_labels'])
        
        result_jsons = []
        for i in range(len(self)):
            filname = os.path.basename(self.data_infos[i]['seqimgsname'])[:-5]
            eletlr_pred_result = E2etlr_results[i]
            bc_max_scores, bc_pred_labels = torch.max(eletlr_pred_result[0], 1)
            ta_max_scores, ta_pred_labels = torch.max(eletlr_pred_result[1], 1)
            lf_max_scores, lf_pred_labels = torch.max(eletlr_pred_result[2], 1)
            st_max_scores, st_pred_labels = torch.max(eletlr_pred_result[3], 1)
            # ri_max_scores, ri_pred_labels = torch.max(eletlr_pred_result[4], 1)
            
            bc_scores = eletlr_pred_result[0].cpu().numpy()
            ta_scores = eletlr_pred_result[1].cpu().numpy()
            lf_scores = eletlr_pred_result[2].cpu().numpy()
            st_scores = eletlr_pred_result[3].cpu().numpy()
            # ri_scores = eletlr_pred_result[4].cpu().numpy()
    
            bc_max_scores = bc_max_scores.cpu().numpy()
            ta_max_scores = ta_max_scores.cpu().numpy()
            lf_max_scores = lf_max_scores.cpu().numpy()
            st_max_scores = st_max_scores.cpu().numpy()
            # ri_max_scores = ri_max_scores.cpu().numpy()

            bc_pred_name = self.broadcategory_num2name[bc_pred_labels.item()]
            ta_pred_name = self.turn_around_num2name[ta_pred_labels.item()]
            lf_pred_name = self.left_num2name[lf_pred_labels.item()]
            st_pred_name = self.straight_num2name[st_pred_labels.item()]
            # ri_pred_name = self.right_num2name[ri_pred_labels.item()]
            
            E2etlr_annotation = E2etlr_annotations[i]
            
            bc_label = self.broadcategory_num2name[int(E2etlr_annotation[0])]
            ta_label = self.turn_around_num2name[int(E2etlr_annotation[1])]
            lf_label = self.left_num2name[int(E2etlr_annotation[2])]
            st_label = self.straight_num2name[int(E2etlr_annotation[3])]
            # ri_label = self.right_num2name[int(E2etlr_annotation[4])]
            
            
            result = dict()
            result['data_name'] = filname
            
            result['broadcategory_info'] = dict()
            result['broadcategory_info']['broadcategory_pred_name'] = bc_pred_name
            result['broadcategory_info']['broadcategory_pred_scores'] =  str(bc_scores[0][0]) + "," + str(st_scores[0][1])
            result['broadcategory_info']['broadcategory_label'] =  bc_label
            
            result['turn_around_info'] = dict()
            result['turn_around_info']['turn_around_pred_name'] = ta_pred_name
            result['turn_around_info']['turn_around_pred_scores'] =   str(ta_scores[0][0]) + "," + str(ta_scores[0][1]) + "," + str(ta_scores[0][2])  
            result['turn_around_info']['turn_around_label'] =  ta_label
        
            result['left_info'] = dict()
            result['left_info']['left_pred_name'] = lf_pred_name
            result['left_info']['left_pred_scores'] =  str(lf_scores[0][0]) + "," + str(lf_scores[0][1]) + "," + str(lf_scores[0][2])  
            result['left_info']['left_label'] =  lf_label
            
            result['straight_info'] = dict()
            result['straight_info']['straight_pred_name'] = st_pred_name
            result['straight_info']['straight_pred_scores'] =  str(st_scores[0][0]) + "," + str(st_scores[0][1]) + "," + str(st_scores[0][2])  
            result['straight_info']['straight_label'] =  st_label
            
            # result['right_info'] = dict()
            # result['right_info']['right_pred_name'] = ri_pred_name
            # result['right_info']['right_pred_scores'] =  str(ri_scores[0][0]) + "," + str(ri_scores[0][1]) + "," + str(ri_scores[0][2])  
            # result['right_info']['right_label'] =  ri_label
            result_jsons.append(result)
        
        if save_test_path:
            # if os.path.exists(save_test_path):
            #     del_all(save_test_path)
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


