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
from .Hozon_e2etlr_basedatset_e2e_v1 import HozonE2eTlrBasedatsetE2ev1
import sys
from ..core.evalution.eval_e2etlrv5_simple_v2 import *


@DATASETS.register_module()
class HozonE2eTlrDatasetE2ev1(HozonE2eTlrBasedatsetE2ev1):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.turn_around = 3
        self.left = 3
        self.straight = 3
        self.right = 3
        self.load_scene = 2
        self.broadcategory_name2num = {'unempty' : 0, 'empty' : 1}
        self.turn_around_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ta_empty' : 3, 'ignore' : -1}
        self.left_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'lf_empty' : 3, 'ignore' : -1}
        self.straight_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'st_empty' : 3, 'ignore' : -1}
        self.right_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ri_inside_empty' : 3, 'ri_empty' : 4, 'ignore' : -1}
        
        self.broadcategory_num2name = { 0 : 'unempty', 1 : 'empty'}
        self.turn_around_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ta_empty', -1 : 'ignore'}
        self.left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'lf_empty', -1 : 'ignore'}
        self.straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'st_empty', -1 : 'ignore'}
        self.right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ri_inside_empty',  4:'ri_inside_empty', -1 : 'ignore'}
        self.epoch_start = 0
        self.distance_ranges = np.array([(-2,0),(0,60),(60,80),(80,120),(120,140),(140,160),(160,250),(250,1998)])

    def get_ann_info(self, idx):
        gt_labels = self.data_infos[idx]['seqlabels']
        range_valid = self.data_infos[idx]['range_valid']
        gt_labels = np.array(gt_labels, dtype=np.float32)
        
        return dict(
            gt_labels = gt_labels,
            range_valid = range_valid
        )
        
    def evaluate(self, results,  metrice2etlr=None,  metrictlr2d=None, **kwargs):
        save_test_path = metrice2etlr['save_test_path']
        save_test_name = metrice2etlr['save_test_name']
        threshold = metrice2etlr['threshold']

        E2etlr_results = [result['e2etlr'] for result in results]
        E2etlr_annotations = []
        for i in range(len(self)):
            annotations = self.get_ann_info(i)
            E2etlr_annotation = {}
            E2etlr_annotation['gt_labels'] = annotations['gt_labels']
            E2etlr_annotation['range_valid'] = annotations['range_valid']
            E2etlr_annotations.append(E2etlr_annotation)
        
        result_jsons = []
        for i in range(len(self)):
            filname = os.path.basename(self.data_infos[i]['seqimgsname'])[:-5]
            E2etlr_annotation = E2etlr_annotations[i]            
            bc_label = self.broadcategory_num2name[int(E2etlr_annotation['gt_labels'][0])]
            ta_label = self.turn_around_num2name[int(E2etlr_annotation['gt_labels'][1])]
            lf_label = self.left_num2name[int(E2etlr_annotation['gt_labels'][2])]
            st_label = self.straight_num2name[int(E2etlr_annotation['gt_labels'][3])]
            ri_label = self.right_num2name[int(E2etlr_annotation['gt_labels'][4])]
            label_range = E2etlr_annotation['range_valid']
            
            eletlr_pred_result = E2etlr_results[i]
            for j in range(len(eletlr_pred_result)):
                bc_max_scores, bc_pred_labels = torch.max(eletlr_pred_result[j][0], 1)
                bc_pred_name = self.broadcategory_num2name[bc_pred_labels.item()]

                ta_max_scores, ta_pred_labels = torch.max(eletlr_pred_result[j][1], 1)
                if ta_max_scores < threshold:
                    ta_pred_labels = -1
                    ta_pred_name = self.turn_around_num2name[ta_pred_labels]
                else:
                    ta_pred_name = self.turn_around_num2name[ta_pred_labels.item()]

                lf_max_scores, lf_pred_labels = torch.max(eletlr_pred_result[j][2], 1)
                if lf_max_scores < threshold:
                    lf_pred_labels = -1
                    lf_pred_name = self.left_num2name[lf_pred_labels]
                else:
                    lf_pred_name = self.left_num2name[lf_pred_labels.item()]

                st_max_scores, st_pred_labels = torch.max(eletlr_pred_result[j][3], 1)
                if st_max_scores < threshold:
                    st_pred_labels = -1
                    st_pred_name = self.straight_num2name[st_pred_labels]
                else:
                    st_pred_name = self.straight_num2name[st_pred_labels.item()]

                ri_max_scores, ri_pred_labels = torch.max(eletlr_pred_result[j][4], 1)
                if ri_max_scores < threshold:
                    ri_pred_labels = -1
                    ri_pred_name = self.right_num2name[ri_pred_labels]
                else:
                    ri_pred_name = self.right_num2name[ri_pred_labels.item()]

                bc_scores = eletlr_pred_result[j][0].cpu().numpy()
                ta_scores = eletlr_pred_result[j][1].cpu().numpy()
                lf_scores = eletlr_pred_result[j][2].cpu().numpy()
                st_scores = eletlr_pred_result[j][3].cpu().numpy()
                ri_scores = eletlr_pred_result[j][4].cpu().numpy()
        
                bc_max_scores = bc_max_scores.cpu().numpy()
                ta_max_scores = ta_max_scores.cpu().numpy()
                lf_max_scores = lf_max_scores.cpu().numpy()
                st_max_scores = st_max_scores.cpu().numpy()
                ri_max_scores = ri_max_scores.cpu().numpy()
                
                result = dict()
                result['data_name'] = filname
                result['label_range'] = label_range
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
                
                result['right_info'] = dict()
                result['right_info']['right_pred_name'] = ri_pred_name
                result['right_info']['right_pred_scores'] =  str(ri_scores[0][0]) + "," + str(ri_scores[0][1]) + "," + str(ri_scores[0][2]) + "," + str(ri_scores[0][3])
                result['right_info']['right_label'] =  ri_label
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
            e2etlr_acc(result_jsons, self.distance_ranges)
            e2etlr_precision_recall_f1(result_jsons, self.distance_ranges)
            sys.stdout = savedStdout  #恢复标准输出流
            
        if kwargs['train_records']:
            savedStdout = sys.stdout  #保存标准输出流
            f = open(kwargs['train_records'][0], "a+")
            sys.stdout=f
            print("The {}nd epoch评测结果:".format(self.epoch_start + kwargs['train_records'][1]))
            e2etlr_acc(result_jsons, self.distance_ranges)
            e2etlr_precision_recall_f1(result_jsons, self.distance_ranges)        
            self.epoch_start += kwargs['train_records'][1]
            sys.stdout = savedStdout  #恢复标准输出流

        return dict()
