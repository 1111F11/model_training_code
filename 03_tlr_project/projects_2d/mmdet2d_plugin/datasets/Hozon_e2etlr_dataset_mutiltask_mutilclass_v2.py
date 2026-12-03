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
from .Hozon_e2etlr_basedatset_mutiltask_mutilclass_v2 import HozonE2eTlrBasedatsetMutiltaskMutilClassv2
import sys
from ..core.evalution.eval_e2etlrv1 import *

@DATASETS.register_module()
class HozonE2eTlrDatasetMutilTaskMutilClassv2(HozonE2eTlrBasedatsetMutiltaskMutilClassv2):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        # e2e info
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

        self.turn_around_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ta_empty', -1 : 'ignore'}
        self.left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'lf_empty', -1 : 'ignore'}
        self.straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'st_empty', -1 : 'ignore'}
        self.right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ri_inside_empty',  4:'ri_empty', -1 : 'ignore'}
        self.epoch_start = 0

        # tlr2d mutilclass info
        self.label_name = ['Vehicle', 'Non_vehicle', 'Pedestrian', 'Unknown']
        self.label_name_map = {'Vehicle':0, 'Non_vehicle':1, 'Pedestrian':2, 'Unknown':3}
        
        self.subclass_colors_name = ['Red', 'Yellow', 'Green', 'empty', 'unclear']
        self.subclass_colors_name_map = {'Red':0, 'Yellow':1, 'Green':2, 'empty':3, 'unclear':-1}

        self.subclass_shapes_name = ['Turn_right', 'Straight', 'Turn_left', 'Circle', 'Turn_around', 'Allow_through', \
                'Non_passage', "empty", 'unclear']
        self.subclass_shapes_name_map = {'Turn_right':0, 'Straight':1, 'Turn_left':2, 'Circle':3, 'Turn_around':4, 'Allow_through':5, \
                'Non_passage':6, "empty":7, 'unclear':-1}
        
        self.class_num = 4
        self.subclass_color_num = 4
        self.subclass_shape_num = 8
        self.index_num = 3

    def get_tlr2d_ann_info(self, idx, index):
        label_infos = self.data_infos[idx]['tlr2d'][index]['label_infos']
        gt_bboxes = []
        gt_labels = []
        gt_colors = []
        gt_shapes = []
        gt_sub_flags = []

        for label_info in label_infos:
            gt_bboxes.append(label_info[:4])
            gt_labels.append(self.label_name_map[label_info[4]])

            gt_color_map = label_info[5][:self.index_num]
            gt_shape_map = label_info[6][:self.index_num]

            gt_subclass_colors = [0] * self.index_num * self.subclass_color_num
            gt_subclass_shapes = [0] * self.index_num * self.subclass_shape_num
            gt_subclass_flags = [1] * self.index_num
            one_hot_subclass_color = [0] * self.subclass_color_num
            one_hot_subclass_shape = [0] * self.subclass_shape_num

            for index in range(self.index_num):
                if self.subclass_colors_name_map[gt_color_map[index]] == -1 or self.subclass_shapes_name_map[gt_shape_map[index]] == -1:
                    gt_subclass_flags[index] = 0
                    gt_subclass_colors[index*self.subclass_color_num:(index+1)*self.subclass_color_num] = one_hot_subclass_color.copy()
                    gt_subclass_shapes[index*self.subclass_shape_num:(index+1)*self.subclass_shape_num] = one_hot_subclass_shape.copy()
                else:
                    one_hot_subclass_color_temp = one_hot_subclass_color.copy()
                    one_hot_subclass_color_temp[self.subclass_colors_name_map[gt_color_map[index]]] = 1
                    gt_subclass_colors[index*self.subclass_color_num:(index+1)*self.subclass_color_num] = one_hot_subclass_color_temp

                    one_hot_subclass_shape_temp = one_hot_subclass_shape.copy()
                    one_hot_subclass_shape_temp[self.subclass_shapes_name_map[gt_shape_map[index]]] = 1
                    gt_subclass_shapes[index*self.subclass_shape_num:(index+1)*self.subclass_shape_num] = one_hot_subclass_shape_temp

            gt_colors.append(gt_subclass_colors)
            gt_shapes.append(gt_subclass_shapes)
            gt_sub_flags.append(gt_subclass_flags)

        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.float32)
            gt_colors = np.array(gt_colors, dtype=np.float32)
            gt_shapes = np.array(gt_shapes, dtype=np.float32)
            gt_sub_flags = np.array(gt_sub_flags, dtype=np.float32)

        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.zeros(0, dtype=np.float32)
            gt_colors = np.zeros((0, self.index_num*self.subclass_color_num), dtype=np.float32)
            gt_shapes = np.zeros((0, self.index_num*self.subclass_shape_num), dtype=np.float32)
            gt_sub_flags = np.zeros((0, self.index_num), dtype=np.float32)

        return dict(
            gt_bboxes = gt_bboxes,
            gt_labels = gt_labels,
            gt_colors = gt_colors,
            gt_shapes = gt_shapes,
            gt_sub_flags = gt_sub_flags
        )
    
    def get_e2etlr_ann_info(self, idx):
        gt_labels = self.data_infos[idx]['e2etlr']['seqlabels']
        gt_labels = np.array(gt_labels, dtype=np.float32)
        
               
        return dict(
            gt_labels = gt_labels
        )
    
    def get_e2e_2d_tlr_ann_info(self, idx, index, index2):
        label_infos = self.data_infos[idx]['e2etlr']['seq2dlabels'][index][index2]
        if 'seqlabel2dflags' in self.data_infos[idx]['e2etlr']:
            label_flags = self.data_infos[idx]['e2etlr']['seqlabel2dflags'][index][index2]
        else:
            label_flags = 1
        
        gt_flags = [label_flags]  
        gt_bboxes = []
        gt_labels_2d = []
        gt_colors = []
        gt_shapes = []
        gt_sub_flags = []

        for label_info in label_infos:
            gt_bboxes.append(label_info[:4])
            gt_labels_2d.append(self.label_name_map[label_info[4]])

            gt_color_map = label_info[5][:self.index_num]
            gt_shape_map = label_info[6][:self.index_num]

            gt_subclass_colors = [0] * self.index_num * self.subclass_color_num
            gt_subclass_shapes = [0] * self.index_num * self.subclass_shape_num
            gt_subclass_flags = [1] * self.index_num
            one_hot_subclass_color = [0] * self.subclass_color_num
            one_hot_subclass_shape = [0] * self.subclass_shape_num

            for index in range(self.index_num):
                if self.subclass_colors_name_map[gt_color_map[index]] == -1 or self.subclass_shapes_name_map[gt_shape_map[index]] == -1:
                    gt_subclass_flags[index] = 0
                    gt_subclass_colors[index*self.subclass_color_num:(index+1)*self.subclass_color_num] = one_hot_subclass_color.copy()
                    gt_subclass_shapes[index*self.subclass_shape_num:(index+1)*self.subclass_shape_num] = one_hot_subclass_shape.copy()
                else:
                    one_hot_subclass_color_temp = one_hot_subclass_color.copy()
                    one_hot_subclass_color_temp[self.subclass_colors_name_map[gt_color_map[index]]] = 1
                    gt_subclass_colors[index*self.subclass_color_num:(index+1)*self.subclass_color_num] = one_hot_subclass_color_temp

                    one_hot_subclass_shape_temp = one_hot_subclass_shape.copy()
                    one_hot_subclass_shape_temp[self.subclass_shapes_name_map[gt_shape_map[index]]] = 1
                    gt_subclass_shapes[index*self.subclass_shape_num:(index+1)*self.subclass_shape_num] = one_hot_subclass_shape_temp

            gt_colors.append(gt_subclass_colors)
            gt_shapes.append(gt_subclass_shapes)
            gt_sub_flags.append(gt_subclass_flags)

        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels_2d = np.array(gt_labels_2d, dtype=np.float32)
            gt_colors = np.array(gt_colors, dtype=np.float32)
            gt_shapes = np.array(gt_shapes, dtype=np.float32)
            gt_sub_flags = np.array(gt_sub_flags, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels_2d = np.zeros(0, dtype=np.float32)
            gt_colors = np.zeros((0, self.index_num*self.subclass_color_num), dtype=np.float32)
            gt_shapes = np.zeros((0, self.index_num*self.subclass_shape_num), dtype=np.float32)
            gt_sub_flags = np.zeros((0, self.index_num), dtype=np.float32)
        
        gt_flags = np.array(gt_flags, dtype=np.float32)
        return dict(
            gt_bboxes = gt_bboxes,
            gt_labels_2d = gt_labels_2d,
            gt_colors = gt_colors,
            gt_shapes = gt_shapes,
            gt_sub_flags = gt_sub_flags,
            gt_flags = gt_flags
        )

        
    def evaluate(self, results,  metrice2etlr=None,  metrictlrexist_choice_balance_json2d=None, **kwargs):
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


