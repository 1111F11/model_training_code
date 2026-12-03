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
from ..core.evalution import eval_map_e2etlr2d_v1, eval_Tlr2d_Hozon_Attr
from .Hozon_e2etlr_basedatset_2d_mutil_class import HozonE2eTlrDasedatset2dMutilClass
import sys

@DATASETS.register_module()
class HozonE2eDataset2dMutilClass(HozonE2eTlrDasedatset2dMutilClass):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.epoch_start = 0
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
    
    ### one_hot格式标签 ###
    def get_ann_info(self, idx):
        label_infos = self.data_infos[idx]['label_infos']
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
    
    ### 正常标签格式标签 + filter crop region ###
    def get_ann_info_eval(self, idx, tlr2d_crop_sizes):
        filename = self.data_infos[idx]['filename']
        if 'camera-71' in filename:
            tlr2d_crop_size = tlr2d_crop_sizes[0] # y1 y2 x1 x2
        elif 'camera-73' in filename:
            tlr2d_crop_size = tlr2d_crop_sizes[1] # y1 y2 x1 x2
        else:
            assert "区分不出图像是front image 还是 wide image"
            exit()
        
        label_infos = self.data_infos[idx]['label_infos']
        gt_bboxes = []
        gt_labels = []
        gt_colors = []
        gt_shapes = []
        gt_sub_flags = []

        for label_info in label_infos:
            ### 删除在roi边界的gt目标框
            bbox = label_info[:4] # x1 y1 x2 y2
            if bbox[0] < tlr2d_crop_size[2] or bbox[1] < tlr2d_crop_size[0] or bbox[2] > tlr2d_crop_size[3] or bbox[3] > tlr2d_crop_size[1]:
                continue
            gt_bboxes.append(label_info[:4])
            gt_labels.append(self.label_name_map[label_info[4]])

            gt_color_map = label_info[5][:self.index_num]
            gt_shape_map = label_info[6][:self.index_num]

            gt_subclass_colors = [0] * self.index_num
            gt_subclass_shapes = [0] * self.index_num
            gt_subclass_flags = [1] * self.index_num
    
            for index in range(self.index_num):
                if self.subclass_colors_name_map[gt_color_map[index]] == -1 or self.subclass_shapes_name_map[gt_shape_map[index]] == -1:
                    gt_subclass_flags[index] = 0
                    gt_subclass_colors[index] = -1
                    gt_subclass_shapes[index] = -1
                else:
                    gt_subclass_colors[index] = self.subclass_colors_name_map[gt_color_map[index]]
                    gt_subclass_shapes[index] = self.subclass_shapes_name_map[gt_shape_map[index]]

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
            gt_colors = np.zeros((0, self.index_num), dtype=np.float32)
            gt_shapes = np.zeros((0, self.index_num), dtype=np.float32)
            gt_sub_flags = np.zeros((0, self.index_num), dtype=np.float32)

        return dict(
            gt_bboxes = gt_bboxes,
            gt_labels = gt_labels,
            gt_colors = gt_colors,
            gt_shapes = gt_shapes,
            gt_sub_flags = gt_sub_flags
        )

    def evaluate(self, results, metrice2etlr=None, metrictlr2d=None, **kwargs):
        save_test_path = metrictlr2d['save_test_path']
        save_test_name = metrictlr2d['save_test_name']
        save_model_pred_result = metrictlr2d['save_model_pred_result']  
        scale_ranges = metrictlr2d['scale_ranges']
        tlr2d_crop_sizes = metrictlr2d['crop_sizes']

        if save_test_path: # 模型test时新建路径
            os.makedirs(save_test_path,exist_ok=True)
            savedStdout = sys.stdout  #保存标准输出流
            f = open( os.path.join(save_test_path, save_test_name),"a+")
            sys.stdout=f 

            Tlr2d_results = [result['tlr2d'][0] for result in results]
            Tlr2d_annotations = []
            for i in range(len(self)):
                annotations = self.get_ann_info_eval(i, tlr2d_crop_sizes)
                Tlr2d_annotation = dict()
                Tlr2d_annotation['bboxes'] = annotations['gt_bboxes'] # 3,4
                
                if len(Tlr2d_annotation['bboxes']) == 0:
                    Tlr2d_annotation['labels'] = np.zeros((0, 7), dtype=np.float32)
                else:
                    num = len(annotations['gt_labels'])
                    labels = annotations['gt_labels'].reshape(num, -1)
                    gt_colors = annotations['gt_colors'].reshape(num, -1)
                    gt_shapes = annotations['gt_shapes'].reshape(num, -1)
                    Tlr2d_annotation['labels'] = np.concatenate((labels, gt_shapes, gt_colors), axis=1)
                Tlr2d_annotations.append(Tlr2d_annotation)

            if save_model_pred_result: # 这个是test时保存模型推理结果
                os.makedirs(save_model_pred_result,exist_ok=True)                
                for i in range(len(self)):
                    result_jsons = {}
                    filname = os.path.basename(self.data_infos[i]['filename'])[:-4]
                    save_path_pred = os.path.join(save_model_pred_result, filname+'.json')
                    for j in range(len(Tlr2d_results[i])):
                        class_name = self.label_name[j]
                        result_jsons[class_name] = Tlr2d_results[i][j].tolist()
                    with open(save_path_pred, 'w') as f:
                        json.dump(result_jsons, f, indent=4)

            iou_thr = metrictlr2d['iou_thr']
            print_log(f'\n{"-" * 15}iou_thr: {iou_thr}{"-" * 15}')                
            mean_aps, map_eval_results = eval_map_e2etlr2d_v1(Tlr2d_results, Tlr2d_annotations, scale_ranges=scale_ranges, iou_thr=iou_thr, dataset=self.label_name, logger=None ,save_path=None)
            _ = eval_Tlr2d_Hozon_Attr(Tlr2d_results, Tlr2d_annotations, map_eval_results, scale_ranges=scale_ranges, dataset=self.label_name, logger=None ,save_path=None)            
            if save_test_path:
                sys.stdout = savedStdout
        
        # 记录训练过程
        if kwargs['train_records']:
            savedStdout = sys.stdout  
            f = open(kwargs['train_records'][0], "a+")
            sys.stdout=f
            print("The {}nd epoch评测结果:".format(self.epoch_start + kwargs['train_records'][1]))

            Tlr2d_results = [result['tlr2d'][0] for result in results]
            Tlr2d_annotations = []
            for i in range(len(self)):
                annotations = self.get_ann_info_eval(i, tlr2d_crop_sizes)
                Tlr2d_annotation = dict()
                Tlr2d_annotation['bboxes'] = annotations['gt_bboxes'] # 3,4
                
                if len(Tlr2d_annotation['bboxes']) == 0:
                    Tlr2d_annotation['labels'] = np.zeros((0, 7), dtype=np.float32)
                else:
                    num = len(annotations['gt_labels'])
                    labels = annotations['gt_labels'].reshape(num, -1)
                    gt_colors = annotations['gt_colors'].reshape(num, -1)
                    gt_shapes = annotations['gt_shapes'].reshape(num, -1)
                    Tlr2d_annotation['labels'] = np.concatenate((labels, gt_shapes, gt_colors), axis=1)
                Tlr2d_annotations.append(Tlr2d_annotation)

            if save_model_pred_result: 
                os.makedirs(save_model_pred_result,exist_ok=True)
                for i in range(len(self)):
                    result_jsons = {}
                    filname = os.path.basename(self.data_infos[i]['filename'])[:-4]
                    save_path_pred = os.path.join(save_model_pred_result, filname+'.json')
                    for j in range(len(Tlr2d_results[i])):
                        class_name = self.label_name[j]
                        result_jsons[class_name] = Tlr2d_results[i][j].tolist()
                    with open(save_path_pred, 'w') as f:
                        json.dump(result_jsons, f, indent=4)

            iou_thr = metrictlr2d['iou_thr']
            print_log(f'\n{"-" * 15}iou_thr: {iou_thr}{"-" * 15}')                
            mean_aps, map_eval_results = eval_map_e2etlr2d_v1(Tlr2d_results, Tlr2d_annotations, scale_ranges=scale_ranges, iou_thr=iou_thr, dataset=self.label_name, logger=None ,save_path=None)
            _ = eval_Tlr2d_Hozon_Attr(Tlr2d_results, Tlr2d_annotations, map_eval_results, scale_ranges=scale_ranges, dataset=self.label_name, logger=None ,save_path=None)
            self.epoch_start += kwargs['train_records'][1]
            if save_test_path:
                sys.stdout = savedStdout

        eval_results = OrderedDict()
        return eval_results

