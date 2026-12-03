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
from ..core.evalution import eval_map_HonZon, eval_Tsr_Hozon
from .hozon_tsr_pole_dataset import HozonTsrPoletDataset
from .utils import  del_all
import sys
@DATASETS.register_module()
class HozonTsrDatasetv1(HozonTsrPoletDataset):
    CLASSES = ('Other','Proh_direction','Proh_object','Limit_speed', 'Remove_limit_speed')
    CLASSES_Proh_direction = ('Turn_around', 'Straigh', 'Overtaking', 'Right_turn', 'Left_turn', 'Straight_right_turn', 'Left_right_turn', 'Straight_leftturn', 'NoProh_dir')
    CLASSES_Proh_object = ('Entry','Passage','Parking', 'NoProh_obj')
    CLASSES_Limit_speed = ['Ls_5','Ls_10','Ls_15','Ls_20','Ls_30','Ls_35','Ls_40','Ls_50','Ls_60','Ls_70','Ls_80','Ls_90','Ls_100','Ls_110','Ls_120', 'NoProh_ls']
    Speed_reflection = {
               #  0  1  2  3  4  5  6  7  8  9  00 11 
        'Ls_5':  [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        'Ls_10': [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        'Ls_15': [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        'Ls_20': [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        'Ls_30': [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        'Ls_35': [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0],
        'Ls_40': [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        'Ls_50': [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        'Ls_60': [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        'Ls_70': [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],        
        'Ls_80': [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        'Ls_90': [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        'Ls_100':[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        'Ls_110':[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        'Ls_120':[1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        'NoProh_ls':[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    }
    
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.Proh_direction = 9 
        self.Proh_object = 4 
        self.Limit_speed = 12
        # self.Road = 3
        
    def get_ann_info(self, idx):
        jsonfile = self.data_infos[idx]['jsonfile']
        gt_bboxes = []
        gt_labels = [] 
        gt_proh_directions  = []
        gt_proh_objects = []
        gt_limit_speeds = []
        # gt_roads = []
        gt_attr_flags = []
        gt_bboxes_ignore = []

        with open(jsonfile, 'r') as fjson:
            json_cnt = json.load(fjson)
            image_width = json_cnt['ImageWidth']
            image_height = json_cnt['ImageHeight']

            # loading cricle info
            Traffic_signs = json_cnt['Traffic_sign']
            if len(Traffic_signs) != 0:
                for i,Traffic_sign in enumerate(Traffic_signs):
                    x1,y1,x2,y2 = Traffic_sign['Bbox']
                    bbox = [x1,y1,x2,y2]
                    gt_bboxes.append(bbox)
                    gt_labels.append(Traffic_sign["Category_id"])
                    if Traffic_sign["Category_id"] == 0 or Traffic_sign["Category_id"] == 4:
                        gt_attr_flags.append(0)
                    else:
                        gt_attr_flags.append(1)
                    gt_proh_directions.append(Traffic_sign["Text_proh_direction"])
                    gt_proh_objects.append(Traffic_sign["Text_proh_object"])
                    limit_name = self.CLASSES_Limit_speed[Traffic_sign["Text_limit_speed"]]
                    limit_encode = self.Speed_reflection[limit_name]
                    gt_limit_speeds.append(limit_encode)
                    # gt_roads.append(Traffic_sign["Road"])
            
        if gt_bboxes_ignore:
            gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
        else:
            gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)
        
        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.float32)
            gt_proh_directions = np.array(gt_proh_directions, dtype=np.float32)
            gt_proh_objects = np.array(gt_proh_objects, dtype=np.float32)
            gt_limit_speeds = np.array(gt_limit_speeds, dtype=np.float32)
            # gt_roads = np.array(gt_roads, dtype=np.float32)
            gt_attr_flags = np.array(gt_attr_flags, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.zeros((0, 5), dtype=np.float32)
            gt_proh_directions = np.zeros((0, self.Proh_direction), dtype=np.float32)
            gt_proh_objects = np.zeros((0, self.Proh_object), dtype=np.float32)
            gt_limit_speeds = np.zeros((0, self.Limit_speed), dtype=np.float32)
            # gt_roads = np.zeros((0, self.Road), dtype=np.float32)
            gt_attr_flags = np.zeros((0, 1), dtype=np.float32)

        return dict(
            bboxes = gt_bboxes,
            labels = gt_labels,
            proh_directions = gt_proh_directions,
            proh_objects = gt_proh_objects,
            limit_speeds = gt_limit_speeds,
            attr_flags = gt_attr_flags,
            # roads = gt_roads,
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
            if os.path.exists(save_path):
                del_all(save_path)
            os.makedirs(save_path,exist_ok=True)
            savedStdout = sys.stdout  #保存标准输出流
            f = open( os.path.join(save_path,save_eval_name),"a+")
            sys.stdout=f        
            
        allowed_metrics = ['mAP']
        if metric not in allowed_metrics:
            raise KeyError(f'metric {metric} is not supported')
    
        Tsr_results = [result['Tsr'][0] for result in results]
        Tsr_annotations = []
        for i in range(len(self)):
            annotations = self.get_ann_info(i)
            Tsr_annotation = dict()
            Tsr_annotation['bboxes'] = annotations['bboxes'] # 3,4
            Tsr_annotation['bboxes_ignore'] = annotations['bboxes_ignore']
            
            if len(Tsr_annotation['bboxes']) == 0:
                Tsr_annotation['labels'] = np.zeros((0, 4), dtype=np.float32)
            else:
                labels = annotations['labels'].reshape(-1, 1)
                proh_directions = annotations['proh_directions'].reshape(-1, 1)
                proh_objects = annotations['proh_objects'].reshape(-1, 1)
                limit_speeds = annotations['limit_speeds'].reshape(-1, 1)
                Tsr_annotation['labels'] = np.concatenate((labels, proh_directions,proh_objects,limit_speeds), axis=1)
            Tsr_annotations.append(Tsr_annotation)
        
        if save_json:
            json_save_path = os.path.join(save_path,'json_file')
            if os.path.exists(json_save_path):
                    del_all(json_save_path)
            os.makedirs(json_save_path,exist_ok=True)
            for i in range(len(self)):
                result_jsons = {}
                filname = os.path.basename(self.data_infos[i]['filename'])[:-4]
                save_path_pred = os.path.join(json_save_path,filname+'.json')
                for j in range(len(Tsr_results[i])):
                    class_name = self.CLASSES[j]
                    result_jsons[class_name] = Tsr_results[i][j].tolist()
                    
                with open(save_path_pred, 'w') as f:
                    json.dump(result_jsons, f, indent=4)
        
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
                mean_ap, map_eval_results = eval_map_HonZon(Tsr_results, Tsr_annotations, scale_ranges=scale_ranges, iou_thr=iou_thr, dataset=self.CLASSES, logger=logger ,save_path=save_path)
                if isinstance(mean_ap, list):
                    eval_results[f'AP{int(iou_thr*100):02d}'] = round(mean_ap[-1], 3)
                    mean_aps.append(mean_ap[-1])
                else:
                    eval_results[f'AP{int(iou_thr*100):02d}'] = round(mean_ap, 3)
                    mean_aps.append(mean_ap)
                
                Tsr_eval_results = eval_Tsr_Hozon(Tsr_results, Tsr_annotations, map_eval_results, iou_thr, scale_ranges=scale_ranges, dataset=self.CLASSES, logger=logger,save_path=save_path)
                # eval_results[f'Attrs_Error{int(iou_thr*100):02d}'] = vru_attrs_eval_results
            eval_results['mAP'] = sum(mean_aps) / len(mean_aps)
        else:
            raise NotImplementedErrorp
        if save_path:
            print(eval_results)
            sys.stdout = savedStdout  #恢复标准输出流
        print(eval_results)

        return eval_results

