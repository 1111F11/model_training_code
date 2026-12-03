# Copyright (c) HozonAuto. All rights reserved.
import numpy as np
from os import path as osp
from mmdet.datasets import DATASETS
from mmdet.datasets.pipelines import Compose
from mmdet.datasets.custom import CustomDataset
from collections import OrderedDict
import os
import xml.etree.ElementTree as ET
import json


@DATASETS.register_module()
class HozonE2eTlrDasedatset2dMutilClass(CustomDataset):
    def __init__(self,
                 pipeline=None,
                 classes=None,
                 data_root=None,
                 Tlr2d_train_data_name=None,
                 Tlr2d_test_data_name=None,
                 Tlr2d_train_data_name_list=None,
                 Tlr2d_test_data_name_list=None,
                 data_mode = None,
                 img_prefix='',
                 seg_prefix=None,
                 proposal_file=None,
                 test_mode=False,
                 task_flag=0
                ):
        self.data_root = data_root
        self.Tlr2d_train_data_name = Tlr2d_train_data_name
        self.Tlr2d_test_data_name = Tlr2d_test_data_name
        self.Tlr2d_train_data_name_list=Tlr2d_train_data_name_list
        self.Tlr2d_test_data_name_list=Tlr2d_test_data_name_list
        self.ann_file = None
        self.img_prefix = img_prefix
        self.seg_prefix = seg_prefix
        self.test_mode = test_mode
        self.task_flag = task_flag
        self.proposal_file = proposal_file
        self.CLASSES = self.get_classes(classes)

        self.data_infos = self.load_annotations()
        if not test_mode:
            print("###########  'tlr2d train data output ###########")
            model_name = 'tlr2d train data '
        else:
            print("###########  'tlr2d test data output ###########")
            model_name = 'tlr2d test data '
        print('{}一共加载数据个数是 :'.format(model_name),len(self.data_infos))

        if self.proposal_file is not None:
            self.proposals = self.load_proposals(self.proposal_file)
        else:
            self.proposals = None

        if not test_mode:
            self._set_group_flag()
            
        self.pipeline = Compose(pipeline)

    def pre_pipeline(self, results):
        super().pre_pipeline(results)
        results['task_flag'] = self.task_flag
        
    def __len__(self):
        """Total number of samples of data."""
        return len(self.data_infos)
 
    def _set_group_flag(self):
        self.flag = np.ones(len(self), dtype=np.uint8) * self.task_flag
    
    def analyze_bulbs(self, Bulbs_lists):
       # 1. 按照 Light_bbox[1] 从小到大排序
        sorted_bulbs = sorted(Bulbs_lists, key=lambda x: x[1])
        final_sorted_bulbs = []
        # 2. 对排序完的结果进行进一步处理
        current_group = []
        for bulb in sorted_bulbs:
            if not current_group:
                current_group.append(bulb)
            else:
                last_bulb = current_group[-1]
                # 计算相邻两个目标的 Light_bbox[1] 的距离
                if bulb[1] - last_bulb[1] < 10:
                    current_group.append(bulb)
                else:
                    # 如果距离大于等于 10，则对当前分组按照 Light_bbox[0] 从小到大排序，并加入到最终结果中
                    sorted_group = sorted(current_group, key=lambda x: x[0])
                    final_sorted_bulbs.extend(sorted_group)
                    current_group = [bulb]
        # 处理最后一个分组
        if current_group:
            sorted_group = sorted(current_group, key=lambda x: x[0])
            final_sorted_bulbs.extend(sorted_group)
        return final_sorted_bulbs

    def make_label_info(self, bulbs):
        color_map = ['empty', 'empty', 'empty', 'empty', 'empty']
        shape_map = ['empty', 'empty', 'empty', 'empty', 'empty']
        for index, bulb in enumerate(bulbs):
            if bulb[-1] == "Straight_left":
                shape_map[index] = "Turn_left"
            # 直行右转归为右转
            elif bulb[-1] == "Straight_right":
                shape_map[index] = "Turn_right"
            # 左转掉头归为掉头
            elif bulb[-1] == "Left_turn_around":
                shape_map[index] = "Turn_around"
            # 进度条归为圆饼
            elif bulb[-1] == "Progress_bar":
                shape_map[index] = "Circle"
            else:
                shape_map[index] = bulb[-1]
            color_map[index] = bulb[-2]
        return color_map, shape_map

    def analyze_data_info(self, train_data_info):
        json_path = os.path.join(self.data_root, train_data_info)
        with open(json_path, 'r') as file:
            label_infos = json.load(file)
            Tl_lights = label_infos['Traffic_light']
            image_h = label_infos['ImageHeight']
            image_w = label_infos['ImageWidth']
            keep_labels = []
            for Tl_light in Tl_lights:
                bbox = Tl_light["Tlset_bbox"]
                bbox[0] = max(bbox[0], 0)
                bbox[1] = max(bbox[1], 0)
                bbox[2] = min(bbox[2], image_w)
                bbox[3] = min(bbox[3], image_h)
                category = Tl_light["Tl_category"]
           
                Bulbs_lists = []
                for Bulb in Tl_light['Bulbs']:
                    Light_bbox = Bulb['Light_bbox']
                    Light_color = Bulb['Light_color']
                    Light_type = Bulb['Light_type']
                    ### The current version does not handle numbers ###
                    if Light_type == 'Countdown':
                        continue
                    if Light_bbox[0] <  bbox[0] or Light_bbox[1] <  bbox[1] or Light_bbox[2] > bbox[2] or Light_bbox[3] > bbox[3]:
                        continue
                    Bulbs_lists.append([Light_bbox[0], Light_bbox[1], Light_bbox[2], Light_bbox[3], Light_color, Light_type])
                sorted_bulbs = self.analyze_bulbs(Bulbs_lists)
                color_map, shape_map = self.make_label_info(sorted_bulbs)
                keep_labels.append([bbox[0], bbox[1], bbox[2], bbox[3], category, color_map, shape_map])
        return keep_labels

    def load_annotations(self,):
        data_infos = []
        if not self.test_mode:
            for value in self.Tlr2d_train_data_name_list:
                train_data_json_path = os.path.join(self.data_root, value)
                # train_data_json_path = os.path.join(self.data_root, self.Tlr2d_train_data_name)
                with open(train_data_json_path, 'r') as file:
                    train_data_infos = json.load(file)
                for train_data_info in  train_data_infos:
                    image_path = os.path.join(self.data_root, train_data_info).replace('black_label_json_new', 'black_image_new').replace('.json','.jpg')
                    label_info = self.analyze_data_info(train_data_info)
                    data_infos.append({"filename": image_path, "label_infos": label_info})
        else:
            for value in self.Tlr2d_test_data_name_list:
                val_data_json_path = os.path.join(self.data_root, value)
                # val_data_json_path = os.path.join(self.data_root, self.Tlr2d_test_data_name)
                with open(val_data_json_path, 'r') as file:
                    val_data_infos = json.load(file)
                for val_data_info in  val_data_infos:
                    image_path = os.path.join(self.data_root, val_data_info).replace('black_label_json_new', 'black_image_new').replace('.json','.jpg')
                    label_info = self.analyze_data_info(val_data_info)
                    data_infos.append({"filename": image_path, "label_infos": label_info})
        return data_infos

    def get_ann_info(self, idx):
        raise NotImplementedError
    
    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test_img(idx)
        while True:
            data = self.prepare_train_img(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            return data

    def prepare_train_img(self, idx):
        img_info = self.data_infos[idx]
        ann_info = self.get_ann_info(idx)
        results = dict(img_info=img_info, ann_info=ann_info)
        if self.proposals is not None:
            results['proposals'] = self.proposals[idx]
        self.pre_pipeline(results)
        return self.pipeline(results)

    def prepare_test_img(self, idx):
        img_info = self.data_infos[idx]
        results = dict(img_info=img_info)
        if self.proposals is not None:
            results['proposals'] = self.proposals[idx]
        self.pre_pipeline(results)
        return self.pipeline(results)
    
    