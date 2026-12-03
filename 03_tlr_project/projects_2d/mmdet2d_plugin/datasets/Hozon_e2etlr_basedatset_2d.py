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
class HozonE2eTlrDasedatset2d(CustomDataset):
    def __init__(self,
                 pipeline=None,
                 classes=None,
                 data_root=None,
                 Tlr2d_train_data_name=None,
                 Tlr2d_test_data_name=None,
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

    def analyze_data_info(self, train_data_info):
        json_path = os.path.join(self.data_root, train_data_info)
        with open(json_path, 'r') as file:
            label_infos = json.load(file)
            Tl_lights = label_infos['Traffic_light']
            image_h = label_infos['ImageHeight']
            image_w = label_infos['ImageWidth']
            keep_labels = []
            for value in Tl_lights:
                bbox = value["bbox"]
                category = value["category"] - 1 
                bbox[0] = max(bbox[0], 0)
                bbox[1] = max(bbox[1], 0)
                bbox[2] = min(bbox[2], image_w)
                bbox[3] = min(bbox[3], image_h)
                keep_labels.append([bbox[0], bbox[1], bbox[2], bbox[3], category])
        return keep_labels

    def load_annotations(self,):
        data_infos = []
        if not self.test_mode:
            train_data_json_path = os.path.join(self.data_root, self.Tlr2d_train_data_name)
            with open(train_data_json_path, 'r') as file:
                train_data_infos = json.load(file)
            for train_data_info in  train_data_infos:
                image_path = os.path.join(self.data_root, train_data_info).replace('black_label_json', 'black_image').replace('.json','.jpg')
                label_info = self.analyze_data_info(train_data_info)
                data_infos.append({"filename": image_path, "label_infos": label_info})
        else:
            val_data_json_path = os.path.join(self.data_root, self.Tlr2d_test_data_name)
            with open(val_data_json_path, 'r') as file:
                val_data_infos = json.load(file)
            for val_data_info in  val_data_infos:
                image_path = os.path.join(self.data_root, val_data_info).replace('black_label_json', 'black_image').replace('.json','.jpg')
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
    
    