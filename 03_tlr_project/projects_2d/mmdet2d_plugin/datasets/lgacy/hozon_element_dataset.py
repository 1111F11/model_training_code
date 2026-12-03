# Copyright (c) HozonAuto. All rights reserved.
import numpy as np
import mmcv
import torch
# import pyquaternion
from os import path as osp
from mmdet.datasets import DATASETS
from mmdet.datasets.pipelines import Compose
from mmdet.datasets.custom import CustomDataset
import json
from collections import OrderedDict

@DATASETS.register_module()
class HozonElementDataset(CustomDataset):
    def __init__(self,
                 ann_file,
                 pipeline=None,
                 classes=None,
                 data_root=None,
                 img_prefix='',
                 seg_prefix=None,
                 proposal_file=None,
                 test_mode=False,
                 task_flag=0
                ):
        self.ann_file = ann_file
        self.data_root = data_root
        self.img_prefix = img_prefix
        self.seg_prefix = seg_prefix
        self.test_mode = test_mode
        self.task_flag = task_flag
        self.proposal_file = proposal_file
        self.CLASSES = self.get_classes(classes)
        self.mode_name = 'val' if self.test_mode  else 'train'

        self.data_infos = self.load_annotations(self.data_root, self.ann_file)
        print('一共加载数据个数是：',len(self.data_infos))

        if self.proposal_file is not None:
            self.proposals = self.load_proposals(self.proposal_file)
        else:
            self.proposals = None

        if not test_mode:
            self._set_group_flag()

        self.pipeline = Compose(pipeline)
        self.cat2label = {cat: i for i, cat in enumerate(self.CLASSES)}
        print(f"Loaded: {len(self.data_infos)} files")

    def pre_pipeline(self, results):
        super().pre_pipeline(results)
        results['task_flag'] = self.task_flag
   
    def _set_group_flag(self):
        self.flag = np.ones(len(self), dtype=np.uint8) * self.task_flag

    def load_annotations(self,data_root,ann_file):
        data_infos = []
        lines = mmcv.list_from_file(ann_file)
        for i,txt_info in enumerate(lines):
            image_path = osp.join(data_root,  self.mode_name, 'images', txt_info +'.jpg')
            label_path = osp.join(data_root,  self.mode_name, 'annotations', txt_info +'.json')
            data_infos.append(dict(filename=image_path,jsonfile=label_path))
        return data_infos
    
    def get_ann_info(self, idx):
        raise NotImplementedError


    