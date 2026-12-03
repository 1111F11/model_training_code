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
import os

@DATASETS.register_module()
class hozonE2eTlrbasedatset(CustomDataset):
    def __init__(self,
                 ann_file,
                 image_file,
                 pipeline=None,
                 classes=None,
                 data_root=None,
                 data_mode = None,
                 img_prefix='',
                 seg_prefix=None,
                 proposal_file=None,
                 test_mode=False,
                 task_flag=0
                ):
        self.ann_file = ann_file
        self.image_file = image_file
        self.data_root = data_root
        self.img_prefix = img_prefix
        self.seg_prefix = seg_prefix
        self.test_mode = test_mode
        self.task_flag = task_flag
        self.proposal_file = proposal_file
        self.CLASSES = self.get_classes(classes)
        self.data_mode = data_mode

        self.data_infos = self.load_annotations()
        print('一共加载数据个数是：',len(self.data_infos))

        if self.proposal_file is not None:
            self.proposals = self.load_proposals(self.proposal_file)
        else:
            self.proposals = None

        if not test_mode:
            self._set_group_flag()
            
        self.pipeline = Compose(pipeline)
        print(f"Loaded: {len(self.data_infos)} files")

    def pre_pipeline(self, results):
        super().pre_pipeline(results)
        results['task_flag'] = self.task_flag
   
    def _set_group_flag(self):
        self.flag = np.ones(len(self), dtype=np.uint8) * self.task_flag

    def load_annotations(self,):
        data_infos = []
        with open(self.ann_file, 'r') as fjson:
             json_info = json.load(fjson)
             
        if self.data_mode == 'Single_view_mixed_train':
            for i,txt_info in enumerate(json_info):
                if txt_info['images_71'] != []:
                    image71_paths = []
                    for value in txt_info['images_71']:
                        image71_paths.append([os.path.join(self.image_file, value)])
                    data_infos.append(dict(seqimgs= image71_paths, seqimgsname = value, seqlabels=txt_info['labels_71']))
                else:
                    image73_paths = []
                    for value in txt_info['images_73']:
                        image73_paths.append([os.path.join(self.image_file, value)])
                    data_infos.append(dict(seqimgs=image73_paths, seqimgsname = value, seqlabels=txt_info['labels_73'] ))
                    
        elif self.data_mode == 'Single_view_71camera_train':
            for i,txt_info in enumerate(json_info):
                if txt_info['images_71'] != []:
                    image71_paths = []
                    for value in txt_info['images_71']:
                        image71_paths.append([os.path.join(self.image_file, value)])
                    data_infos.append(dict(seqimgs=image71_paths, seqimgsname = value, seqlabels=txt_info['labels_71'] ))
                    
        elif self.data_mode == 'Single_view_73camera_train':
            for i,txt_info in enumerate(json_info):
                if txt_info['images_73'] != []:
                    image73_paths = []
                    for value in txt_info['images_73']:
                        image73_paths.append([os.path.join(self.image_file, value)])
                    data_infos.append(dict(seqimgs=image73_paths, seqimgsname = value,seqlabels=txt_info['labels_73'] ))
                    
        elif self.data_mode == 'Two_view_train':
            for i,txt_info in enumerate(json_info):
                image7173_paths = []
                for value71, value73 in zip(txt_info['images_71'], txt_info['images_73']):
                    image7173_paths.append([os.path.join(self.image_file, value71), os.path.join(self.image_file, value73) ])
                data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = value71, seqlabels=txt_info['labels_71_73']))
        else:
            assert "没有找到数据训练模式"
        return data_infos
    
    def get_ann_info(self, idx):
        raise NotImplementedError

