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
import xml.etree.ElementTree as ET

class AnnotationTransform(object):

    """Transforms a VOC annotation into a Tensor of bbox coords and label index
    Initilized with a dictionary lookup of classnames to indexes

    Arguments:
        class_to_ind (dict, optional): dictionary lookup of classnames -> indexes
            (default: alphabetic indexing of VOC's 20 classes)
        keep_difficult (bool, optional): keep difficult instances or not
            (default: False)
        height (int): height
        width (int): width
    """

    def __init__(self, class_to_ind=None, keep_difficult=True):
        VOC_CLASSES = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12",
        "13", "14", "15", "16", "17", "18", "19", "20", '21',)
        self.class_to_ind = class_to_ind or dict(
            zip(VOC_CLASSES, range(len(VOC_CLASSES)))
        )
        self.keep_difficult = keep_difficult

    def __call__(self, target):
        """
        Arguments:
            target (annotation) : the target annotation to be made usable
                will be an ET.Element
        Returns:
            a list containing lists of bounding boxes  [bbox coords, class name]
        """
        res = np.empty((0, 5))
        for obj in target.iter("object"):
            difficult = obj.find("difficult")
            if difficult is not None:
                difficult = int(difficult.text) == 1
            else:
                difficult = False
            if not self.keep_difficult and difficult:
                continue
            name = obj.find("name").text.strip()
            bbox = obj.find("bndbox")

            pts = ["xmin", "ymin", "xmax", "ymax"]
            bndbox = []
            for i, pt in enumerate(pts):
                cur_pt = int(float(bbox.find(pt).text)) - 1
                # scale height or width
                # cur_pt = cur_pt / width if i % 2 == 0 else cur_pt / height
                bndbox.append(cur_pt)
            # print('name: ', name)
            label_idx = self.class_to_ind[name]
            bndbox.append(label_idx)
            res = np.vstack((res, bndbox))  # [xmin, ymin, xmax, ymax, label_ind]
            # img_id = target.find('filename').text[:-4]
        width = int(target.find("size").find("width").text)
        height = int(target.find("size").find("height").text)
        img_info = (height, width)
        return res, img_info


@DATASETS.register_module()
class hozonE2eTlrbasedatset2d(CustomDataset):
    def __init__(self,
                 pipeline=None,
                 classes=None,
                 data_root=None,
                 Tlr2d_train_data_name=None,
                 Tlr2d_test_data_name=None,
                 input_size=None,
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
        self.target_transform=AnnotationTransform()
        self.CLASSES = self.get_classes(classes)
        self.data_mode = data_mode
        self.input_size = input_size

        self.annotations_path = os.path.join(self.data_root, 'anno_infos.json')
        self.dataset_path = os.path.join(self.data_root, 'ImageSets', 'Main')
        self.images_path = os.path.join(self.data_root, 'JPEGImages')
        self.data_infos = self.load_annotations()

        if not test_mode:
            print("###########  'tlr2d train data output ########### ")
            model_name = 'tlr2d train data '
        else:
            print("###########  'tlr2d test data output ########### ")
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

    def load_annotations(self,):
        with open(self.annotations_path, 'r') as fjson:
            self.anno_json_infos = json.load(fjson)

        data_infos = []
        if not self.test_mode:
            train_data_txt_path = os.path.join(self.dataset_path, self.Tlr2d_train_data_name)
            with open(train_data_txt_path, 'r') as file:
                train_data_infos = [line.strip() for line in file.readlines()]
            for train_data_info in  train_data_infos:
                ann_info = self.anno_json_infos[train_data_info + '.xml']
                res = np.array(ann_info['res'])
                res = res.reshape(len(res), 5)
                img_info = ann_info['img_info']
                height, width = img_info
                r = min(self.input_size[1] / height, self.input_size[0] / width)
                res[:, :4] *= r
                resized_info = (int(height * r), int(width * r))
                image_path = os.path.join(self.images_path, train_data_info + '.jpg')
                data_infos.append({"filename": image_path, "label_infos": [res, img_info, resized_info]})
        else:
            test_data_txt_path = os.path.join(self.dataset_path, self.Tlr2d_test_data_name)
            with open(test_data_txt_path, 'r') as file:
                test_data_infos = [line.strip() for line in file.readlines()]
            for test_data_info in  test_data_infos:
                ann_info = self.anno_json_infos[test_data_info + '.xml']
                res = np.array(ann_info['res'])
                res = res.reshape(len(res), 5)
                img_info = ann_info['img_info']
                height, width = img_info
                r = min(self.input_size[1] / height, self.input_size[0] / width)
                res[:, :4] *= r
                resized_info = (int(height * r), int(width * r))
                image_path = os.path.join(self.images_path, test_data_info + '.jpg')
                data_infos.append({"filename": image_path, "label_infos": [res, img_info, resized_info]})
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
    
    