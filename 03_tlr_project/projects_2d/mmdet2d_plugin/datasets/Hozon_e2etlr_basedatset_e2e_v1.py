# Copyright (c) HozonAuto. All rights reserved.
import numpy as np
import mmcv
import torch
from os import path as osp
from mmdet.datasets import DATASETS
from mmdet.datasets.pipelines import Compose
from mmdet.datasets.custom import CustomDataset
import json
from collections import OrderedDict
import os
import math
import random


@DATASETS.register_module()
class HozonE2eTlrBasedatsetE2ev1(CustomDataset):
    def __init__(self,
                 ann_file,
                 pipeline=None,
                 classes=None,
                 data_root=None,
                 mutil_ann_files=None,
                 extract_frame_model = None,
                 img_prefix='',
                 seg_prefix=None,
                 proposal_file=None,
                 test_mode=False,
                 task_flag=0
                ):
        self.ann_file = ann_file
        self.data_root = data_root
        self.mutil_ann_files = mutil_ann_files
        self.img_prefix = img_prefix
        self.seg_prefix = seg_prefix
        self.test_mode = test_mode
        self.task_flag = task_flag
        self.proposal_file = proposal_file
        self.CLASSES = self.get_classes(classes)
        self.extract_frame_model = extract_frame_model
        self.turn_around_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ta_empty' : 3, 'ignore' : -1}
        self.left_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'lf_empty' : 3, 'ignore' : -1}
        self.straight_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'st_empty' : 3, 'ignore' : -1}
        self.right_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ri_inside_empty' : 3, 'ri_empty' : 4, 'ignore' : -1}

        self.turn_around_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ta_empty', -1 : 'ignore'}
        self.left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'lf_empty', -1 : 'ignore'}
        self.straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'st_empty', -1 : 'ignore'}
        self.right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ri_inside_empty',  4:'ri_empty', -1 : 'ignore'}
        self.sequence_num = 0
        
        if self.extract_frame_model[-1] == True:
            self.balance_falg = True
        else:
            self.balance_falg = False

        if not test_mode:
            print("###########  'e2etlr train data output ########### \n")
            model_name = 'e2etlr train data '
        else:
            print("###########  'e2etlr test data output ########### \n")
            model_name = 'e2etlr test data '
        
        # self.sequence_lists = self.extract_frame_annotations()
        self.data_infos = self.load_annotations()
        print('{}一共加载数据个数是 :'.format(model_name),len(self.data_infos))
        print("{} sequence_num is : ".format(model_name), self.sequence_num)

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

    def statistic_data_num(self, data_infos):
        green_num = []
        yellow_num = []
        red_num = []
        empty = []
        unempty = []
        right_num = []
        right_empty_num = []
        for data_info in data_infos:
            seqlabels = data_info['seqlabels']
            if seqlabels[0] == 1:
                empty.append(data_info)
                continue
            else:
                unempty.append(data_info)
                if 0 in seqlabels[1:]:
                    green_num.append(data_info)
                if 1 in seqlabels[1:]:
                    yellow_num.append(data_info)
                if 2 in seqlabels[1:]:
                    red_num.append(data_info)
                if seqlabels[-1] != -1 and seqlabels[-1] != 3:
                    right_num.append(data_info)
                if seqlabels[-1] == 3:
                    right_empty_num.append(data_info)
        print("e2etlr data statistic : ")
        print("green_num : ", len(green_num))    
        print("yellow_num : ", len(yellow_num))
        print("red_num : ", len(red_num))
        print("right_num : ", len(right_num))
        print("right_empty_num : ", len(right_empty_num))
        print("unempty : ", len(unempty))
        print("empty : ", len(empty))
        return [green_num, yellow_num, red_num, right_num, right_empty_num, unempty, empty]
    
    def choice_balance_data(self, type_data_infos):
        sorted_combined_lists = sorted(type_data_infos[:4], key=lambda x: len(x))
        sorted_list_small, sorted_list_middle, sorted_list_large, sorted_list_max = sorted_combined_lists
        small_num = len(sorted_list_small)
        middle_num = len(sorted_list_middle)
        large_num = len(sorted_list_large)
        max_num = len(sorted_list_max)
        keep_small_data_infos = []
        keep_middle_data_infos = []
        keep_large_data_infos = []
        keep_max_data_infos = []
        keep_data_infos = []
        for index in range(max_num):
            keep_max_data_infos.append(sorted_list_max[index])
            # 处理 small_num 为零的情况
            if small_num > 0:
                if index < small_num and sorted_list_small[index] not in keep_small_data_infos:
                    keep_small_data_infos.append(sorted_list_small[index])
                else:
                    random_number = random.randint(0, small_num - 1)
                    keep_small_data_infos.append(sorted_list_small[random_number])

            if index < middle_num and sorted_list_middle[index] not in keep_middle_data_infos:
                keep_middle_data_infos.append(sorted_list_middle[index])
            else:
                random_number = random.randint(0, middle_num - 1)
                keep_middle_data_infos.append(sorted_list_middle[random_number])

            if index < large_num and sorted_list_large[index] not in keep_large_data_infos:
                keep_large_data_infos.append(sorted_list_large[index])
            else:
                random_number = random.randint(0, large_num - 1)
                keep_large_data_infos.append(sorted_list_large[random_number])
        keep_data_infos.extend(keep_max_data_infos)
        keep_data_infos.extend(keep_small_data_infos)
        keep_data_infos.extend(keep_middle_data_infos)
        keep_data_infos.extend(keep_large_data_infos)
        keep_data_infos.extend(type_data_infos[-1])
        return keep_data_infos

    def load_annotations(self):
        data_infos = []
        for ann_value in self.mutil_ann_files:
            ann_path = os.path.join(self.data_root, ann_value)
            with open(ann_path, 'r') as fjson:
                json_infos = json.load(fjson)
            if not self.test_mode:
                data_paths = json_infos['train_mdoel']
            else:
                data_paths = json_infos['eval_mdoel']
            for data_path in data_paths:
                sequence_lists = self.extract_frame_annotations(os.path.join(self.data_root, data_path[0], data_path[1]))
                data_info = self.load_single_json_annotations(sequence_lists, os.path.join(self.data_root, data_path[0]))
                data_infos.extend(data_info)
        
        if self.balance_falg and not self.test_mode:
            type_data_infos = self.statistic_data_num(data_infos)
            data_infos = self.choice_balance_data(type_data_infos)
        return data_infos
     
    def extract_frame_annotations(self, ann_file):
        with open(ann_file, 'r') as fjson:
            json_infos = json.load(fjson)
        if self.extract_frame_model[0] == "continuous_frame_extraction":
            sequence_lists = self.continuous_frame_extraction(json_infos)
        if self.extract_frame_model[0] == "m_second_frame_extraction":
            sequence_lists = self.m_second_frame_extraction(json_infos)
        if self.extract_frame_model[0] == "interval_continuous_frame_extraction":
            sequence_lists = self.interval_continuous_frame_extraction(json_infos)
        if self.extract_frame_model[0] == "interval_continuous_frame_extraction_v1":
            sequence_lists = self.interval_continuous_frame_extraction_v1(json_infos)
        return sequence_lists

    def interval_continuous_frame_extraction(self, json_infos):
        step_frame = self.extract_frame_model[1]
        sequence_lists = []
        for json_index, json_info in enumerate(json_infos):
            self.sequence_num += 1
            json_values = list(json_info.items())[0][1]
            seqlabels = json_info['label_info']
            
            ### acquire distance info ###
            if seqlabels == "empty":
                    range_valid = 1990
            elif seqlabels == "exist":
                range_valid = 200
            elif 'avg_distance' in json_info:
                range_valid = json_info['avg_distance']
            elif "single_frame_2d_result" not in json_info:
                range_valid = -1
            elif json_info['single_frame_2d_result'] == 'fuzzy':
                range_valid = -1
            elif json_info['single_frame_2d_result'] == 'None':
                range_valid = -1
            else:
                single_frame_2d_results = json_info['single_frame_2d_result']
                result_dict = ast.literal_eval(single_frame_2d_results)
                result_71_2d = result_dict['2d_71_result']
                result_73_2d = result_dict['2d_73_result']
                result_all_2d = []
                result_all_2d.extend(result_71_2d)
                result_all_2d.extend(result_73_2d)
                result_all_2d = np.array(result_all_2d)
                if len(result_all_2d) == 0:
                    range_valid = -1
                else:
                    result_all_x = np.sort(result_all_2d[:,6])
                    mask = (result_all_x >= 4) & (result_all_x <= 1998)
                    filtered_all_x = result_all_x[mask]
                    if len(filtered_all_x) == 0:
                        range_valid = -1
                    else:
                        range_valid = filtered_all_x[0]

            same_sequence_num = len(json_values)
            start_index = 0
            same_sequncen_imgs = []
            while start_index < same_sequence_num:
                same_sequncen_imgs.append(json_values[start_index])
                if len(same_sequncen_imgs) == step_frame:
                    sequence_all_data = dict(seqimgs=same_sequncen_imgs, seqlabels=seqlabels, range_valid=range_valid)
                    same_sequncen_imgs = []
                    sequence_lists.append(sequence_all_data)
                start_index += 1
            if len(same_sequncen_imgs) < step_frame and len(same_sequncen_imgs) > 7:
                last_value = same_sequncen_imgs[-1]
                padding_count = step_frame - len(same_sequncen_imgs)
                same_sequncen_imgs.extend([last_value] * padding_count)
                sequence_all_data = dict(seqimgs=same_sequncen_imgs, seqlabels=seqlabels, range_valid=range_valid)
                sequence_lists.append(sequence_all_data)         
        return sequence_lists

    def interval_continuous_frame_extraction_v1(self, json_infos):
        step_frame = self.extract_frame_model[1]
        sequence_lists = []
        for json_index, json_info in enumerate(json_infos):
            self.sequence_num += 1
            json_values = list(json_info.items())[0][1]
            seqlabels = json_info['label_info']
            same_sequence_num = len(json_values)
            start_index = 0
            same_sequncen_imgs = []
            while start_index < same_sequence_num:
                same_sequncen_imgs.append(json_values[start_index])
                if len(same_sequncen_imgs) == step_frame:
                    first_ms_time = float(same_sequncen_imgs[0]['json_name'].rsplit('.')[0] + same_sequncen_imgs[0]['json_name'].rsplit('.')[1][:3] +"." + same_sequncen_imgs[0]['json_name'].rsplit('.')[1][3:])
                    last_ms_time = float(same_sequncen_imgs[-1]['json_name'].rsplit('.')[0] + same_sequncen_imgs[-1]['json_name'].rsplit('.')[1][:3] +"." + same_sequncen_imgs[-1]['json_name'].rsplit('.')[1][3:])
                    if abs(last_ms_time - first_ms_time) > self.extract_frame_model[2]:
                        same_sequncen_imgs = []
                    else:
                        sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
                        same_sequncen_imgs = []
                        sequence_lists.append(sequence_all_data)
                start_index += 1
            if len(same_sequncen_imgs) == step_frame:
                sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
                sequence_lists.append(sequence_all_data)
        return sequence_lists
        
    def continuous_frame_extraction(self, json_infos):
        step_frame = self.extract_frame_model[1]
        sequence_lists = []
        for json_index, json_info in enumerate(json_infos):
            sequence_num = len(json_info['sequence_info'])
            sequncen_imgs = []
            if sequence_num < step_frame:
                break
            for sequence_index, img_info in enumerate(json_info['sequence_info'][:sequence_num - step_frame +1]):
                for img_index in range(step_frame):
                    sequncen_imgs.append(json_info['sequence_info'][sequence_index +  img_index])
                sequence_all_data = dict(seqimgs = sequncen_imgs, seqlabels = json_info['labels'])
                sequence_lists.append(sequence_all_data)
                sequncen_imgs = []    
        return sequence_lists
        
    def m_second_frame_extraction(self,json_infos):
        step_frame = self.extract_frame_model[1]
        time_interval_threshold = self.extract_frame_model[2]
        sequence_lists = []
        for json_index, json_info in enumerate(json_infos):
            json_values = list(json_info.items())[0][1]
            seqlabels = json_info['label_info']
            same_sequence_num = len(json_values)
            same_sequncen_imgs = []
            if same_sequence_num < step_frame:
                break
            for same_sequence_index, img_info in enumerate(json_values[:same_sequence_num - step_frame +1]):
                temp_same_sequence_lists = []
                temp_same_index = same_sequence_index
                last_ms = 0
                while temp_same_index < same_sequence_num:
                    temp_sequence_info = json_values[temp_same_index]
                    file_name = temp_sequence_info['json_name']
                    current_ms_time = float(file_name.rsplit('.')[0] + file_name.rsplit('.')[1][:3] +"." +file_name.rsplit('.')[1][3:])
                    if last_ms == 0:
                        temp_same_sequence_lists.append(temp_sequence_info)
                        last_ms = current_ms_time
                    else:
                        if abs(current_ms_time - last_ms) < time_interval_threshold:
                            temp_same_sequence_lists.append(temp_sequence_info)
                        else:
                            frame_num = len(temp_same_sequence_lists)
                            if frame_num >= step_frame:
                                step_num = math.floor(frame_num / step_frame)
                                for temp_img in temp_same_sequence_lists[::step_num][:step_frame]:
                                    same_sequncen_imgs.append(temp_img)
                            else:
                                same_sequncen_imgs = temp_same_sequence_lists

                            temp_same_sequence_lists = []
                            break
                    temp_same_index += 1

                frame_num = len(temp_same_sequence_lists)
                if frame_num >= step_frame:
                    step_num = math.floor(frame_num / step_frame)
                    for temp_img in temp_same_sequence_lists[::step_num][:step_frame]:
                        same_sequncen_imgs.append(temp_img)
                
                if len(same_sequncen_imgs) != step_frame:
                    same_sequncen_imgs = []
                    continue
                    
                sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
                sequence_lists.append(sequence_all_data)
                same_sequncen_imgs = []
        return sequence_lists

    def load_single_json_annotations(self, sequence_lists, data_root):
        data_infos = []
        for sequence_list in sequence_lists:
            image7173_paths = []
            seqimgsname = sequence_list['seqimgs'][0]['json_name']
            seqlabelnames = sequence_list['seqlabels']
            range_valid = sequence_list['range_valid']

            if seqlabelnames == "empty":
                seqlabel_loadscene = 1
                seqlabel_light = [3, 3, 3, 4]
                # seqlabel_light = [-1, -1, -1]
            elif seqlabelnames == "exist":
                seqlabel_loadscene = 0
                seqlabel_light = [-1, -1, -1, -1]
            else:
                seqlabel_loadscene = 0
                turn_around_label = self.turn_around_name2num[seqlabelnames[0]]
                if turn_around_label == -1:
                    turn_around_label = 3

                left_label = self.left_name2num[seqlabelnames[1]]
                if left_label == -1:
                    left_label = 3

                straight_label = self.straight_name2num[seqlabelnames[2]]
                if straight_label == -1:
                    straight_label = 3
                
                right_label = self.right_name2num[seqlabelnames[3]]
                if right_label == -1:
                    right_label = 3
            
                seqlabel_light = [turn_around_label, left_label, straight_label, right_label]   # example [0,2,2,3]

            for image_info in sequence_list['seqimgs']:
                json_name = image_info['json_name']
                image_71_name = image_info['image_71']
                image_73_name = image_info['image_73']
                image7173_paths.append([os.path.join(data_root, 'camera-71', image_71_name), os.path.join(data_root, 'camera-73', image_73_name)])
            data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]], range_valid=range_valid))
            # data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2]]))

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