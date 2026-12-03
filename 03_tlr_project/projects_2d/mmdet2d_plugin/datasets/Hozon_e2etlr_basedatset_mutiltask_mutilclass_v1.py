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
from tqdm import tqdm
import os
import math
import random
import time
import xml.etree.ElementTree as ET

class TrainingInterrupted(Exception):
    """Exception raised when training needs to be interrupted."""
    pass

class HozonE2eTlrDasedatset2dMutilClass(object):
    def __init__(self, tlr2d_info=None):
        self.data_root = tlr2d_info['data_root']
        self.Tlr2d_train_data_name = tlr2d_info['Tlr2d_train_data_name']
        self.Tlr2d_test_data_name = tlr2d_info['Tlr2d_test_data_name']
        self.Tlr2d_train_data_name_list=tlr2d_info['Tlr2d_train_data_name_list']
        self.Tlr2d_test_data_name_list=tlr2d_info['Tlr2d_test_data_name_list']
        self.task_flag = tlr2d_info['task_flag']
        self.test_mode = tlr2d_info['test_mode']
        self.Tlr2d_train_sequence_num = tlr2d_info['Tlr2d_train_sequence_num']
        self.data_infos = self.load_annotations()
    
    def combine_sequence(self,data_infos):
        num = len(data_infos)
        tlr2d_data_infos = data_infos + data_infos[:self.Tlr2d_train_sequence_num - num%self.Tlr2d_train_sequence_num]
        tlr2d_group_data_infos = [tlr2d_data_infos[i:i + self.Tlr2d_train_sequence_num] for i in range(0, len(tlr2d_data_infos), self.Tlr2d_train_sequence_num)]
        return tlr2d_group_data_infos
    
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
                if bulb[1] - last_bulb[1] < 15:
                    current_group.append(bulb)
                else:
                    # 如果距离大于等于 15，则对当前分组按照 Light_bbox[0] 从小到大排序，并加入到最终结果中
                    sorted_group = sorted(current_group, key=lambda x: x[0])
                    final_sorted_bulbs.extend(sorted_group)
                    current_group = [bulb]
        # 处理最后一个分组
        if current_group:
            sorted_group = sorted(current_group, key=lambda x: x[0])
            final_sorted_bulbs.extend(sorted_group)
        return final_sorted_bulbs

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

    def load_annotations(self,):
        data_infos = []
        if not self.test_mode:
            for value in self.Tlr2d_train_data_name_list:
                train_data_json_path = os.path.join(self.data_root, value)
                with open(train_data_json_path, 'r') as file:
                    train_data_infos = json.load(file)
                for train_data_info in  train_data_infos:
                    image_path = os.path.join(self.data_root, train_data_info).replace('black_label_json_new', 'black_image_new').replace('.json','.jpg')
                    label_info = self.analyze_data_info(train_data_info)
                    data_infos.append({"filename": image_path, "label_infos": label_info})   # 每个图上的多个红绿灯框
            data_infos = self.combine_sequence(data_infos)
        else:
            for value in self.Tlr2d_test_data_name_list:
                val_data_json_path = os.path.join(self.data_root, value)
                with open(val_data_json_path, 'r') as file:
                    val_data_infos = json.load(file)
                for val_data_info in  val_data_infos:
                    image_path = os.path.join(self.data_root, val_data_info).replace('black_label_json_new', 'black_image_new').replace('.json','.jpg')
                    label_info = self.analyze_data_info(val_data_info)
                    data_infos.append({"filename": image_path, "label_infos": label_info})
        return data_infos

class HozonE2eTlrBasedatsetE2e(object):
    def __init__(self, e2etlr_info=None):
        self.ann_file = e2etlr_info['ann_file']
        self.mutil_ann_files = e2etlr_info['mutil_ann_files']
        self.data_root = e2etlr_info['data_root']
        self.test_mode = e2etlr_info['test_mode']
        self.extract_frame_model = e2etlr_info['extract_frame_model']
        self.exist_choice_balance_json = e2etlr_info['exist_choice_balance_json']
        self.sequence_num = 0

        self.turn_around_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ta_empty' : 3, 'ignore' : -1}
        self.left_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'lf_empty' : 3, 'ignore' : -1}
        self.straight_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'st_empty' : 3, 'ignore' : -1}
        self.right_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ri_inside_empty' : 3, 'ri_empty' : 4, 'ignore' : -1}

        self.turn_around_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ta_empty', -1 : 'ignore'}
        self.left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'lf_empty', -1 : 'ignore'}
        self.straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'st_empty', -1 : 'ignore'}
        self.right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ri_inside_empty',  4:'ri_empty', -1 : 'ignore'}

        if self.extract_frame_model[-1] == True:
            self.balance_falg = True
        else:
            self.balance_falg = False
        self.data_infos = self.load_annotations()
        
    def load_annotations(self):
        if self.exist_choice_balance_json:
            print("====load balance data====")
            data_infos = []
            count = 0
            start = time.time()
            for ann_value in tqdm(self.mutil_ann_files):
                ann_path = os.path.join(self.data_root, ann_value)
                with open(ann_path, 'r') as fjson:
                    json_infos = json.load(fjson)
                if not self.test_mode:
                    data_paths = json_infos['train_mdoel']
                else:
                    data_paths = json_infos['eval_mdoel']
                
                for data_path in data_paths:
                    balance_data_path = os.path.join(self.data_root, data_path[0], data_path[1].replace('.json', '_balance_v2.json'))
                    try:
                        with open(balance_data_path, 'r') as file:
                            data_info = json.load(file)
                            for data_info_line in data_info:
                                seqimgs = data_info_line['seqimgs']
                                seqimgs_new = []
                                for seqimg in seqimgs:
                                    seqimg = [os.path.join(self.data_root, seqimg_sub) for seqimg_sub in seqimg]
                                    seqimgs_new.append(seqimg)
                                data_info_line['seqimgs'] = seqimgs_new
                            data_infos.extend(data_info)
                    except:
                        # print(balance_data_path)
                        count +=1
            end = time.time()
            print('loading data time is {}'.format(end -start))
            print('num of unbalance_data_path is {}, data num is {}'.format(count, len(data_infos)))
            return data_infos
        else:
            print("====begin save_choice_balance_json====")
            data_infos = []
            for ann_value in self.mutil_ann_files:
                ann_path = os.path.join(self.data_root, ann_value)
                with open(ann_path, 'r') as fjson:
                    json_infos = json.load(fjson)
                # with open(self.ann_file, 'r') as fjson:
                #     json_infos = json.load(fjson)
                if not self.test_mode:
                    data_paths = json_infos['train_mdoel']
                else:
                    data_paths = json_infos['eval_mdoel']
                for data_path in data_paths:
                    sequence_lists = self.extract_frame_annotations(os.path.join(self.data_root, data_path[0], data_path[1]))
                    # data_info = self.load_single_json_annotations(sequence_lists, os.path.join(self.data_root, data_path[0]))
                    data_info = self.load_single_json_annotations(sequence_lists, data_path[0])
                    data_infos.extend(data_info)
            if self.balance_falg and not self.test_mode:
                print("No_choice_balance_data_num is:", len(data_infos))
                type_data_infos_light_color, type_data_infos_light_others = self.statistic_data_num_light_color(data_infos)
                # data_infos = self.choice_balance_data(type_data_infos_light_color, 5, -1)
                data_infos_light_color = self.choice_balance_data(type_data_infos_light_color, 3, -1)
                print("Num of choice balance data from Color is:", len(data_infos_light_color) + len(type_data_infos_light_others[0]) + len(type_data_infos_light_others[1]))
                type_data_infos_light_shape = self.statistic_data_num_light_shape(data_infos)
                data_infos = self.choice_balance_data(type_data_infos_light_shape, 5, -2)
                print("Num of choice balance data from Shape is:", len(data_infos))
                data_infos.extend(data_infos_light_color)
                for type_data_infos_light_other in type_data_infos_light_others:
                    data_infos.extend(type_data_infos_light_other)
                print("Choice_balance_data_num is:", len(data_infos))
            # Save_choice_balance_json
            choice_balance_json_paths = {}
            for index, data_info in enumerate(data_infos):
                json_path = data_info['ann_file'].replace('.json', '_balance_v2.json')
                if json_path not in choice_balance_json_paths:
                    choice_balance_json_paths[json_path] = []
                choice_balance_json_paths[json_path].append(data_info)
            total_num = 0
            for json_path, data_infos in choice_balance_json_paths.items():
                for index in range(len(data_infos)):
                    try:
                        data_infos[index].pop('ann_file')
                        data_infos[index].pop('light_shape')
                        data_infos[index].pop('lamp_black')
                        data_infos[index].pop('yellow_flicker_light')
                    except:
                        continue
                total_num += len(data_infos)
                with open(json_path, 'w') as file:
                    file.write(json.dumps(data_infos))
            print("Choice_balance_data_num is:",total_num)
            raise TrainingInterrupted("Save_choice_balance_json is Done.")
    
    def load_annotations_v0(self):
        data_infos = []
        for ann_value in self.mutil_ann_files:
            ann_path = os.path.join(self.data_root, ann_value)
            with open(ann_path, 'r') as fjson:
                json_infos = json.load(fjson)
            # with open(self.ann_file, 'r') as fjson:
            #     json_infos = json.load(fjson)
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
            
        
    # def load_annotations(self):
    #     data_infos = []
    #     with open(self.ann_file, 'r') as fjson:
    #         json_infos = json.load(fjson)
    #     if not self.test_mode:
    #         data_paths = json_infos['train_mdoel']
    #     else:
    #         data_paths = json_infos['eval_mdoel']
    #     for data_path in data_paths:
    #         sequence_lists = self.extract_frame_annotations(os.path.join(self.data_root, data_path[0], data_path[1]))
    #         data_info = self.load_single_json_annotations(sequence_lists, os.path.join(self.data_root, data_path[0]))
    #         data_infos.extend(data_info)
    #     if self.balance_falg and not self.test_mode:
    #         type_data_infos = self.statistic_data_num(data_infos)
    #         data_infos = self.choice_balance_data(type_data_infos)
    #     return data_infos

    def choice_balance_data_v0(self, type_data_infos):
        sorted_combined_lists = sorted(type_data_infos, key=lambda x: len(x))[:5]
        sorted_combined_lists_max = sorted(type_data_infos, key=lambda x: len(x))[-1]
        sorted_list_least, sorted_list_small, sorted_list_middle, sorted_list_large, sorted_list_max = sorted_combined_lists
        least_num = len(sorted_list_least)
        small_num = len(sorted_list_small)
        middle_num = len(sorted_list_middle)
        large_num = len(sorted_list_large)
        max_num = len(sorted_list_max)
        keep_least_data_infos = []
        keep_small_data_infos = []
        keep_middle_data_infos = []
        keep_large_data_infos = []
        keep_max_data_infos = []
        keep_data_infos = []
        for index in range(len(sorted_combined_lists_max)):
            if index < max_num:
                keep_max_data_infos.append(sorted_list_max[index])
            # 处理 least_num 为零的情况  
            if least_num > 0:
                if index < least_num and sorted_list_least[index] not in keep_least_data_infos:
                    try:
                        keep_least_data_infos.append(sorted_list_least[index])
                    except:
                        continue
                else:
                    random_number = random.randint(0, small_num - 1)
                    keep_least_data_infos.append(sorted_list_least[random_number])
            if small_num > 0:
                if index < small_num and sorted_list_small[index] not in keep_small_data_infos:
                    try:
                        keep_small_data_infos.append(sorted_list_small[index])
                    except:
                        continue
                else:
                    random_number = random.randint(0, small_num - 1)
                    keep_small_data_infos.append(sorted_list_small[random_number])
            if middle_num > 0:
                if index < middle_num and sorted_list_middle[index] not in keep_middle_data_infos:
                    try:
                        keep_middle_data_infos.append(sorted_list_middle[index])
                    except:
                        continue
                else:
                    random_number = random.randint(0, middle_num - 1)
                    keep_middle_data_infos.append(sorted_list_middle[random_number])
            if large_num > 0:
                if index < large_num and sorted_list_large[index] not in keep_large_data_infos:
                    try:
                        keep_large_data_infos.append(sorted_list_large[index])
                    except:
                        continue
                else:
                    random_number = random.randint(0, large_num - 1)
                    keep_large_data_infos.append(sorted_list_large[random_number])
        keep_data_infos.extend(keep_max_data_infos)
        keep_data_infos.extend(keep_least_data_infos)
        keep_data_infos.extend(keep_small_data_infos)
        keep_data_infos.extend(keep_middle_data_infos)
        keep_data_infos.extend(keep_large_data_infos)

        large_sorted_combined_lists = sorted(type_data_infos, key=lambda x: len(x))[5:]
        large_lists_no_repeat = []
        for large_lists in large_sorted_combined_lists:
            for large_list in large_lists:
                if large_list not in large_lists_no_repeat:
                    large_lists_no_repeat.append(large_list)
        keep_data_infos.extend(large_lists_no_repeat)


        # keep_data_infos.extend(type_data_infos[-1])
        # keep_data_infos.extend(type_data_infos[-3])
        return keep_data_infos
    
    def choice_balance_data(self, type_data_infos, top_value, compare_value):
        sorted_combined_lists = sorted(type_data_infos, key=lambda x: len(x))[:top_value]
        sorted_combined_lists_max = sorted(type_data_infos, key=lambda x: len(x))[compare_value]
        sorted_combined_dicts = {}
        keep_data_infos = []
        for index, sorted_combined_list in enumerate(sorted_combined_lists):
            sorted_combined_dicts[index] = sorted_combined_list

        for index_, sorted_combined_list in sorted_combined_dicts.items():
            keep_data_infos_sub = []
            for index in tqdm(range(len(sorted_combined_lists_max))):
                if len(sorted_combined_list) > 0:
                    # if index < len(sorted_combined_list) and sorted_combined_list[index] not in keep_data_infos_sub:
                    if index < len(sorted_combined_list):
                        keep_data_infos_sub.append(sorted_combined_list[index])
                    else:
                        random_number = random.randint(0, len(sorted_combined_list) - 1)
                        keep_data_infos_sub.append(sorted_combined_list[random_number])
            keep_data_infos.extend(keep_data_infos_sub)

        large_sorted_combined_lists = sorted(type_data_infos, key=lambda x: len(x))[top_value:]
        large_lists_no_repeat = []
        for large_lists in large_sorted_combined_lists:
            # for large_list in tqdm(large_lists):
            #     if large_list not in large_lists_no_repeat:
            #         large_lists_no_repeat.append(large_list)
            large_lists_no_repeat.extend(large_lists)
        # print(len(large_lists_no_repeat))
        # large_lists_no_repeat = list({tuple(sorted(d.items())): d for d in large_lists_no_repeat}.values())
        # print(len(large_lists_no_repeat))
        # large_lists_no_repeat = list(set(large_lists_no_repeat))
        keep_data_infos.extend(large_lists_no_repeat)
        return keep_data_infos

    def statistic_data_num_light_color(self, data_infos):
        green_num = []
        yellow_num = []
        red_num = []
        empty_num = []
        # unempty = []
        # right_num = []
        outside_num = []
        lamp_black_num = []
        yellow_flicker_light_num = []
        seqlabels_list = []
        for data_info in data_infos:
            seqlabels = data_info['seqlabels']
            if seqlabels not in seqlabels_list:
                seqlabels_list.append(seqlabels)
            if seqlabels[0] == 1:
                empty_num.append(data_info)
                continue
            elif seqlabels[0] == 0 and seqlabels[1] == -1 and seqlabels[2] == -1 and seqlabels[3] == -1 and seqlabels[4] == -1:
                outside_num.append(data_info)
            else:
                # unempty.append(data_info)
                if 0 in seqlabels[1:]:
                    green_num.append(data_info)
                if 1 in seqlabels[1:]:
                    yellow_num.append(data_info)
                if 2 in seqlabels[1:]:
                    red_num.append(data_info)
                # if seqlabels[-1] not in [3, 4]:
                #     right_num.append(data_info)
            lamp_black = data_info['lamp_black']
            if lamp_black == True:
                lamp_black_num.append(data_info)
            yellow_flicker_light = data_info['yellow_flicker_light']
            if yellow_flicker_light == True:
                yellow_flicker_light_num.append(data_info)
                # yellow_num.remove(data_info)
        print("e2etlr data statistic light color: ")
        print("seqlabels_list: ", seqlabels_list)
        print("green_num : ", len(green_num))    
        print("yellow_num : ", len(yellow_num))
        print("red_num : ", len(red_num))
        # print("right_num : ", len(right_num))
        print("outside_num : ", len(outside_num))
        # print("unempty : ", len(unempty))
        print("empty_num : ", len(empty_num))
        print("lamp_black_num : ", len(lamp_black_num))
        print("yellow_flicker_light_num : ", len(yellow_flicker_light_num))
        return [green_num, yellow_num, red_num, lamp_black_num, yellow_flicker_light_num], [empty_num, outside_num]

    # broadcategory_output = e2e_outputs[0][:2] # unempty, empty
    # turn_around_output = e2e_outputs[0][2:6] # green, yellow, red, ta_empty(无掉头灯) 
    # left_output = e2e_outputs[0][6:10] # green, yellow, red, lf_empty(无左转灯)
    # straight_output = e2e_outputs[0][10:14] # green, yellow, red, st_empty(无直行灯)
    # right_output = e2e_outputs[0][14:19] # green, yellow, red, ri_inside_empty(路口无右转灯), ri_inside_empty(非路口无右转灯)
    
    def statistic_data_num_light_shape(self, data_infos):
        ta_num = []
        lf_num = []
        st_num = []
        ri_num = []
        turn_round_num = []
        turn_right_num = []
        left_turn_around_turn_num = []
        straight_num = []
        seqlabels_list = []
        for data_info in data_infos:
            seqlabels = data_info['seqlabels']
            if seqlabels not in seqlabels_list:
                seqlabels_list.append(seqlabels)
            ta_seqlabels = data_info['seqlabels'][1]
            if ta_seqlabels in [0, 1, 2]:
                ta_num.append(data_info)
            lf_seqlabels = data_info['seqlabels'][2]
            if lf_seqlabels in [0, 1, 2]:
                lf_num.append(data_info)
            st_seqlabels = data_info['seqlabels'][3]
            if st_seqlabels in [0, 1, 2]:
                st_num.append(data_info)
            ri_seqlabels = data_info['seqlabels'][4]
            if ri_seqlabels in [0, 1, 2]:
                ri_num.append(data_info)  
            if  data_info['light_shape'] != None:
                turn_round = data_info['light_shape'].get('turn_round')
                if turn_round == True:
                    turn_round_num.append(data_info)
                    # ta_num.remove(data_info)
                turn_right = data_info['light_shape'].get('turn_right')
                if turn_right == True:
                    turn_right_num.append(data_info)
                    # ri_num.remove(data_info)
                left_turn_around_turn = data_info['light_shape'].get('left_turn_around_turn')
                if left_turn_around_turn == True:
                    left_turn_around_turn_num.append(data_info)
                    # lf_num.remove(data_info)
                straight = data_info['light_shape'].get('straight')
                if straight == True:
                    straight_num.append(data_info)
                    # st_num.remove(data_info)

        print("e2etlr data statistic light shape: ")
        print("seqlabels_list: ", seqlabels_list)
        print("ta_num : ", len(ta_num))    
        print("lf_num : ", len(lf_num))
        print("st_num : ", len(st_num))
        print("ri_num : ", len(ri_num))
        print("turn_round_num : ", len(turn_round_num))    
        print("turn_right_num : ", len(turn_right_num))
        print("left_turn_around_turn_num : ", len(left_turn_around_turn_num))
        print("straight_num : ", len(straight_num))

        return [ta_num, lf_num, st_num, ri_num, turn_round_num, turn_right_num, left_turn_around_turn_num, straight_num]

    def extract_frame_annotations(self, ann_file):
        with open(ann_file, 'r') as fjson:
            json_infos = json.load(fjson)
        if self.extract_frame_model[0] == "continuous_frame_extraction":
            sequence_lists = self.continuous_frame_extraction(json_infos)
        if self.extract_frame_model[0] == "m_second_frame_extraction":
            sequence_lists = self.m_second_frame_extraction(json_infos)
        if self.extract_frame_model[0] == "interval_continuous_frame_extraction":
            sequence_lists = self.interval_continuous_frame_extraction(json_infos,  ann_file)
        if self.extract_frame_model[0] == "interval_continuous_frame_extraction_v1":
            sequence_lists = self.interval_continuous_frame_extraction_v1(json_infos)
        return sequence_lists

    def interval_continuous_frame_extraction(self, json_infos, ann_file):
        step_frame = self.extract_frame_model[1]
        sequence_lists = []
        for json_index, json_info in enumerate(json_infos):
            self.sequence_num += 1
            json_values = list(json_info.items())[0][1]
            seqlabels = json_info['label_info']
            light_shape = json_info.get('light_shape')
            lamp_black = json_info.get('lamp_black')
            yellow_flicker_light = json_info.get('yellow_flicker_light')
            same_sequence_num = len(json_values)
            start_index = 0
            same_sequncen_imgs = []
            while start_index < same_sequence_num:
                same_sequncen_imgs.append(json_values[start_index])
                if len(same_sequncen_imgs) == step_frame:
                    sequence_all_data = dict(seqimgs=same_sequncen_imgs, seqlabels=seqlabels, ann_file=ann_file, light_shape=light_shape, lamp_black=lamp_black, yellow_flicker_light=yellow_flicker_light)
                    same_sequncen_imgs = []
                    sequence_lists.append(sequence_all_data)
                start_index += 1
            if len(same_sequncen_imgs) < step_frame  and len(same_sequncen_imgs) > 7:
                last_value = same_sequncen_imgs[-1]
                padding_count = step_frame - len(same_sequncen_imgs)
                same_sequncen_imgs.extend([last_value] * padding_count)
                sequence_all_data = dict(seqimgs=same_sequncen_imgs, seqlabels=seqlabels, ann_file=ann_file, light_shape=light_shape, lamp_black=lamp_black, yellow_flicker_light=yellow_flicker_light)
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
            # dict(seqimgs=same_sequncen_imgs, seqlabels=seqlabels, ann_file=ann_file, light_shape=light_shape, lamp_black=lamp_black, yellow_flicker_light=yellow_flicker_light)
            image7173_paths = []
            seqimgsname = sequence_list['seqimgs'][0]['json_name']
            seqlabelnames = sequence_list['seqlabels']
            ann_file = sequence_list['ann_file']        
            light_shape = sequence_list['light_shape']
            lamp_black = sequence_list['lamp_black']
            yellow_flicker_light = sequence_list['yellow_flicker_light']
            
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

                seqlabel_light = [turn_around_label, left_label, straight_label, right_label]
            for image_info in sequence_list['seqimgs']:
                json_name = image_info['json_name']
                image_71_name = image_info['image_71']
                image_73_name = image_info['image_73']
                image7173_paths.append([os.path.join(data_root, 'camera-71', image_71_name), os.path.join(data_root, 'camera-73', image_73_name)])
            data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]], ann_file=ann_file, light_shape=light_shape, lamp_black=lamp_black, yellow_flicker_light=yellow_flicker_light))
            # data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2]]))
        return data_infos

@DATASETS.register_module()
class HozonE2eTlrBasedatsetMutiltaskMutilClassv1(CustomDataset):
    def __init__(self,
                 tlr2d_info=None,
                 e2etlr_info=False,
                 test_mode=False,
                 task_flag=False
                ):
        #### load tlr2d info ####
        tlr2d_info['test_mode'] = test_mode
        tlr2ddataset = HozonE2eTlrDasedatset2dMutilClass(tlr2d_info)
        self.Tlr2d_train_sequence_num = tlr2d_info['Tlr2d_train_sequence_num']
        tlr2d_data_infos = tlr2ddataset.data_infos
        self.tlr2d_pipeline = Compose(tlr2d_info['pipeline'])
        
        #### load e2etlr info ####
        e2etlr_info['test_mode'] = test_mode
        e2etlrdataset = HozonE2eTlrBasedatsetE2e(e2etlr_info)
        e2etlr_data_infos = e2etlrdataset.data_infos
        self.e2etlr_pipeline = Compose(e2etlr_info['pipeline'])

        #### concat tlr2d e2etlr info ####
        len_tlr_2d = len(tlr2d_data_infos)
        len_e2etlr = len(e2etlr_data_infos)
        random.shuffle(tlr2d_data_infos)
        random.shuffle(e2etlr_data_infos)

        # 计算数量差
        diff = abs(len_tlr_2d - len_e2etlr)
        max_num = max(len_tlr_2d, len_e2etlr)
        min_num = min(len_tlr_2d, len_e2etlr)
        print("len_tlr_2d数据量是{}, len_e2etlr数据量是{}, 两种数据集数据量相差{}倍数".format(len_tlr_2d, len_e2etlr, max_num // min_num))
        # 选择数量较少的列表进行补齐
        if len_tlr_2d < len_e2etlr:
            # 从少的数据中随机选择元素，然后重复添加到数组中
            tlr2d_data_infos = tlr2d_data_infos * (max_num // len_tlr_2d) + tlr2d_data_infos[:max_num % len_tlr_2d]
        else:
            e2etlr_data_infos = e2etlr_data_infos * (max_num // len_e2etlr) + e2etlr_data_infos[:max_num % len_e2etlr]
        assert len(e2etlr_data_infos) == len(tlr2d_data_infos)
        self.data_infos = [{'tlr2d':pair[0], 'e2etlr':pair[1]} for pair in zip(tlr2d_data_infos, e2etlr_data_infos)]
        self.task_flag = task_flag
        self.test_mode = test_mode
        if not test_mode:
            self._set_group_flag()

    def pre_pipeline(self, results):
        super().pre_pipeline(results)
        results['task_flag'] = self.task_flag
        
    def __len__(self):
        """Total number of samples of data."""
        return len(self.data_infos)
 
    def _set_group_flag(self):
        self.flag = np.ones(len(self), dtype=np.uint8) * self.task_flag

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
        tlr2d_img_info = self.data_infos[idx]['tlr2d']
        tlr2d_ann_info = [] 
        for index in range(self.Tlr2d_train_sequence_num):
            tlr2d_ann_info.append(self.get_tlr2d_ann_info(idx, index))
        # tlr2d_ann_info = self.get_tlr2d_ann_info(idx)
        tlr2d_results = dict(img_info=tlr2d_img_info, ann_info=tlr2d_ann_info)
        tlr2d_results['bbox_fields'] = []
        tlr2d_results = self.tlr2d_pipeline(tlr2d_results)

        e2etlr_img_info = self.data_infos[idx]['e2etlr']
        e2etlr_ann_info = self.get_e2etlr_ann_info(idx)
        e2etlr_results = dict(img_info=e2etlr_img_info, ann_info=e2etlr_ann_info)
        e2etlr_results = self.e2etlr_pipeline(e2etlr_results)
        # assert len(tlr2d_results) ==6 and len(e2etlr_results)==3
        # print("len(tlr2d_results): ", len(tlr2d_results), " len(e2etlr_results):", len(e2etlr_results))
        return {'tlr2d':tlr2d_results, 'e2etlr':e2etlr_results}

    def prepare_test_img(self, idx):
        img_info = self.data_infos[idx]
        results = dict(img_info=img_info)
        if self.proposals is not None:
            results['proposals'] = self.proposals[idx]
        self.pre_pipeline(results)
        return self.pipeline(results)
    
    


