import os
import json
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import mmcv
from mmdet.datasets.pipelines import Compose
import ast

### normal_onnx_tlr_evalution ###
broadcategory_name2num = {'unempty' : 0, 'empty' : 1}
turn_around_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ta_empty' : 3, 'ignore' : -1}
left_name2num =  {'green' : 0, 'yellow' : 1, 'red' : 2, 'lf_empty' : 3, 'ignore' : -1}
straight_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'st_empty' : 3, 'ignore' : -1}
right_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ri_inside_empty' : 3, 'ri_empty' : 4, 'ignore' : -1}

turn_around_num2name =  {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ta_empty', -1 : 'ignore'}
left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'lf_empty', -1 : 'ignore'}
straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'st_empty', -1 : 'ignore'}
right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ri_inside_empty',  4:'ri_empty', -1 : 'ignore'}
broadcategory_num2name = { 0 : 'unempty', 1 : 'empty'}
distance_ranges = np.array([(0,60),(60,80),(80,120),(120,140),(140,160),(160,250),(250,1998)])



### inference_eval_tlr_e2e_from_json_from_every_mcap ###
class E2etlrDatasetv3_mcap(Dataset):
    def __init__(self, args):
        self.args = args
        self.data_infos = self.e2e_data_prepare(args)
        self.distance_ranges = args

    def interval_continuous_frame_extraction(self, json_infos, extract_frame_model, mcap_path):
        step_frame = extract_frame_model[1]
        sequence_lists = []
        for json_index, json_info in enumerate(json_infos):
            if json_index % self.args.step_num !=0:
                continue

            json_values = list(json_info.items())[0][1]
            seqlabels = json_info['label_info']

            if 'time' in json_info:
                time_cls = json_info['time']
            else:
                time_cls = None

            if 'weather' in json_info:
                weather_cls = json_info['weather']
            else:
                weather_cls = None

            if 'district' in json_info:
                district_cls = json_info['district']
            else:
                district_cls = None
            
            if 'light_shape' in json_info:
                light_shape_cls = json_info['light_shape']
            else:
                light_shape_cls = {"turn_round":None, "turn_right":None, "left_turn_around_turn":None, "straight":None}
            
            same_sequence_num = len(json_values)
            start_index = 0
            same_sequncen_imgs = []
            continuous_flag = False
            while start_index < same_sequence_num:
                same_sequncen_imgs.append(json_values[start_index])
                if len(same_sequncen_imgs) == step_frame:
                    if start_index == 0:
                        sequence_all_data = dict(mcap_path = mcap_path, seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                        continuous_flag = True   # 和上一帧是连续的做了判断
                    else:
                        sequence_all_data = dict(mcap_path = mcap_path, seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                    same_sequncen_imgs = []  #  重置列表
                    sequence_lists.append(sequence_all_data)
                start_index += 1
            if len(same_sequncen_imgs) == step_frame:
                sequence_all_data = dict(mcap_path = mcap_path, seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                sequence_lists.append(sequence_all_data)                 
        return sequence_lists

    def load_single_json_annotations_add_3ddistasnce(self, sequence_lists, data_root, only_vis_right=False):
        data_infos = []
        for sequence_list in sequence_lists:
            mcap_path = sequence_list['mcap_path']
            image7173_paths = []
            seqimgsname = sequence_list['seqimgs'][0]['json_name']
            ### acquire label info ###
            seqlabelnames = sequence_list['seqlabels']
            if seqlabelnames == "empty":
                seqlabel_loadscene = 1
                seqlabel_light = [3, 3, 3, 4]
            elif seqlabelnames == "exist":
                seqlabel_loadscene = 0
                seqlabel_light = [-1, -1, -1, -1]
            else:
                seqlabel_loadscene = 0
                ### normal_onnx_tlr_evalution ###
                turn_around_label = turn_around_name2num[seqlabelnames[0]]  #2
                if turn_around_label == -1:   #若为ignore 则赋值 为 ta_empty
                    turn_around_label = 3

                left_label = left_name2num[seqlabelnames[1]]
                if left_label == -1:
                    left_label = 3

                straight_label = straight_name2num[seqlabelnames[2]]
                if straight_label == -1:
                    straight_label = 3
                
                right_label = right_name2num[seqlabelnames[3]]
                if right_label == -1:
                    right_label = 3
                seqlabel_light = [turn_around_label, left_label, straight_label, right_label]    # 变为数字列表

            ### acquire distance info ###
            for image_info in sequence_list['seqimgs']:   
                json_name = image_info['json_name']   
                image_71_name = image_info['image_71']
                image_73_name = image_info['image_73']
                if seqlabelnames == "empty":
                    range_valid = 1990
                elif seqlabelnames == "exist":
                    range_valid = 200
                elif 'avg_distance' in image_info:
                    range_valid = image_info['avg_distance']
                elif "single_frame_2d_result" not in image_info:
                    range_valid = -1
                elif image_info['single_frame_2d_result'] == 'fuzzy':
                    range_valid = -1
                elif image_info['single_frame_2d_result'] == 'None':
                    range_valid = -1
                else:
                    single_frame_2d_results = image_info['single_frame_2d_result']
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
                image7173_paths.append([os.path.join(data_root, 'camera-71', image_71_name), os.path.join(data_root, 'camera-73', image_73_name), range_valid])  
            data_infos.append(dict(mcap_path = mcap_path, seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]],
                continuous_flag = sequence_list['continuous_flag'], time = sequence_list['time'], weather = sequence_list['weather'], district = sequence_list['district'], light_shape = sequence_list['light_shape']))
        return data_infos

    # 在 e2e_data_prepare 函数中有做版本切换
    def load_single_json_annotations_add_3ddistasnce_v1(self, sequence_lists, data_root):
        data_infos = []
        for sequence_list in sequence_lists:
            image7173_paths = []
            seqimgsname = sequence_list['seqimgs'][0]['json_name']
            folder_name = sequence_list['seqfolder']

            ### acquire label info ###
            seqlabelnames = sequence_list['seqlabels']
            if seqlabelnames == "empty":
                seqlabel_loadscene = 1
                seqlabel_light = [3, 3, 3, 4]
                # seqlabel_light = [-1, -1, -1]
            elif seqlabelnames == "exist":
                seqlabel_loadscene = 0
                seqlabel_light = [-1, -1, -1, -1]
            else:
                seqlabel_loadscene = 0
                turn_around_label = turn_around_name2num[seqlabelnames[0]]
                if turn_around_label == -1:
                    turn_around_label = 3

                left_label = left_name2num[seqlabelnames[1]]
                if left_label == -1:
                    left_label = 3

                straight_label = straight_name2num[seqlabelnames[2]]
                if straight_label == -1:
                    straight_label = 3
                
                right_label = right_name2num[seqlabelnames[3]]
                if right_label == -1:
                    right_label = 3
                seqlabel_light = [turn_around_label, left_label, straight_label, right_label]

            ### acquire distance info ###
            for image_info in sequence_list['seqimgs']:
                json_name = image_info['json_name']
                image_71_name = image_info['image_71']
                image_73_name = image_info['image_73']
                if seqlabelnames == "empty":
                    range_valid = 1990
                elif seqlabelnames == "exist":
                    range_valid = 200
                elif "single_frame_2d_result" not in image_info:
                    range_valid = -1
                elif image_info['single_frame_2d_result'] == 'fuzzy':
                    range_valid = -1
                elif image_info['single_frame_2d_result'] == 'None':
                    range_valid = -1
                else:
                    single_frame_2d_results = image_info['single_frame_2d_result']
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
                image7173_paths.append([os.path.join(data_root, folder_name, 'camera-71', image_71_name), os.path.join(data_root, folder_name, 'camera-73', image_73_name), range_valid])  
            data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]],
                continuous_flag = sequence_list['continuous_flag'], time = sequence_list['time'], weather = sequence_list['weather'], district = sequence_list['district'], light_shape = sequence_list['light_shape']))
        return data_infos
    
    def interval_continuous_frame_extraction_v1(self, json_infos, extract_frame_model):

        # args.extract_frame_model = ['interval_continuous_frame_extraction', 1, True]
        step_frame = extract_frame_model[1]
        sequence_lists = []
        for json_index, json_info in enumerate(json_infos):
            if json_index % self.args.step_num !=0:
                continue

            json_values = list(json_info.items())[0][1]
            seqlabels = json_info['label_info']
            folder_name = json_info['folder_name']

            if 'time' in json_info:
                time_cls = json_info['time']
            else:
                time_cls = None

            if 'weather' in json_info:
                weather_cls = json_info['weather']
            else:
                weather_cls = None

            if 'district' in json_info:
                district_cls = json_info['district']
            else:
                district_cls = None
            
            if 'light_shape' in json_info:
                light_shape_cls = json_info['light_shape']
            else:
                light_shape_cls = {"turn_round":None, "turn_right":None, "left_turn_around_turn":None, "straight":None}
            
            same_sequence_num = len(json_values)
            start_index = 0
            same_sequncen_imgs = []
            continuous_flag = False
            while start_index < same_sequence_num:
                same_sequncen_imgs.append(json_values[start_index])
                if len(same_sequncen_imgs) == step_frame:    # 由于是单帧推理，所以step_frame=1
                    if start_index == 0:
                        sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqfolder = folder_name, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                        continuous_flag = True
                    else:
                        sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqfolder = folder_name, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                    same_sequncen_imgs = []
                    sequence_lists.append(sequence_all_data)
                start_index += 1
            if len(same_sequncen_imgs) == step_frame:
                sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqfolder = folder_name, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                sequence_lists.append(sequence_all_data)            
        return sequence_lists

    def e2e_data_prepare(self, args):
        ### load data ###
        if args.e2e_data_json_format != 'simple_json_format':
            data_infos = []
            with open(args.e2e_data_json_path, 'r') as fjson:
                json_infos = json.load(fjson)
            # data_paths = json_infos['eval_mdoel']
            data_paths = json_infos['train_mdoel']
            
            #### 每个mcap包路径
            for data_path in data_paths:
                ann_file = os.path.join(args.e2e_data_root, data_path[0], data_path[1])
                # eval_dir_path = os.path.join(args.e2e_data_root, data_path[0].replace(data_path[0].split('/')[0], (data_path[0].split('/')[0] + '_eval')), data_path[1])
                with open(ann_file, 'r') as f:
                    single_json_infos = json.load(f)
                if args.extract_frame_model[0] != 'interval_continuous_frame_extraction':
                    print('e2e model is not interval_continuous_frame_extraction')
                    exit 
                sequence_lists = self.interval_continuous_frame_extraction(single_json_infos, args.extract_frame_model, ann_file)
                data_info = self.load_single_json_annotations_add_3ddistasnce(sequence_lists, os.path.join(args.e2e_data_root, data_path[0]))
                data_infos.extend(data_info)
        else:
            data_infos = []
            with open(args.e2e_data_json_path, 'r') as fjson:
                single_json_infos = json.load(fjson)
                sequence_lists = self.interval_continuous_frame_extraction_v1(single_json_infos, args.extract_frame_model)
                data_info = self.load_single_json_annotations_add_3ddistasnce_v1(sequence_lists, args.e2e_data_root)
                data_infos.extend(data_info)
        return data_infos

    def data_process(self, image_lists, crop_region, resize_region, mean, std):
        keep_image_lists = []
        keep_model_input_lists = []
        for image_list in image_lists:
            image_71 = cv2.imread(image_list[0])
            image_73 = cv2.imread(image_list[1])
            crop_image_71 = image_71[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :]
            crop_image_73 = image_73[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :]
            crop_image_71 = (crop_image_71 - mean) / std
            crop_image_73 = (crop_image_73 - mean) / std
            crop_image_71 = crop_image_71.astype(np.float32)
            crop_image_73 = crop_image_73.astype(np.float32)
            resize_image_71 = cv2.resize(crop_image_71, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
            resize_image_73 = cv2.resize(crop_image_73, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
            concatenated_images = np.concatenate((resize_image_71, resize_image_73), axis=0)  # 在列（宽度方向）上拼接
            keep_model_input_lists.append(concatenated_images)
            keep_image_lists.append([image_71, image_73])
        return keep_model_input_lists, keep_image_lists
        
    def __len__(self):
        return len(self.data_infos)
    
    def __getitem__(self, index):
        data_info = self.data_infos[index]
        mcap_path = data_info['mcap_path']
        seqimgs = data_info['seqimgs']
        seqlabels = data_info['seqlabels']
        seqimgsname = data_info['seqimgsname'].replace('.json', '.jpg')
        keep_model_input_lists, keep_image_lists = self.data_process(seqimgs, self.args.crop_regions, self.args.resize_region, self.args.mean, self.args.std)

        sence_info = dict()
        sence_info['continuous_flag'] = data_info['continuous_flag']
        sence_info['time'] = data_info['time']
        sence_info['weather'] = data_info['weather']
        sence_info['district'] = data_info['district']
        sence_info['light_shape'] = data_info['light_shape']

        index_of_hozon = seqimgs[0][0].find('Hozon_Dataset')  
        if index_of_hozon != -1:  
            label_path = seqimgs[0][0][index_of_hozon + len('Hozon_Dataset'):]
            label_path_sub = seqimgs[0][1][index_of_hozon + len('Hozon_Dataset'):]
        else:
            label_path = seqimgs[0][0]
            label_path_sub = seqimgs[0][0]
        label_range = seqimgs[0][-1]
        return keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname, label_range, label_path, label_path_sub, sence_info, mcap_path