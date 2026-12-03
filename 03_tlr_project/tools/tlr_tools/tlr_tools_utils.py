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


### inference_eval_tlr_e2e_from_json_v2.py ###
class E2etlrDatasetLane(Dataset):
    def __init__(self, args):
        self.args = args
        self.data_infos = self.e2e_data_prepare(args)
        self.distance_ranges = args

    def interval_continuous_frame_extraction(self, json_info, extract_frame_model):
        step_frame = extract_frame_model[1]
        sequence_lists = []
        json_values = json_info
        seqlabels = None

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
                    sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                    continuous_flag = True
                else:
                    sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                same_sequncen_imgs = []
                sequence_lists.append(sequence_all_data)
            start_index += 1
        if len(same_sequncen_imgs) == step_frame:
            sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
            sequence_lists.append(sequence_all_data)                
        return sequence_lists

    def load_single_json_annotations_add_3ddistasnce(self, sequence_lists, data_root, only_vis_right=False):
        data_infos = []
        for sequence_list in sequence_lists:
            image7173_paths = []
            seqimgsname = sequence_list['seqimgs'][0]['image_71']
            ### acquire label info ###
            seqlabelnames = sequence_list['seqlabels']
            
            seqlabel_light = [-1, -1,-1,-1]

            ### acquire distance info ###
            for image_info in sequence_list['seqimgs']:
                json_name = image_info['image_71']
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
            data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[0, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]],
                continuous_flag = sequence_list['continuous_flag'], time = sequence_list['time'], weather = sequence_list['weather'], district = sequence_list['district'], light_shape = sequence_list['light_shape']))
        return data_infos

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
                if len(same_sequncen_imgs) == step_frame:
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
            data_paths = json_infos['train_mdoel']
            
            for data_path in data_paths:
                ann_file = os.path.join(args.e2e_data_root, data_path[0], data_path[1])
                with open(ann_file, 'r') as f:
                    single_json_infos = json.load(f)
                if args.extract_frame_model[0] != 'interval_continuous_frame_extraction':
                    print('e2e model is not interval_continuous_frame_extraction')
                    exit
                sequence_lists = self.interval_continuous_frame_extraction(single_json_infos, args.extract_frame_model)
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
            image_71 = cv2.resize(image_71, (3840,2160))
            image_73 = cv2.imread(image_list[1])
            image_73 = cv2.resize(image_73, (3840,2160))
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
        else:
            label_path = seqimgs[0][0]
        label_range = seqimgs[0][-1]
        return keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname, label_range, label_path, sence_info


### inference_eval_tlr_e2e_from_json_v2.py ###
class E2etlrDatasetv2(Dataset):
    def __init__(self, args):
        self.args = args
        self.data_infos = self.e2e_data_prepare(args)
        self.distance_ranges = args

    def interval_continuous_frame_extraction(self, json_infos, extract_frame_model):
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
                        sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                        continuous_flag = True
                    else:
                        sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                    same_sequncen_imgs = []
                    sequence_lists.append(sequence_all_data)
                start_index += 1
            if len(same_sequncen_imgs) == step_frame:
                sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                sequence_lists.append(sequence_all_data)                
        return sequence_lists

    def load_single_json_annotations_add_3ddistasnce(self, sequence_lists, data_root, only_vis_right=False):
        data_infos = []
        for sequence_list in sequence_lists:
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
            data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]],
                continuous_flag = sequence_list['continuous_flag'], time = sequence_list['time'], weather = sequence_list['weather'], district = sequence_list['district'], light_shape = sequence_list['light_shape']))
        return data_infos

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
                if len(same_sequncen_imgs) == step_frame:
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
            data_paths = json_infos['eval_mdoel']
            
            for data_path in data_paths:
                ann_file = os.path.join(args.e2e_data_root, data_path[0], data_path[1])
                with open(ann_file, 'r') as f:
                    single_json_infos = json.load(f)
                if args.extract_frame_model[0] != 'interval_continuous_frame_extraction':
                    print('e2e model is not interval_continuous_frame_extraction')
                    exit
                sequence_lists = self.interval_continuous_frame_extraction(single_json_infos, args.extract_frame_model)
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
        else:
            label_path = seqimgs[0][0]
        label_range = seqimgs[0][-1]
        return keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname, label_range, label_path, sence_info

### inference_eval_tlr_e2e_from_json_v1.py ###
class E2etlrDatasetv1(Dataset):
    def __init__(self, args):
        self.args = args
        self.data_infos = self.e2e_data_prepare(args)
        self.distance_ranges = args

    def interval_continuous_frame_extraction(self, json_infos, extract_frame_model):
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
                        sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                        continuous_flag = True
                    else:
                        sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                    same_sequncen_imgs = []
                    sequence_lists.append(sequence_all_data)
                start_index += 1
            if len(same_sequncen_imgs) == step_frame:
                sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels, continuous_flag = continuous_flag, time = time_cls, weather = weather_cls, district = district_cls, light_shape = light_shape_cls)
                sequence_lists.append(sequence_all_data)                
        return sequence_lists

    def load_single_json_annotations_add_3ddistasnce(self, sequence_lists, data_root, only_vis_right=False):
        data_infos = []
        for sequence_list in sequence_lists:
            image7173_paths = []
            seqimgsname = sequence_list['seqimgs'][0]['json_name']
            ### acquire label info ###
            seqlabelnames = sequence_list['seqlabels']
            if seqlabelnames == "empty":
                seqlabel_loadscene = 1
                seqlabel_light = [-1, -1, -1, -1]
            elif seqlabelnames == "exist":
                seqlabel_loadscene = 0
                seqlabel_light = [-1, -1, -1, -1]
            else:
                seqlabel_loadscene = 0
                seqlabel_light = [turn_around_name2num[seqlabelnames[0]], left_name2num[seqlabelnames[1]],
                    straight_name2num[seqlabelnames[2]], right_name2num[seqlabelnames[3]]]
            
            if only_vis_right:
                if seqlabel_light[-1] == -1:
                    continue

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
                image7173_paths.append([os.path.join(data_root, 'camera-71', image_71_name), os.path.join(data_root, 'camera-73', image_73_name), range_valid])  
            data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]],
                continuous_flag = sequence_list['continuous_flag'], time = sequence_list['time'], weather = sequence_list['weather'], district = sequence_list['district'], light_shape = sequence_list['light_shape']))
        return data_infos

    def e2e_data_prepare(self, args):
        ### load data ###
        data_infos = []
        with open(args.e2e_data_json_path, 'r') as fjson:
            json_infos = json.load(fjson)
        data_paths = json_infos['eval_mdoel']
        
        for data_path in data_paths:
            ann_file = os.path.join(args.e2e_data_root, data_path[0], data_path[1])
            with open(ann_file, 'r') as f:
                single_json_infos = json.load(f)
            if args.extract_frame_model[0] != 'interval_continuous_frame_extraction':
                print('e2e model is not interval_continuous_frame_extraction')
                exit
            sequence_lists = self.interval_continuous_frame_extraction(single_json_infos, args.extract_frame_model)
            data_info = self.load_single_json_annotations_add_3ddistasnce(sequence_lists, os.path.join(args.e2e_data_root, data_path[0]))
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

        # continuous_flag = data_info['continuous_flag']
        # time = data_info['time']
        # weather = data_info['weather']
        # district = data_info['district']
        # light_shape = data_info['light_shape']

        index_of_hozon = seqimgs[0][0].find('Hozon_Dataset')  
        if index_of_hozon != -1:  
            label_path = seqimgs[0][0][index_of_hozon + len('Hozon_Dataset'):]  
        else:
            label_path = seqimgs[0][0]
        label_range = seqimgs[0][-1]
        return keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname, label_range, label_path, sence_info

### inference_eval_tlr_e2e_from_json.py ###
class E2etlrDataset(Dataset):
    def __init__(self, args):
        self.args = args
        self.data_infos = self.e2e_data_prepare(args)
        self.distance_ranges = args

    def interval_continuous_frame_extraction(self, json_infos, extract_frame_model):
        step_frame = extract_frame_model[1]
        sequence_lists = []
        for json_index, json_info in enumerate(json_infos):
            json_values = list(json_info.items())[0][1]
            seqlabels = json_info['label_info']
            same_sequence_num = len(json_values)
            start_index = 0
            same_sequncen_imgs = []
            while start_index < same_sequence_num:
                same_sequncen_imgs.append(json_values[start_index])
                if len(same_sequncen_imgs) == step_frame:
                    sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
                    same_sequncen_imgs = []
                    sequence_lists.append(sequence_all_data)
                start_index += 1
            if len(same_sequncen_imgs) == step_frame:
                sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
                sequence_lists.append(sequence_all_data)                
        return sequence_lists

    def load_single_json_annotations_add_3ddistasnce(self, sequence_lists, data_root, only_vis_right=False):
        data_infos = []
        for sequence_list in sequence_lists:
            image7173_paths = []
            seqimgsname = sequence_list['seqimgs'][0]['json_name']
            seqlabelnames = sequence_list['seqlabels']
            if seqlabelnames == "empty":
                seqlabel_loadscene = 1
                seqlabel_light = [-1, -1, -1, -1]
            elif seqlabelnames == "exist":
                seqlabel_loadscene = 0
                seqlabel_light = [-1, -1, -1, -1]
            else:
                seqlabel_loadscene = 0
                seqlabel_light = [turn_around_name2num[seqlabelnames[0]], left_name2num[seqlabelnames[1]],
                    straight_name2num[seqlabelnames[2]], right_name2num[seqlabelnames[3]]]
                
            if only_vis_right:
                if seqlabel_light[-1] == -1:
                    continue
            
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
                image7173_paths.append([os.path.join(data_root, 'camera-71', image_71_name), os.path.join(data_root, 'camera-73', image_73_name), range_valid])  
            data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]]))
        return data_infos

    def e2e_data_prepare(self, args):
        ### load data ###
        data_infos = []
        with open(args.e2e_data_json_path, 'r') as fjson:
            json_infos = json.load(fjson)
        data_paths = json_infos['eval_mdoel']
        
        for data_path in data_paths:
            ann_file = os.path.join(args.e2e_data_root, data_path[0], data_path[1])
            with open(ann_file, 'r') as f:
                single_json_infos = json.load(f)
            if args.extract_frame_model[0] != 'interval_continuous_frame_extraction':
                print('e2e model is not interval_continuous_frame_extraction')
                exit
            sequence_lists = self.interval_continuous_frame_extraction(single_json_infos, args.extract_frame_model)
            data_info = self.load_single_json_annotations_add_3ddistasnce(sequence_lists, os.path.join(args.e2e_data_root, data_path[0]))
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
        seqimgs = data_info['seqimgs']
        seqlabels = data_info['seqlabels']
        seqimgsname = data_info['seqimgsname'].replace('.json', '.jpg')
        keep_model_input_lists, keep_image_lists = self.data_process(seqimgs, self.args.crop_region, self.args.resize_region, self.args.mean, self.args.std)
        return keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname, seqimgs[0][-1], seqimgs[0][0]

### inference_vis_tlr_e2e_from_badcase.py ###
class E2etlrBadcaseDataset(Dataset):
    def __init__(self, args):
        self.args = args
        ### prepare data json ###
        with open(args.e2e_data_json_path, 'r') as json_file:
            json_infos = json.load(json_file)

        data_infos = []
        num_len = len(json_infos)
        for index in range(num_len - args.extract_frame_model[-1]):
            sequnce_images = json_infos[index:index + args.extract_frame_model[1]]
            data_info = dict()
            data_info['seqimgs'] = []
            data_info['seqlabels'] = []
            data_info['seqimgsname'] = sequnce_images[-1]['image_71']
            for i in range(args.extract_frame_model[1]):
                image_71_path = os.path.join(args.e2e_data_root, 'front_narrow', sequnce_images[i]['image_71'])
                image_73_path = os.path.join(args.e2e_data_root, 'front_wide', sequnce_images[i]['image_73'])
                if not os.path.exists(image_71_path):
                    image_71_path = os.path.join(args.e2e_data_root, 'camera-71', sequnce_images[i]['image_71'])
                if not os.path.exists(image_73_path):
                    image_73_path = os.path.join(args.e2e_data_root, 'camera-73', sequnce_images[i]['image_73'])                

                data_info['seqimgs'].append([image_71_path, image_73_path])
            data_infos.append(data_info)
        self.data_infos = data_infos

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
        seqimgs = data_info['seqimgs']
        seqlabels = data_info['seqlabels']
        seqimgsname = data_info['seqimgsname'].replace('.json', '.jpg')
        keep_model_input_lists, keep_image_lists = self.data_process(seqimgs, self.args.crop_regions, self.args.resize_region, self.args.mean, self.args.std)
        return keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname

### inference_vis_tlr_e2e_from_json.py ###
class E2etlrJsonDataset(Dataset):
    def __init__(self, args, data_infos):
        self.args = args
        cfg = mmcv.Config.fromfile(args.config_path)
        frame_num = args.extract_frame_model[-1]
        cfg.E2etlr_test_pipeline[0]['Frame_View_nums'][0] = frame_num
        self.test_pipeline = Compose(cfg.E2etlr_test_pipeline)
        self.data_infos = data_infos
    
    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, index):
        data_info = self.data_infos[index]
        img_info = {}
        img_info['seqimgs'] = data_info['seqimgs']
        img_info['seqimgsname'] = data_info['seqimgsname'].replace('.json', 'jpg')
        data = dict(img_info=img_info, ann_info = [])
        processed_data = self.test_pipeline(data)
        img_paths = dict()
        img_paths['front_img_path'] = data_info['seqimgs'][-1][0]
        img_paths['fishfront_img_path'] = data_info['seqimgs'][-1][1]

        return processed_data['img'], img_paths, np.array(data_info['seqlabels'])

### inference_vis_tlr_2d_from_json.py ###
class Tlr2dDatasetMutilClass(Dataset):
    def __init__(self, args, batch_size):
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
        self.args = args
        self.data_root = self.args.tlr2d_data_root
        self.batch_size = batch_size
        with open(args.tlr2d_data_json_path, 'r') as json_file:
            json_infos = json.load(json_file)
        
        self.data_infos = []
        for data_index, data_info in enumerate(json_infos):
            if data_index % args.step_num != 0 :
                continue
            image_path = os.path.join(self.data_root, data_info).replace('black_label_json_new', 'black_image_new').replace('.json','.jpg')
            label_info = self.analyze_data_info(data_info)
            self.data_infos.append({"filename": image_path, "label_infos": label_info})
        self.pad_data_infos()
    
    def pad_data_infos(self):
        # 计算需要补齐的数量
        remainder = len(self.data_infos) % self.batch_size
        if remainder != 0:
            num_to_pad = self.batch_size - remainder
            for _ in range(num_to_pad):
                self.data_infos.extend(self.data_infos[:num_to_pad])
            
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
    
    def data_precess(self, image_path, crop_regions, resize_region, mean, std):
        if 'camera-71' in image_path:
            crop_region = crop_regions[0]
        else:
            crop_region = crop_regions[1]
        image = cv2.imread(image_path)
        crop_image = image[crop_region[0]:crop_region[1], crop_region[2]:crop_region[3], :]
        crop_image = (crop_image - mean) / std
        crop_image = crop_image.astype(np.float32)
        resize_image = cv2.resize(crop_image, resize_region).reshape(resize_region[1], resize_region[0], 3).transpose(2, 0, 1)
        crop_offset = [crop_region[2], crop_region[0], crop_region[2], crop_region[0]]
        scale = [resize_region[0] / (crop_region[3] - crop_region[2]),
                resize_region[1] / (crop_region[1] - crop_region[0]),
                resize_region[0] / (crop_region[3] - crop_region[2]),
                resize_region[1] / (crop_region[1] - crop_region[0]),
                ]
        return resize_image, image, scale, crop_offset
    
    def get_tlr2d_ann_info(self, label_infos, image_path, crop_regions):
        if 'camera-71' in image_path:
            tlr2d_crop_size = crop_regions[0] # y1 y2 x1 x2
        elif 'camera-73' in image_path:
            tlr2d_crop_size = crop_regions[1] # y1 y2 x1 x2
        else:
            assert "区分不出图像是front image 还是 wide image"
            exit()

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
    
    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, index):
        data_info = self.data_infos[index]
        ### image data processing ###
        image_path = data_info['filename']
        process_image, ori_image, scale, offset = self.data_precess(image_path, self.args.crop_regions, self.args.resize_region, self.args.mean, self.args.std)
        annotations = self.get_tlr2d_ann_info(data_info['label_infos'], image_path, self.args.crop_regions)

        ### data label reformat ###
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

        process_image = torch.tensor(process_image)
        ori_image = torch.tensor(ori_image)
        scale = torch.tensor(scale)
        offset = torch.tensor(offset)
        return process_image, ori_image, scale, offset, Tlr2d_annotation, image_path

### onnx_trt_vis_tlr_2d_from_json.py ###
class Tlr2dDatasetMutilClassOnnxTrt(Dataset):
    def __init__(self, args):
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
        self.args = args
        self.data_root = self.args.data_root
        with open(args.json_path, 'r') as json_file:
            json_infos = json.load(json_file)
        
        self.data_infos = []
        for data_index, data_info in enumerate(json_infos):
            if data_index % args.vis_step_num != 0 :
                continue
            image_path = os.path.join(self.data_root, data_info).replace('black_label_json_new', 'black_image_new').replace('.json','.jpg')
            label_info = self.analyze_data_info(data_info)
            self.data_infos.append({"filename": image_path, "label_infos": label_info})
            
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
    
    def data_precess(self, image_path, crop_regions, resize_region, mean, std):
        if 'camera-71' in image_path:
            crop_region = crop_regions[0]
        else:
            crop_region = crop_regions[1]
        image = cv2.imread(image_path)
        crop_image = image[crop_region[0]:crop_region[1], crop_region[2]:crop_region[3], :]
        crop_image = (crop_image - mean) / std
        crop_image = crop_image.astype(np.float32)
        resize_image = cv2.resize(crop_image, resize_region).reshape(resize_region[1], resize_region[0], 3).transpose(2, 0, 1)
        crop_offset = [crop_region[2], crop_region[0], crop_region[2], crop_region[0]]
        scale = [resize_region[0] / (crop_region[3] - crop_region[2]),
                resize_region[1] / (crop_region[1] - crop_region[0]),
                resize_region[0] / (crop_region[3] - crop_region[2]),
                resize_region[1] / (crop_region[1] - crop_region[0]),
                ]
        return resize_image, image, scale, crop_offset
    
    def get_tlr2d_ann_info(self, label_infos, image_path, crop_regions):
        if 'camera-71' in image_path:
            tlr2d_crop_size = crop_regions[0] # y1 y2 x1 x2
        elif 'camera-73' in image_path:
            tlr2d_crop_size = crop_regions[1] # y1 y2 x1 x2
        else:
            assert "区分不出图像是front image 还是 wide image"
            exit()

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
    
    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, index):
        data_info = self.data_infos[index]
        ### image data processing ###
        image_path = data_info['filename']
        process_image, ori_image, scale, offset = self.data_precess(image_path, self.args.crop_regions, self.args.resize_region, self.args.mean, self.args.std)
        annotations = self.get_tlr2d_ann_info(data_info['label_infos'], image_path, self.args.crop_regions)

        ### data label reformat ###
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

        process_image = torch.tensor(process_image)
        ori_image = torch.tensor(ori_image)
        scale = torch.tensor(scale)
        offset = torch.tensor(offset)
        return process_image, ori_image, scale, offset, Tlr2d_annotation, image_path

class Tlr2dDataset(Dataset):
    def __init__(self, args):
        self.args = args
        self.data_infos = self.tlr2d_data_prepare(args)
    
    def analyze_data_info(self, train_data_info, data_root):
        json_path = os.path.join(data_root, train_data_info)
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

    def tlr2d_data_prepare(self, args):
        ### prepare image data ###
        data_infos = []
        val_data_json_path = os.path.join(args.tlr2d_data_root, args.tlr2d_data_json_name)
        with open(val_data_json_path, 'r') as file:
            val_data_infos = json.load(file)
        for val_data_info in  val_data_infos:
            image_path = os.path.join(args.tlr2d_data_root, val_data_info).replace('black_label_json', 'black_image').replace('.json','.jpg')
            label_info = self.analyze_data_info(val_data_info, args.tlr2d_data_root)
            data_infos.append({"filename": image_path, "label_infos": label_info})
        data_sequences = []
        for i in range(0, len(data_infos), 2):
            if i + 1 < len(data_infos):
                # 取出两个数字作为一组
                data_info_1 = data_infos[i]
                data_info_2 = data_infos[i + 1]
                data_sequences.append([data_info_1, data_info_2])
        return data_sequences

    def data_precess(self, image_path, crop_regions, resize_region, mean, std):
        if 'camera-71' in image_path:
            crop_region = crop_regions[0]
        else:
            crop_region = crop_regions[1]
        image = cv2.imread(image_path)
        crop_image = image[crop_region[0]:crop_region[1], crop_region[2]:crop_region[3], :]
        crop_image = (crop_image - mean) / std
        crop_image = crop_image.astype(np.float32)
        resize_image = cv2.resize(crop_image, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
        crop_offset = [crop_region[2], crop_region[0], crop_region[2], crop_region[0]]
        scale = [resize_region[0] / (crop_region[3] - crop_region[2]),
                resize_region[1] / (crop_region[1] - crop_region[0]),
                resize_region[0] / (crop_region[3] - crop_region[2]),
                resize_region[1] / (crop_region[1] - crop_region[0]),
                ]
        return resize_image, image, scale, crop_offset

    def get_tlr2d_ann_info(self, label_infos):
        gt_bboxes = []
        gt_labels = [] 
        gt_colors = []
        gt_shapes = []
        for label_info in label_infos:
            gt_bboxes.append(label_info[:4])
            gt_labels.append(label_info[4])
            if label_info[4] < 7:
                gt_shapes.append(label_info[4])
                gt_colors.append(0.0)
            elif label_info[4] > 13:
                gt_shapes.append(label_info[4] - 14)
                gt_colors.append(2.0)
            else:
                gt_shapes.append(label_info[4] - 7)
                gt_colors.append(1.0)
        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.float32)
            gt_colors = np.array(gt_colors, dtype=np.float32)
            gt_shapes = np.array(gt_shapes, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.zeros((0, 21), dtype=np.float32)
            gt_colors = np.zeros((0, 3), dtype=np.float32)
            gt_shapes = np.zeros((0, 7), dtype=np.float32)
        return dict(
            gt_bboxes = gt_bboxes,
            gt_labels = gt_labels,
            gt_colors = gt_colors,
            gt_shapes = gt_shapes)
        
    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, index):
        data_sequence = self.data_infos[index]
        process_images = []
        ori_images = []
        scales = []
        offsets = []
        Tlr2d_annotations = []
        for data_value in data_sequence:
            ### image data processing ###
            image_path = data_value['filename']
            process_image, ori_image, scale, offset = self.data_precess(image_path, self.args.crop_region, self.args.resize_region, self.args.mean, self.args.std)
            process_images.append(process_image)
            ori_images.append(ori_image)
            scales.append(scale)
            offsets.append(offset)

            ### data label reformat ###
            annotation = self.get_tlr2d_ann_info(data_value['label_infos'])
            Tlr2d_annotation = dict()
            Tlr2d_annotation['bboxes'] = annotation['gt_bboxes'] # 3,4
            if len(Tlr2d_annotation['bboxes']) == 0:
                Tlr2d_annotation['labels'] = np.zeros((0, 3), dtype=np.float32)
            else:
                labels = annotation['gt_labels'].reshape(-1, 1)
                gt_colors = annotation['gt_colors'].reshape(-1, 1)
                gt_shapes = annotation['gt_shapes'].reshape(-1, 1)
                Tlr2d_annotation['labels'] = np.concatenate((labels, gt_colors, gt_shapes), axis=1)
            Tlr2d_annotations.append(Tlr2d_annotation)
            
        imgs = np.concatenate(process_images)
        return imgs, ori_images, scales, offsets, Tlr2d_annotations, image_path

### normal_trt_tlr_evalution.py ###
import tensorrt as trt
from typing import List
from typing import Dict
import torch
import sys
import pycuda.autoinit
import pycuda.driver as cuda


def _npdtype2str(dtype):
    if dtype == np.float32:
        return "float32"
    elif dtype == np.float16:
        return "float16"
    elif dtype == np.int32:
        return "int32"
    elif dtype == np.int8:
        return "int8"
    else:
        raise InvalidArguments("Unsupported dtype: {}".format(dtype))

class TensorInfo:
    def __init__(self, name: str, shape: List[int], dtype: str):
        self.name = name
        self.shape = shape
        self.dtype = dtype

def _is_equal(tensor_infos, tensor_dict):
    if len(tensor_dict.keys()) == len(tensor_infos):
        for tensor_info in tensor_infos:
            name = tensor_info.name
            if name not in tensor_dict:
                return False
            if _npdtype2str(tensor_dict[name].dtype) != tensor_info.dtype:
                return False
            if tuple(tensor_dict[name].shape) != tuple(tensor_info.shape):
                return False
        return True
    else:
        return False

class TRTExecutor:
    def __init__(self, fpath, logger=None):
        self.logger = logger if logger is not None else trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(fpath, "rb") as fd:
            engine_bytes = fd.read()
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is not None:
            self.context = self.engine.create_execution_context()
        else:
            raise RuntimeError("Invalid engine file: ", fpath)
        # parse input and output tensor
        outputs = []
        input_infos = []
        output_infos = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                shape = self.engine.get_tensor_shape(name)
                dtype = self.engine.get_tensor_dtype(name)
                tensor_info = TensorInfo(name=name,
                                         shape=shape,
                                         dtype=TRTExecutor._trtdtype2str(dtype))
                input_infos.append(tensor_info)
            elif self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self.engine.get_tensor_shape(name))
                dtype = TRTExecutor._trtdtype2str(self.engine.get_tensor_dtype(name))
                tensor_info = TensorInfo(name=name, shape=shape, dtype=dtype)
                output_infos.append(tensor_info)
                torch_tensor = torch.empty(shape, dtype=TRTExecutor._str2torchdtype(dtype)).cuda()
                outputs.append(torch_tensor)
            else:
                raise InvalidArguments("Unsupported tensor mode, expected in [INPUT|OUTPUT]")
        self._input_infos = input_infos
        self._output_infos = output_infos
        self._outputs = outputs

    def __call__(self, input_dict):
        inputs = []
        bindings = []
        for input_info in self._input_infos:
            torch_tensor = input_dict[input_info.name].cuda()
            inputs.append(torch_tensor)
            bindings.append(int(torch_tensor.data_ptr()))
        for output in self._outputs:
            bindings.append(int(output.data_ptr()))
        self.context.execute_v2(bindings)
        return {oinfo.name: ovalue.contiguous() for oinfo, ovalue in zip(self._output_infos, self._outputs)}
        
    @property
    def input_infos(self):
        return self._input_infos

    @property
    def output_infos(self):
        return self._output_infos

    @staticmethod
    def _str2torchdtype(dtype):
        if dtype == "float32":
            return torch.float32
        elif dtype =="float16":
            return torch.float16
        elif dtype == "int32":
            return torch.int32
        elif dtype == "int8":
            return torch.int8
        else:
            raise ValueError("Unsupported dtype: {}".format(dtype))

    @staticmethod
    def _trtdtype2str(dtype):
        if dtype == trt.tensorrt.DataType.FLOAT:
            return "float32"
        elif dtype == trt.tensorrt.DataType.HALF:
            return "float16"
        elif dtype == trt.tensorrt.DataType.INT32:
            return "int32"
        elif dtype == trt.tensorrt.DataType.INT8:
            return "int8"
        else:
            raise InvalidArguments("Unsupported dtype: {}".format(dtype))

class HostDeviceMem(object):
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem

    def __str__(self):
        return "Host:\n" + str(self.host) + "\nDevice:\n" + str(self.device)

    def __repr__(self):
        return self.__str__()
    
class TRTExecutorv1:
    def __init__(self, fpath, logger=None):
        self.logger = logger if logger is not None else trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(fpath, "rb") as fd:
            engine_bytes = fd.read()
        engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        self.inputs, self.outputs, self.bindings, self.stream, self.outputshape, self.outputname = self.allocate_buffers(engine)
        self.context = engine.create_execution_context()

    def do_inference_v2(self, context, bindings, inputs, outputs, stream):
        # Transfer input data to the GPU.
        [cuda.memcpy_htod_async(inp.device, inp.host, stream) for inp in inputs]
        # Run inference.
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        # Transfer predictions back from the GPU.
        [cuda.memcpy_dtoh_async(out.host, out.device, stream) for out in outputs]
        # Synchronize the stream
        stream.synchronize()
        # Return only the host outputs.
        return [out.host for out in outputs]

    def allocate_buffers(self, engine):
        inputs = []
        outputs = []
        output_names = []
        bindings = []
        outputshape = []
        stream = cuda.Stream()
        for index, binding in enumerate(engine):
            name = engine.get_tensor_name(index)
            size = trt.volume(engine.get_binding_shape(binding)) * engine.max_batch_size
            print("binding shape: ", engine.get_binding_shape(binding))
            dtype = trt.nptype(engine.get_binding_dtype(binding))
            # Allocate host and device buffers
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            # Append the device buffer to device bindings.
            bindings.append(int(device_mem))
            # Append to the appropriate list.
            if engine.binding_is_input(binding):
                inputs.append(HostDeviceMem(host_mem, device_mem))
            else:
                outputs.append(HostDeviceMem(host_mem, device_mem))
                output_names.append(name)
                outputshape.append(engine.get_binding_shape(binding))

        return inputs, outputs, bindings, stream, outputshape, output_names

    def __call__(self, image, pre_query, query):
        self.inputs[0].host = image.data
        self.inputs[0].host = image.data
        self.inputs[1].host = pre_query.data
        self.inputs[2].host = query.data
        trt_outputs = self.do_inference_v2(self.context, bindings=self.bindings, inputs=self.inputs, outputs=self.outputs, stream = self.stream)
        results = {}    
        for index, trt_output in enumerate(trt_outputs):
            results[self.outputname[index]] = trt_output.reshape(self.outputshape[index])
        return results



class TrtExecutorTlr2dMutilClass:
    def __init__(self, fpath, logger=None):
        self.logger = logger if logger is not None else trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(fpath, "rb") as fd:
            engine_bytes = fd.read()
        engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        self.inputs, self.outputs, self.bindings, self.stream, self.outputshape, self.outputname = self.allocate_buffers(engine)
        self.context = engine.create_execution_context()

    def do_inference_v2(self, context, bindings, inputs, outputs, stream):
        # Transfer input data to the GPU.
        [cuda.memcpy_htod_async(inp.device, inp.host, stream) for inp in inputs]
        # Run inference.
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        # Transfer predictions back from the GPU.
        [cuda.memcpy_dtoh_async(out.host, out.device, stream) for out in outputs]
        # Synchronize the stream
        stream.synchronize()
        # Return only the host outputs.
        return [out.host for out in outputs]

    def allocate_buffers(self, engine):
        inputs = []
        outputs = []
        output_names = []
        bindings = []
        outputshape = []
        stream = cuda.Stream()
        for index, binding in enumerate(engine):
            name = engine.get_tensor_name(index)
            size = trt.volume(engine.get_binding_shape(binding)) * engine.max_batch_size
            print("binding shape: ", engine.get_binding_shape(binding))
            dtype = trt.nptype(engine.get_binding_dtype(binding))
            # Allocate host and device buffers
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            # Append the device buffer to device bindings.
            bindings.append(int(device_mem))
            # Append to the appropriate list.
            if engine.binding_is_input(binding):
                inputs.append(HostDeviceMem(host_mem, device_mem))
            else:
                outputs.append(HostDeviceMem(host_mem, device_mem))
                output_names.append(name)
                outputshape.append(engine.get_binding_shape(binding))
        return inputs, outputs, bindings, stream, outputshape, output_names

    def __call__(self, image):
        self.inputs[0].host = image.data
        trt_outputs = self.do_inference_v2(self.context, bindings=self.bindings, inputs=self.inputs, outputs=self.outputs, stream = self.stream)
        results = {}    
        for index, trt_output in enumerate(trt_outputs):
            results[self.outputname[index]] = trt_output.reshape(self.outputshape[index])
        return results
