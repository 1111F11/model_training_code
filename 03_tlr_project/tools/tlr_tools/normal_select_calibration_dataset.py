import os
import json
import shutil
import cv2
import numpy as np
import random

def select_data(data_record, keep_data_record, data_num):
    data_mean_num = data_num // len(data_record)
    keep_num = 0
    
    random.shuffle(data_record['ri_r'])
    ri_r = data_record['ri_r']
    keep_data_record['ri_r'] = ri_r[:data_mean_num]
    keep_num += len(keep_data_record['ri_r'])

    random.shuffle(data_record['ri_y'])
    ri_y = data_record['ri_y']
    keep_data_record['ri_y'] = ri_y[:data_mean_num]
    keep_num += len(keep_data_record['ri_y'])

    random.shuffle(data_record['at_g'])
    at_g = data_record['at_g']
    keep_data_record['at_g'] = at_g[:data_mean_num]
    keep_num += len(keep_data_record['at_g'])

    random.shuffle(data_record['at_r'])
    at_r = data_record['at_r']
    keep_data_record['at_r'] = at_r[:data_mean_num]
    keep_num += len(keep_data_record['at_r'])
    
    random.shuffle(data_record['at_y'])
    at_y = data_record['at_y']
    keep_data_record['at_y'] = at_y[:data_mean_num]
    keep_num += len(keep_data_record['at_y'])

    random.shuffle(data_record['as_g'])
    as_g = data_record['as_g']
    keep_data_record['as_g'] = as_g[:data_mean_num]
    keep_num += len(keep_data_record['as_g'])
    
    random.shuffle(data_record['as_r'])
    as_r = data_record['as_r']
    keep_data_record['as_r'] = as_r[:data_mean_num]
    keep_num += len(keep_data_record['as_r'])

    random.shuffle(data_record['as_y'])
    as_y = data_record['as_y']
    keep_data_record['as_y'] = as_y[:data_mean_num]
    keep_num += len(keep_data_record['as_y'])

    random.shuffle(data_record['empty'])
    empty = data_record['empty']
    keep_data_record['empty'] = empty[:data_mean_num]
    keep_num += len(keep_data_record['empty'])
    
    if keep_num < data_num:
        keep_data_record['at_g'].extend(data_record['at_g'][data_mean_num:  data_mean_num + data_num - keep_num])
    
    return keep_data_record

def save_image(data_maps, save_root):
    os.makedirs(os.path.join(save_root, 'image_71'), exist_ok=True)
    os.makedirs(os.path.join(save_root, 'image_73'), exist_ok=True)

    all_datas = []
    all_values = [value for values in data_maps.values() for value in values]
    for all_value in all_values:
        all_datas.append(all_value)
    save_json_path = os.path.join(save_root, 'calibration.json')
    save_json_info = []
    for all_data in all_datas:
        img_info = dict()
        image_71_name = os.path.basename(all_data[0])
        image_73_name = os.path.basename(all_data[1])
        img_info['image_71'] = image_71_name
        img_info['image_73'] = image_73_name
        dst_image_71 = os.path.join(save_root, 'image_71', image_71_name)
        dst_image_73 = os.path.join(save_root, 'image_73', image_73_name)
        shutil.copy2(all_data[0], dst_image_71)
        shutil.copy2(all_data[1], dst_image_73)
        save_json_info.append(img_info)
    with open(save_json_path, 'w') as json_file:
        json.dump(save_json_info, json_file, indent=4)
    
def main(data_root, json_root, data_num, data_record, keep_data_record, save_root):
    with open(json_root, 'r') as fjson:
        json_infos = json.load(fjson)
    eval_json_infos = json_infos["eval_mdoel"]
    for json_info in eval_json_infos:
        img_floder_name = json_info[0]
        json_floder_name = json_info[1]
        json_path = os.path.join(data_root, img_floder_name, json_floder_name)
        front_img_floder_path = os.path.join(data_root, img_floder_name, 'camera-71')
        short_img_floder_path = os.path.join(data_root, img_floder_name, 'camera-73')
        with open(json_path, 'r') as fjson:
            label_infos = json.load(fjson)
            for label_index, label_info in enumerate(label_infos):
                label_values = list(label_info.items())[0][1]
                seqlabels = label_info['label_info']
                if seqlabels == 'empty':
                    front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                    short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                    data_record['empty'].append([front_img_path, short_img_path])
                    continue
                else:
                    right_label = seqlabels[-1]
                    if right_label == 'yellow':
                        front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                        short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                        data_record['ri_y'].append([front_img_path, short_img_path])
                        continue
                    elif right_label == 'red':
                        front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                        short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                        data_record['ri_r'].append([front_img_path, short_img_path])
                        continue
                    at_label = seqlabels[0] 
                    if at_label == 'yellow':
                        front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                        short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                        data_record['at_y'].append([front_img_path, short_img_path])
                        continue
                    elif at_label == 'red':
                        front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                        short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                        data_record['at_r'].append([front_img_path, short_img_path])
                        continue                  
                    elif at_label == 'green':
                        front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                        short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                        data_record['at_g'].append([front_img_path, short_img_path])
                        continue
                    as_label = seqlabels[2] 
                    if as_label == 'yellow':
                        front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                        short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                        data_record['as_y'].append([front_img_path, short_img_path])
                        continue
                    elif as_label == 'red':
                        front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                        short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                        data_record['as_r'].append([front_img_path, short_img_path])
                        continue                  
                    elif as_label == 'green':
                        front_img_path = os.path.join(front_img_floder_path, label_values[0]['image_71'])
                        short_img_path = os.path.join(short_img_floder_path, label_values[0]['image_73'])
                        data_record['as_g'].append([front_img_path, short_img_path])
                        continue                    
    data_maps = select_data(data_record, keep_data_record, data_num)
    save_image(data_maps, save_root)
    
if __name__ =='__main__':
    data_root =  '/nas_fsd3/wsy/code/mytools/e2e_tlr_data/'
    json_root = '/nas_fsd3/wsy/code/mytools/e2e_tlr_data/label_data_tlr_orin/combine_mdc&orin_2.23.json'
    save_root = '/nas_fsd3/wsy/code/mytools/e2e_tlr_data/calibrationv1'
    os.makedirs(save_root, exist_ok=True)
    data_num = 500
    data_record = dict()
    data_record['empty'] = []
    data_record['at_g'] = []
    data_record['at_r'] = []
    data_record['at_y'] = [] 
    data_record['as_g'] = []
    data_record['as_r'] = []
    data_record['as_y'] = []
    data_record['ri_r'] = []
    data_record['ri_y'] = []
    keep_data_record = dict()
    keep_data_record['empty'] = []
    keep_data_record['at_g'] = []
    keep_data_record['at_r'] = []
    keep_data_record['at_y'] = []
    keep_data_record['as_g'] = []
    keep_data_record['as_r'] = []
    keep_data_record['as_y'] = []
    keep_data_record['ri_r'] = []
    keep_data_record['ri_y'] = []
    main(data_root, json_root, data_num, data_record, keep_data_record, save_root)
