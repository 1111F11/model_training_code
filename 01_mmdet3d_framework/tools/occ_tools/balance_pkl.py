import mmengine
import random
import os
import json
import numpy as np
import sys

roadside_pkl = "data/occ_data/train_pkl/train_obj_0530/anno_edge_25d_with_obj/train_smallvehicle_256538_bigvehicle_77720_cone_75029_bicyclist_20255_bicycle_19973.pkl"
autolabel_pkl = "data/occ_data/train_pkl/train_obj_0530/anno_occ_autolabel/train_smallvehicle_1291510_cone_547526_bigvehicle_329746_bicycle_204011_bicyclist_173604.pkl"
label_pkl = "data/occ_data/train_pkl/train_obj_0530/anno_occ_obj_720x256_25d/train_smallvehicle_545388_cone_165723_bigvehicle_164562_bicyclist_79688_bicycle_53059.pkl"

# roadside_pkl = "data/occ_data/pure_roadside/val_smallvehicle_62239_cone_23054_bigvehicle_12833_bicycle_11802_pedestrian_8069.pkl"
# autolabel_pkl = roadside_pkl
# label_pkl = roadside_pkl
output_path = "data/occ_data/train_pkl/train_obj_0530/balance_combine/"


def get_top5_name(category_counter, pre_fix):
    category_counter =  sorted(category_counter.items(), key= lambda d:d[1], reverse=True)
    filter_category = dict()
    pkl_name = ''
    for items in category_counter:
        filter_category[items[0]] = items[1]
    for i, key in enumerate(filter_category.keys()):
        if i >=5:
            break
        pkl_name += '{}_{}_'.format(key, filter_category[key])
    pkl_name = pkl_name[:-1]
    pkl_name = '{}_{}'.format(pre_fix, pkl_name)
    return pkl_name

def combine_json(file_list):
    combined_date = []
    combined_category = {}
    frame_nums=0
    for file in file_list:
        file = file.replace(".pkl", ".json")
        with open(file, 'rb') as f:
            data =  json.load(f)
            for date_folder in data['date_folder']:
                combined_date.append(date_folder)
            for key, value in data['category_nums'].items():
                if key not in combined_category:
                    combined_category[key] = int(value)
                else:
                    combined_category[key] += int(value)
            frame_nums += data['frame_nums']
    combined_json = dict(
        date_folder=combined_date,
        category_nums=combined_category,
        frame_nums=frame_nums
    )
    return combined_json

def extend_list(data_list, ratio, num=None):
    if num is not None:
        indices = np.linspace(0, len(data_list) - 1, num).astype(np.int64)
        sample_list = [data_list[i] for i in indices]
        data_list += sample_list
            
    return data_list * ratio


combined_json = combine_json([roadside_pkl, autolabel_pkl, label_pkl])
pkl_name = get_top5_name(combined_json['category_nums'], "train")

roadside_data = mmengine.load(roadside_pkl)
autolabel_data = mmengine.load(autolabel_pkl)
label_data = mmengine.load(label_pkl)

print("roadside: ", len(roadside_data["data_list"]))
print("autolabel_pkl: ", len(autolabel_data["data_list"]))
print("label_pkl: ", len(label_data["data_list"]))

roadside_data_list = extend_list(roadside_data['data_list'], 1, len(autolabel_data["data_list"]) - len(roadside_data["data_list"]))
autolabel_data_list = extend_list(autolabel_data['data_list'], 1)
label_data_list = extend_list(label_data['data_list'], 4)

print("roadside: ", len(roadside_data_list))
print("autolabel_pkl: ", len(autolabel_data_list))
print("label_pkl: ", len(label_data_list))

res_data_list = roadside_data_list + autolabel_data_list + label_data_list
random.shuffle(res_data_list)
print("res_data_list: ", len(res_data_list))
converted_data_info = dict(metainfo=label_data['metainfo'], data_list=res_data_list)

output_pkl = f"{output_path}/{pkl_name}_{len(res_data_list)}.pkl"
mmengine.dump(converted_data_info, output_pkl, 'pkl')

combined_json['frame_nums'] = len(res_data_list)
json_path = output_pkl.replace(".pkl", ".json")
with open(json_path, 'w') as f:
    f.write(json.dumps(combined_json, indent=4))