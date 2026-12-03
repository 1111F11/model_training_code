import mmengine
import random
import os

pkl_paths = [
    "/vepfs_for_algorithm_from_nas/nas_occ/huwenbo/occupancy-tools/data/occ_data/pkl/pkl_occ/combine_edge/anno_edge_25d_with_obj/val_smallvehicle_11949_cone_4025_bigvehicle_3692_waterhorse_1261_bicyclist_832.pkl",
    "/vepfs_for_algorithm_from_nas/nas_occ/huwenbo/occupancy-tools/data/occ_data/pkl/pkl_occ/combine_edge/anno_occ_obj_720x256_25d/val_smallvehicle_27723_bigvehicle_8422_cone_8167_bicyclist_3943_bicycle_2607.pkl"
]

def random_select(data_list, nums=100):
    random.shuffle(data_list)
    res_list = []
    for each in data_list:
        lidar_path = str(each["lidar_points"]["lidar_path"])
        # mask_path = str(each["pts_semantic_mask_path"])
        # if not os.path.exists(mask_path):
        #     continue
        if "st-" not in lidar_path:
            res_list.append(each)
            if len(res_list) >= nums:
                return res_list
    return res_list

res_data_list = []
for path in pkl_paths:
    data = mmengine.load(path)
    res_data_list += random_select(data["data_list"])
    
random.shuffle(res_data_list)
converted_data_info = dict(metainfo=data['metainfo'], data_list=res_data_list)
print(len(res_data_list))
output_pkl = "data/occ_data/pure_roadside/test_200.pkl"
mmengine.dump(converted_data_info, output_pkl, 'pkl')

with open("tmp.txt", 'w') as fp:
    for each in res_data_list:
        mask_path = str(each['pts_semantic_mask_path'])
        prefix_path = mask_path.split("/")[2]
        fp.writelines(f"{prefix_path}\n")
data