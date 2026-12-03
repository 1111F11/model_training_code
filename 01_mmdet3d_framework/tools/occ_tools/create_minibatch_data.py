import mmengine
import random
import os
from pathlib import Path
import glob

def create_data_from_npy(data_root, pkl_file_path, dst_root_path, num):
    pkl_data_dict = mmengine.load(pkl_file_path)
    data_list = random.sample(pkl_data_dict['data_list'], num)
    
    # copy data to dst path
    for idx, data_item in enumerate(data_list):
        print(f"{idx}/{len(data_list)}")
        # npy file
        pts_semantic_mask_path = str(data_item['pts_semantic_mask_path'])
        label_file_path, filename = os.path.split(pts_semantic_mask_path)
        timestamp  = filename.split("_25d.npy")[0]
        files_to_cp = glob.glob(f"{label_file_path}/{timestamp}*")
        
        dst_semantic_mask_path = pts_semantic_mask_path.replace(data_root, dst_root_path)
        dst_semantic_mask_base_path, _ = os.path.split(dst_semantic_mask_path)
        if not os.path.exists(dst_semantic_mask_base_path):
            os.makedirs(dst_semantic_mask_base_path)
        for file in files_to_cp:
            cmd_str = f"cp {file} {dst_semantic_mask_base_path}"
            os.system(cmd_str)
        data_item['pts_semantic_mask_path'] = Path(dst_semantic_mask_path)
        
        lidar_path = str(data_item['lidar_points']['lidar_path'])
        lidar_base_path, filename = os.path.split(lidar_path)
        dst_lidar_base_path = lidar_base_path.replace(data_root, dst_root_path)
        if not os.path.exists(dst_lidar_base_path):
            os.makedirs(dst_lidar_base_path)
        
        cmd_str = f"cp -rf {lidar_base_path}/* {dst_lidar_base_path}/"
        os.system(cmd_str)
        data_item['lidar_points']['lidar_path'] = Path(lidar_path.replace(data_root, dst_root_path))
            
        for img_view, img_dict in data_item['images'].items():
            img_dict['img_path'] = Path(str(img_dict['img_path']).replace(data_root, dst_root_path))
        
    
    # select pkl file and save
    filename = pkl_file_path.split("/")[-1].split(".pkl")[0]
    save_pkl_path = f"{dst_path}/train_pkl"
    if not os.path.exists(save_pkl_path):
        os.makedirs(save_pkl_path)
    save_pkl_file = f"{save_pkl_path}/{filename}_select_{num}.pkl"
    converted_data_info = dict(metainfo=pkl_data_dict['metainfo'], data_list=data_list)
    mmengine.dump(converted_data_info, save_pkl_file, 'pkl')
    
    print("done.")
    
def show_pkl_data(pkl_file):
    pkl_data_dict = mmengine.load(pkl_file)
    data_list = pkl_data_dict['data_list']
    
    all_data_num = 0
    error_data_num = 0
    for data_item in data_list:
        all_data_num += 1
        pts_semantic_mask_path = str(data_item['pts_semantic_mask_path'])
        lidar_path = str(data_item['lidar_points']['lidar_path'])
        if lidar_path == "null":
            continue
        # print(lidar_path)
        # print(pts_semantic_mask_path)
        
        
        npy_bag_name = pts_semantic_mask_path.split("/")[-3]
        npy_name = pts_semantic_mask_path.split("/")[-1].split("_25d")[0]
        
        ld_bag_name = lidar_path.split("/")[-4]
        ld_name = lidar_path.split("/")[-2]
        
        if npy_bag_name != ld_bag_name or npy_name != ld_name:
            error_data_num += 1
            print("=========================================================")
        
        # print(f"npy  : {pts_semantic_mask_path}")
        # print(f"lidar: {lidar_path}")
        
        # for img_view, img_dict in data_item['images'].items():
        #     print(f"{img_view}: {str(img_dict['img_path'])}")
    print(all_data_num, error_data_num)
    
    
if __name__ == "__main__":
    data_root = "data/occ_data/"
    dst_path = "data/mini_data_50/"
    pkl_path = data_root + "trainval_pkl_occ/train_20240412/"
    pkl_filename = "train_smallvehicle_491025_cone_143829_bigvehicle_129454_bicyclist_76561_bicycle_48265.pkl"
    pkl_file_path = pkl_path + pkl_filename
    
    create_data_from_npy(data_root, pkl_file_path, dst_path, 50)
    pkl_filename = "val_smallvehicle_26853_cone_9015_bigvehicle_7587_bicyclist_4337_bicycle_2479.pkl"
    pkl_file_path = pkl_path + pkl_filename
    create_data_from_npy(data_root, pkl_file_path, dst_path, 20)
    
    # pkl_file_path = "data/occ_data/trainval_pkl_occ/train_20240412/train_smallvehicle_491025_cone_143829_bigvehicle_129454_bicyclist_76561_bicycle_48265.pkl"
    # show_pkl_data(pkl_file_path)
