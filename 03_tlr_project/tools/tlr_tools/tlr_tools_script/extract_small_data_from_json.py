import os
import cv2
import json
import shutil

def copy_data(data_root, data_json_root, save_root):
    with open(data_json_root, 'r') as f:
        val_data_infos = json.load(f)
    
    save_root_71 = os.path.join(save_root, 'camera-71')
    save_root_73 = os.path.join(save_root, 'camera-73')
    os.makedirs(save_root_71, exist_ok=True)
    os.makedirs(save_root_73, exist_ok=True)


    for json_index, json_info in enumerate(val_data_infos):
        seq_infos = json_info['empty']
        for seq_info in seq_infos:
            image_71 = seq_info['image_71']
            image_73 = seq_info['image_73']
            image_71_path = os.path.join(data_root, 'camera-71', image_71)
            image_73_path = os.path.join(data_root, 'camera-73', image_73)
            shutil.copy(image_71_path, save_root_71)
            shutil.copy(image_73_path, save_root_73)

if __name__ == "__main__":
    data_root = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result1/nv_data/v42_1009empty"
    data_json_root = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result1/nv_data/v42_1009empty/v42_1009_empty.json"
    save_root = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result1/nv_data/nv_data_small'
    os.makedirs(save_root, exist_ok=True)
    copy_data(data_root, data_json_root, save_root)
    
    