import os
import cv2
import numpy as np
import json
from random import shuffle

crop_region = None
resize_region = None
mean = None
std = None

def dump(save_name, feature):
    save_feature = feature.astype(np.float32)
    save_feature.tofile(save_name+'.bin')
    

def main(data_root, json_path, save_path_root):
    with open(json_path, 'r') as json_file:
        json_infos = json.load(json_file)
    save_json_path = os.path.join(save_path_root, 'calibrateion_lists.json')
    data_infos = []
    for index, json_info in enumerate(json_infos):
        print(index)
        image_71_path = os.path.join(data_root, 'image_71', json_info['image_71'])
        image_73_path = os.path.join(data_root, 'image_73', json_info['image_73'])
        image_71 = cv2.imread(image_71_path)
        image_73 = cv2.imread(image_73_path)
        crop_image_71 = image_71[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :]
        crop_image_73 = image_73[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :]
        crop_image_71 = (crop_image_71 - mean) / std
        crop_image_73 = (crop_image_73 - mean) / std
        crop_image_71 = crop_image_71.astype(np.float32)
        crop_image_73 = crop_image_73.astype(np.float32)
        resize_image_71 = cv2.resize(crop_image_71, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
        resize_image_73 = cv2.resize(crop_image_73, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
        concatenated_images = np.concatenate((resize_image_71, resize_image_73), axis=0)  # 在列（宽度方向）上拼接
        save_bin_name = json_info['image_71'][:-4]
        save_path = os.path.join(save_path_root, save_bin_name)
        dump(save_path, concatenated_images)
        data_infos.append(save_bin_name)

    with open(save_json_path, 'w') as f:
        json.dump(data_infos, f, indent=4)

    save_txt_path = os.path.join(save_path_root, 'calibrateion_lists.txt')
    with open(save_txt_path, 'w') as file:
        # 遍历列表中的每个数值，并将其写入文件
        for data_info in data_infos:
            file.write(str(data_info)+'.bin,'+ 'query.bin'+ '\n')


if __name__ == '__main__':
    data_root =  "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/mytools/dataset/e2e_tlr_data/calibration"
    json_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/mytools/dataset/e2e_tlr_data/calibration/calibration_small.json"
    save_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/mytools/dataset/e2e_tlr_data/calibration"
    save_folder_name = "tlr_1.20_1920640"
    save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(save_path, exist_ok=True)
    crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]] # y1 y2 x1 x2
    resize_region = [1440, 480]
    mean = np.array([134, 135, 141])
    std = np.array([51, 45, 52])
    main(data_root, json_path, save_path)


