import shutil
import cv2
import argparse
import os
from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils import HozonData
from pathlib import Path
import numpy as np
from tqdm import tqdm
from crop_resize_img import crop_to_samesize
from utils.file_io import parse_config_json
import cv2
from utils.file_io import read_txt
def undistortSingleImage(image_path, camera_intrinsic_, camera_dist_): 
    input_image = cv2.imread(image_path)
    img_size_ = (input_image.shape[1], input_image.shape[0])
    map1, map2 = cv2.initUndistortRectifyMap(camera_intrinsic_, camera_dist_, None,
                                None, img_size_, cv2.CV_32FC1)
    undistorted_image = cv2.remap(input_image, map1, map2, cv2.INTER_LINEAR)
    return undistorted_image      

def undistortSingleImagefisheye(image_path, camera_intrinsic_, camera_dist_): 
    input_image = cv2.imread(image_path)
    img_size_ = (input_image.shape[1], input_image.shape[0])
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(camera_intrinsic_, camera_dist_, np.eye(3),
                                camera_intrinsic_, img_size_, cv2.CV_32FC1)
    undistorted_image = cv2.remap(input_image, map1, map2, cv2.INTER_LINEAR)        
    return undistorted_image

def undistort_images(data, root_path):
    image_paths = data.image_path_list
    lidar_paths = data.lidar_path
    assert len(image_paths) == len(lidar_paths)
    param_data = data.get_params_data()
    
    dst_path = Path(root_path, 'data_undistort')
    for i in tqdm(range(len(image_paths))):
        src_lidar_path = lidar_paths[i]
        Path(dst_path, '/'.join(src_lidar_path.rsplit('/',3)[1:-1])).mkdir(parents=True, exist_ok=True)
        dst_path_ = Path(dst_path, '/'.join(src_lidar_path.rsplit('/',3)[1:]))
        shutil.copyfile(src_lidar_path, dst_path_)
        for cam_type in data.CAM_SORT_ID:
            src_path = image_paths[i][cam_type]
            dst_path_ = Path(dst_path, '/'.join(src_path.rsplit('/',3)[1:]))
            in_param = param_data['intrinsics'][cam_type]
            cam_dist = param_data['cam_dist'][cam_type]
            
            if cam_type == 'front_wide':
                dst_name = str(dst_path_).split('.')[0] + '.org.jpg'
                src_name = str(src_path).split('.')[0] + '.org.jpg'
                # src_name = str(src_path)
                undistorted_image = undistortSingleImagefisheye(src_name, in_param, cam_dist)
                crop_img = crop_to_samesize(undistorted_image)
                shutil.copyfile(src_name, dst_name)
                cv2.imwrite(str(dst_path_), crop_img)
            else:
                undistorted_image = undistortSingleImage(str(src_path), in_param, cam_dist)
                cv2.imwrite(str(dst_path_), undistorted_image)

def undistort_single_image(data, root_path, date_folder):
    param_data = data.get_params_data()
    filename = '2020-01-18-19-04-14/1579374260_60466796/front_wide_23364_1579374260_33333185.org.jpg'
    # filename = '2020-01-18-19-04-14/1579374268_60228271/front_right_23608_1579374268_100000005.jpg'
    dst_path = Path(root_path, 'data_undistort', date_folder,filename.rsplit('/',1)[0])
    dst_path.mkdir(parents=True, exist_ok=True)
    dst_path = Path(dst_path, filename.rsplit('/',1)[-1])
    src_path = Path(root_path, 'data', date_folder, filename)
    camera_name = filename.rsplit('/',1)[-1].rsplit('_',3)[0]
    
    ex_param = param_data['extrinsics'][camera_name]
    in_param = param_data['intrinsics'][camera_name]
    cam_dist = param_data['cam_dist'][camera_name]
   
    if camera_name == 'front_wide':
        undistortSingleImagefisheye(str(src_path), str(dst_path), in_param, cam_dist)
    else:
        undistortSingleImage(str(src_path), str(dst_path), in_param, cam_dist)
    
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file', help='the dir to save logs and models')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    root_path = args.root_path
    json_file = args.json_file
    # root_path = '/home/lengjing/Documents/code/dl_framework/data/hozon_dataset'
    # txt_file = 'undistort_2022_0902.txt'
    file_path = os.path.join(root_path,'ImageSet',json_file)
    param_dict = parse_config_json(file_path)
    date_folders = param_dict['date_folders']
    filter_mode = param_dict['filter_mode']
    data_folder = param_dict['data_folder']
    nview = param_dict['nview']
    if nview > 7:
        use_front_narrow = True
    else:
        use_front_narrow = False
    for date_folder in date_folders:
        data = HozonData(root_path, date_folder, filter_folder=None, is_test=True, filter_mode='None', \
            param_type='SensorCalibration', param_name=date_folder, data_folder=data_folder,
            change_intrinsic=False,use_front_narrow=use_front_narrow)

        undistort_images(data, root_path)
    
