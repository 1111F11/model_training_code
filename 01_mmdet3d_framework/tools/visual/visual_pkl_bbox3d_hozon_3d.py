import numpy as np
import mmcv
import cv2
import json
import pickle
import os
from pathlib import Path


hozon_categories = ('car', 'bus', 'truck', 'bicycle', 'motorcycle', 
    'ridingTricycle', 'ridingMotorcycle',
    'other','smallAlienVehicle','pedestrian','construction',
    'traffic_cone','barrier')

def export_3d_annotation(root_path, info_path, result_path):
    """Export 2d annotation from the info file and raw data.

    Args:
        root_path (str): Root path of the raw data.
        info_path (str): Path of the info file.
        version (str): Dataset version.
        mono3d (bool): Whether to export mono3d annotation. Default: True.
    """
    infos = pickle.load(open(info_path, 'rb'))
    data_list = infos['data_list']

    for data in data_list:
        #import pdb;pdb.set_trace()
        lidar_path = data['lidar_points']['lidar_path']
        objs = data['instances']

        save_bin_path = os.path.join(result_path, 'pcd',str(lidar_path.name))
        os.system('cp {} {}'.format(os.path.join(root_path, str(lidar_path)), save_bin_path))

        save_txt_path = os.path.join(result_path, 'gt',str(lidar_path.name).replace('.bin', '.txt'))
        fp = open(save_txt_path, 'w')
        for obj in objs:
            obj_bbox = obj['bbox_3d']
            cls = obj['bbox_label']
            bbox = "0 0 0 0"
            x = obj_bbox[0]
            y = obj_bbox[1]
            z = obj_bbox[2]
            dz = obj_bbox[3]
            dx = obj_bbox[4]
            dy = obj_bbox[5]
            rot = obj_bbox[6]

            fp.write("{} {} {} {} {} {} {} {} {} {} {} {} {}\n".format(
                cls, 0, 0, 0, bbox,
                dx, dy, dz, x, y, z-dz/2, rot, 0
            ))

        #import pdb;pdb.set_trace()

if __name__ == '__main__':
    # info_path = '/home/lengjing/Documents/code/dl_framework/data/hozon_dataset/pkl/2022_0302_cross_static_baidu_third/2022_0302_cross_static_baidu_third_car_1308_truck_40_bus_36_motorcycle_31_bicycle_11.pkl'
    # info_path = '/home/lengjing/Documents/code/dl_framework/data/nuscenes/nuscenes_infos_train.pkl'
    root_path = '/home/shengmin/Downloads/project/dl_framework_mmdetection3d_Orin_dataing/'
    pkl_name = 'data/hozon_dataset/pkl_new/train_smallvehicle_225_bigvehicle_133_cone_123_pedestrian_1.pkl'
    result_path = '/media/shengmin/dataset8t/res'
    info_path = os.path.join(root_path, pkl_name)
    export_3d_annotation(root_path, info_path, result_path)
