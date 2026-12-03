import mmengine
import mmcv
from mmengine.fileio import get
import os
import sys
import numpy as np
from tqdm import tqdm
from mmdet3d.models.data_preprocessors.voxelize import VoxelizationByGridShape
import torch
import shutil
import glob

voxel_size = [0.15, 0.15, 8.0]
lidar_point_cloud_range1 = [-1.6, -38.4, -3.0, 152.0, 38.4, 5.0]
voxel_layer=dict(
    max_num_points=32, # change1:20 -> 32
    voxel_size=voxel_size,
    max_voxels=(30000, 40000),
    point_cloud_range=lidar_point_cloud_range1)
voxel_layer = VoxelizationByGridShape(**voxel_layer)

def mask_with_range(pc, pc_range):
    ################## remain points with a spatial range  ##############
    mask = (pc[:, 0] > pc_range[0]) & (pc[:, 0] < pc_range[3]) & \
           (pc[:, 1] > pc_range[1]) & (pc[:, 1] < pc_range[4]) & \
           (pc[:, 2] > pc_range[2]) & (pc[:, 2] < pc_range[5])
    pc = pc[mask]
    return pc

if __name__ == "__main__":
    pkl_file = "data/occ_data/train_pkl/train_obj_0513/anno_occ_obj_720x256_25d/train_smallvehicle_543841_cone_164130_bigvehicle_163503_bicyclist_79199_bicycle_53057.pkl"
    # pkl_file = "data/occ_data/train_pkl/train_obj_0513/anno_occ_with_autoobj/val_smallvehicle_29270_cone_9760_bigvehicle_9481_bicyclist_4432_bicycle_2609.pkl"
    data = mmengine.load(pkl_file)
    
    data_new = []
    delete_num = 0
    for i, item in enumerate(tqdm(data['data_list'])):
        lidar_path = str(item['lidar_points']['lidar_path'])
        if os.path.exists(lidar_path):
            points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)
            points = mask_with_range(points, lidar_point_cloud_range1)
            points_num = len(points)
        else:
            points_num = -1

        if points_num <= 10:
            seq_path, _ = os.path.split(lidar_path)
            if os.path.exists(seq_path):
                shutil.rmtree(seq_path)
            pts_semantic_mask_path = str(item["pts_semantic_mask_path"])
            label_file_path, filename = os.path.split(pts_semantic_mask_path)
            filename = filename.split("_")[0]
            for file in glob.glob("{}/{}*".format(label_file_path, filename)):
                os.remove(file)
            print("delete: {}".format(seq_path))
            delete_num += 1
        else:
            data_new.append(item)
    print(f"delete num: {delete_num}")
    save_path, pkl_filename = os.path.split(pkl_file)
    info_path = "{}/{}_{}.pkl".format(save_path, pkl_filename.split(".")[0], len(data_new))
    mmengine.dump(data_new, info_path)
        # points_tensor = torch.from_numpy(points).to("cuda")
        # print("{}/{}: {}".format(i, len(data['data_list']), lidar_path))
        # res_voxels, res_coors, res_num_points = voxel_layer(points_tensor)