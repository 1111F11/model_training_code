import os, sys
import cv2
import glob
import numpy as np
from pathlib import Path
import open3d as o3d
from matplotlib import cm

def vis_data(data):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="kitti")
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0, origin=[0, 0, 0])
    vis.add_geometry(coord_frame)
    
    pcd = o3d.open3d.geometry.PointCloud()
    pcd.points = o3d.open3d.utility.Vector3dVector(data)
    
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()
    
if __name__ == "__main__":
    for occ_file in glob.glob("data/occ_data/vis/npy/*.npy"):
        print(occ_file)
        filename = occ_file.split("/")[-1].split(".")[0]
        save_file = "data/occ_data/vis/bin/" + filename + ".bin"
        
        data = np.load(occ_file)
        data = data.astype(np.float32)
        data.reshape(-1).tofile(save_file)

        # vis_data(data[:, :3])
    