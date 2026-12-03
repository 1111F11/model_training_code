import os
import sys
from mayavi import mlab
import numpy as np
import glob
import time
        

occ_map_color = np.array(
    [
        [128, 128, 128, 255], # other
        [240, 252, 255, 255],  # 0, 路面(Ground), 雪白
        [255, 33, 33, 255],  # 1, 交通栅栏(Fence), 大红
        [240, 194, 57, 255],  # 2, 路沿(RoadSide), 浅黄色
        [0, 229, 0, 255],  # 3, 自然(Nature), 绿色
        [128, 128, 128, 255], # 4, 可忽略(Ignore)
        [80, 97, 109, 255], # 5, 影响行驶其他凸起物, 墨色
        [255, 164, 0, 255], # 0, vehicle, 橙黄
        [141, 75, 187, 255], # 1, pedestrian, 紫色
        [115, 151, 171, 255], # 2, bicyclist, 苍青
        [149, 85, 57, 255], # 3, trafficbarrier, 赭色
    ]
).astype(np.uint8)

voxel_size = [0.3, 0.3, 0.3]
pc_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
self_car_range_size = [4.8, 1.8, 1.8]

def vis(path, points):
    fov_voxels = np.fromfile(path, dtype=np.float32).reshape(-1, 4)

    # fov_voxels[:, 0] = fov_voxels[:, 0]
    # fov_voxels[:, 1] = fov_voxels[:, 1]
    
    fov_voxels = np.concatenate([fov_voxels, points], axis=0)

    figure = mlab.figure(size=(1440, 512), bgcolor=(1, 1, 1))
    plt_plot_fov = mlab.points3d(
        fov_voxels[:, 0],
        fov_voxels[:, 1],
        fov_voxels[:, 2],
        fov_voxels[:, 3],
        colormap="viridis",
        scale_factor=voxel_size[0] - 0.05*voxel_size[0],
        mode="cube",
        opacity=1.0,
        vmin=0,
        vmax=10,
    )

    plt_plot_fov.glyph.scale_mode = "scale_by_vector"
    plt_plot_fov.module_manager.scalar_lut_manager.lut.table = occ_map_color
    # mlab.savefig('mayavi.png', magnification=10)
    
    mlab.show()


if __name__ == "__main__":
    # data_path = "/media/hozon/lidar8t0/projects/perception-explorer/res/occ/occ"
    data_path = "/home/hozon/workspace/dl_framework_mmdetection3d_Orin/tmp"
    bin_paths = glob.glob(f"{data_path}/*.bin")
    bin_paths.sort()

    x = np.linspace(0, self_car_range_size[0], int(self_car_range_size[0] / voxel_size[0])) - self_car_range_size[0] / 2.0
    y = np.linspace(0, self_car_range_size[1], int(self_car_range_size[1] / voxel_size[1])) - self_car_range_size[1] / 2.0
    z = np.linspace(0, self_car_range_size[2], int(self_car_range_size[2] / voxel_size[2]))
    X, Y, Z = np.meshgrid(x, y, z)
    point_x = X[:, :, :, np.newaxis].astype(np.float32)
    point_y = Y[:, :, :, np.newaxis].astype(np.float32)
    point_z = Z[:, :, :, np.newaxis].astype(np.float32)
    point_i = np.zeros(point_x.shape, dtype=np.float32)
    points = np.concatenate([point_x, point_y, point_z, point_i], axis=-1).reshape(-1, 4)

    for path in bin_paths:
        vis(path, points)

