import glob
import sys
import open3d as o3d
import numpy as np


if __name__ == "__main__":
    if (len(sys.argv) != 2):
        print("usage: {} config weight data_path".format(sys.argv[0]))
        sys.exit(0)
    # data_root = '/home/xjw/Desktop/dl_bevfusion_obj/dl_framework_mmdetection3d_Orin/data/hozon'
    data_root= sys.argv[1]
    pcd_list = glob.glob("{}/**/*.pcd".format(data_root), recursive=True)

    for pcd in pcd_list:
        if 'point-cloud-dds' in pcd:
            print(pcd)
            tensor = o3d.t.io.read_point_cloud(pcd)
            point_xyz = tensor.point['positions'].numpy()
            point_intensity = tensor.point['intensity'].numpy()

            if (point_intensity.max() > 1):
                point_intensity = point_intensity / 255.
            
            points = np.concatenate((point_xyz, point_intensity), axis=1)
            points = points.reshape(-1, 4).astype(np.float32)

            bin_path = pcd.replace('.pcd', '.bin')
            points.tofile(bin_path)
