from tools.data_converter.hozon.hozon_data_utils_org import HozonData
import numpy as np
import os.path as osp
import mmcv
from mmdet3d.core.bbox.box_np_ops import points_cam2img
import cv2
import json
from pathlib import Path
from pyquaternion import Quaternion
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points
from tools.data_converter.hozon_converter import post_process_coords,generate_record,plot_3dbox_to_img,lidarbox_to_img
hozon_categories = ('car', 'bus', 'truck', 'bicycle', 'motorcycle', 
    'other','smallAlienVehicle','pedestrian','ridingMotorcycle',
    'traffic_cone','barrier')

def export_2d_annotation(info_path, dst, dataset_type):
    """Export 2d annotation from the info file and raw data.

    Args:
        root_path (str): Root path of the raw data.
        info_path (str): Path of the info file.
        version (str): Dataset version.
        mono3d (bool): Whether to export mono3d annotation. Default: True.
    """
    nusc_infos = mmcv.load(info_path)['infos']
    cat2Ids = [
        dict(id=HozonData.CLASSES.index(cat_name), name=cat_name)
        for cat_name in hozon_categories
    ]
    
    for info in mmcv.track_iter_progress(nusc_infos):
        # for cam in camera_types:
        for cam_type, cam_info in info['cams'].items():
            coco_infos = get_2d_boxes(
                info,
                cam_info,
                dst,
                dataset_type)

def get_2d_boxes( info,
                  cam_info,
                  dst,
                  dataset_type):
    """Get the 2D annotation records for a given `sample_data_token`.

    Args:
        sample_data_token (str): Sample data token belonging to a camera \
            keyframe.
        visibilities (list[str]): Visibility filter.
        mono3d (bool): Whether to get boxes with mono3d annotation.

    Return:
        list[dict]: List of 2D annotation record that belongs to the input
            `sample_data_token`.
    """
    if dataset_type == 'nusc':
        nusc_coord_convert(cam_info)
    camera_intrinsic = cam_info['cam_intrinsic']
    # Get all the annotation with the specified visibilties.
    gt_boxes = info['gt_boxes']
    gt_names = info['gt_names']
    filename = cam_info['data_path']
    # for debug, visualize 3d box and 2d box
    output = cv2.imread(filename)
    output_1 = output.copy()
    output_2 = output.copy()
    # if dataset_type == 'nusc':
    #     name = filename.split('/')[-1].split('.')[0]
    name = filename.split('/')[-1].split('.')[0]
    # dst = 'test_vis_hozon'
    mmcv.mkdir_or_exist(dst)
    
    name1 = dst + '/' + name + '_1.jpg'
    name2 = dst + '/' + name + '_2.jpg'
    # name3 = dst + '/' + name + '_3.jpg'
    if Path(name).stem.split('_')[0]=='23':
        start_coord = (959, 360) #(x,y)
    else:
        start_coord = (0,0)
    for gt_bbox,gt_name in zip(gt_boxes, gt_names):

        # Augment sample_annotation with token information.
        # Get the box in lidar coordinate.
        rotation1 = Quaternion(axis=[0,0,1], radians=float(gt_bbox[6]))
        box = Box(gt_bbox[:3], [gt_bbox[4], gt_bbox[3], gt_bbox[5]], rotation1, name=gt_name)
                    
        # # Move them to the calibrated sensor frame.
        translation = cam_info['lidar2sensor_translation']
        rotation = cam_info['lidar2sensor_rotation']
        
        # for debug
        output_1 = lidarbox_to_img(cam_info, gt_bbox, output_1)
        cv2.imwrite(name1, output_1)
        #

        box.rotate(Quaternion(matrix=rotation))
        box.translate(np.array(translation))

        # Filter out the corners that are not in front of the calibrated
        # sensor.
        corners_3d = box.corners()#(3,8)
        in_front = np.argwhere(corners_3d[2, :] > 0).flatten()
        corners_3d = corners_3d[:, in_front]
        
        # Project 3d box to 2d.
        corner_coords = view_points(corners_3d, camera_intrinsic,
                                    True).T[:, :2].tolist()#（8,2)
        output_1 = plot_3dbox_to_img(output_1, corner_coords,start_coord) #（8,2
        cv2.imwrite(name1, output_1)
        # Keep only corners that fall within the image.
        final_coords = post_process_coords(corner_coords)

        # Skip if the convex hull of the re-projected corners
        # does not intersect the image canvas.
        if final_coords is None:
            continue
        else:
            min_x, min_y, max_x, max_y = final_coords
        
        # for deug, visulize box
        min_x = min_x - start_coord[0]
        max_x = max_x - start_coord[0]
        min_y = min_y - start_coord[1]
        max_y = max_y - start_coord[1]
        cv2.rectangle(output_2, (int(min_x),int(min_y)), (int(max_x), int(max_y)), (255,0,0), thickness=5)
        cv2.imwrite(name2, output_2)
        #
        
        loc = box.center.tolist()

        dim = box.wlh
        dim[[0, 1, 2]] = dim[[1, 2, 0]]  # convert wlh to our lhw
        dim = dim.tolist()

        rot = box.orientation.yaw_pitch_roll[0]
        rot = [-rot]  # convert the rot to our cam coordinate

        center3d = np.array(loc).reshape([1, 3])
        center2d = points_cam2img(
            center3d, camera_intrinsic, with_depth=True) #(1,3)

        # cv2.circle(output_3, (int(center2d[0,0]), int(center2d[0,0])), 5, (0,0,255), 5)
        # cv2.imwrite(name3, output_3)

def nusc_coord_convert(cam_info):
    lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
    lidar2cam_t = cam_info[
        'sensor2lidar_translation'] @ lidar2cam_r.T
    # lidar2cam_rt = np.eye(4)
    # lidar2cam_rt[:3, :3] = lidar2cam_r.T
    # lidar2cam_rt[3, :3] = -lidar2cam_t

    cam_info['lidar2sensor_translation'] = -lidar2cam_t
    cam_info['lidar2sensor_rotation'] = lidar2cam_r

if __name__ == '__main__':
    # info_path = '/home/lengjing/Documents/code/dl_framework/data/hozon_dataset/pkl/2022_0302_cross_static_baidu_third/2022_0302_cross_static_baidu_third_car_1308_truck_40_bus_36_motorcycle_31_bicycle_11.pkl'
    info_path = '/home/lengjing/Documents/code/dl_framework/data/nuscenes/nuscenes_infos_train.pkl'
    dst_root = 'gt_box'
    data_name = 'nuscenes_infos_train'
    dst_path = dst_root + '/' + data_name
    dataset_type = 'nusc'
    export_2d_annotation(info_path, dst_path, dataset_type)
