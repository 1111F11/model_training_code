from tools.data_converter.hozon.hozon_data_utils import HozonData
import numpy as np
import mmcv
from mmdet3d.core.bbox.box_np_ops import points_cam2img
import cv2
import json
from pathlib import Path
from pyquaternion import Quaternion
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points
from tools.data_converter.hozon_converter import post_process_coords,generate_record,plot_3dbox_to_img,lidarbox_to_img
from projects.mmdet3d_plugin.utils.distort import add_distortion
hozon_categories = ('car', 'bus', 'truck', 'bicycle', 'motorcycle', 
    'ridingTricycle', 'ridingMotorcycle',
    'other','smallAlienVehicle','pedestrian','construction',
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

def undistort_img(img, K, D):
    # I = np.eye(3, 3, cv2.CV_32FC1)
    # cv::Mat mapX, mapY
    # cv::Mat outImg = cv::Mat(img.size(), CV_32FC3);
    # cameraMatrix, distCoeffs, R, newCameraMatrix, size, m1type, map1=..., map2=
    mapX, mapY = cv2.initUndistortRectifyMap(K, D, None, None, (img.shape[1], img.shape[0]), cv2.CV_32FC1)
    undistort_ = cv2.remap(img, mapX, mapY, cv2.INTER_LINEAR)
    return undistort_
    
def distort_point(pts, camera_type, K, D):
    # camera_type = camera_file.split()
    if camera_type == 'front_wide':
        camera_model = 'fisheye'
    else:
        camera_model = 'pinhole'
        # camera_model = 'null'
    pt_distorts = []
    for i in range(pts.shape[1]):
        pt_distort = add_distortion(camera_model, pts[:,i], K, D)
        pt_distorts.append(pt_distort)
    return pt_distorts
    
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
    camera_distort = cam_info['cam_distort']
    # Get all the annotation with the specified visibilties.
    gt_boxes = info['gt_boxes']
    gt_names = info['gt_names']
    filename = cam_info['data_path']
    # K = cam_info[]
    # for debug, visualize 3d box and 2d box
    output = cv2.imread(filename)
    # output = undistort_img(output, camera_intrinsic, camera_distort)
    # cv2.imwrite('test_undist.jpg', output_)
    # cv2.imwrite('test_org.jpg', output)
    output_1 = output.copy()
    output_2 = output.copy()
    # if dataset_type == 'nusc':
    #     name = filename.split('/')[-1].split('.')[0]
    # name = filename.split('/')[-1].split('.')[0]
    folder_name =Path(filename.rsplit('/', 3)[1:][0],filename.rsplit('/', 3)[1:][1])
    name = Path(filename).stem
    camera_type = name.rsplit('_',3)[0]
    Path(dst, folder_name).mkdir(parents=True, exist_ok=True)
    # name1 = dst + '/' + name + '_1.jpg'
    # name2 = dst + '/' + name + '_2.jpg'
    name = str(Path(dst, folder_name, Path(filename).name))
    name_undistort = str(Path(dst, folder_name, Path(filename).stem + '_undistort.jpg'))
    # name3 = dst + '/' + name + '_3.jpg'
    # if Path(name).stem.split('_')[0]=='23':
    #     start_coord = (959, 360) #(x,y)
    # else:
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
        # output_1 = lidarbox_to_img(cam_info, gt_bbox, output_1)
        # cv2.imwrite(name1, output_1)
        #
        # rotation_T = rotation.T
        # rotation_inv = np.linalg.inv(rotation)
        # diff = rotation_T - rotation_inv
        # print('diff: ', diff)
        # is_close = np.isclose(np.dot(rotation, rotation.conj().transpose()), np.eye(3), rtol=1e-5, atol=1e-5)
        # is_close2 = np.isclose(np.linalg.det(rotation), 1.0)
        box.rotate(Quaternion(matrix=rotation,rtol=1e-5, atol=1e-5))
        box.translate(np.array(translation))

        # Filter out the corners that are not in front of the calibrated
        # sensor.
        corners_3d = box.corners()#(3,8)
        in_front = np.argwhere(corners_3d[2, :] > 0).flatten()
        if len(in_front)==0:
            continue
        corners_3d = corners_3d[:, in_front]
        
        # Project 3d box to 2d.
        corner_coords_ = view_points(corners_3d, camera_intrinsic,
                                    True).T[:, :2].tolist()#（8,2)
        # for corner_coord in corner_coords_:#(3,8)
        #     corner_coord[0] = np.clip(corner_coord[0], -200, output.shape[1] + 100)
        #     corner_coord[1] = np.clip(corner_coord[1], -200, output.shape[0] + 100)
                
       
        output_2 = plot_3dbox_to_img(output_2, corner_coords_,start_coord)
        cv2.imwrite(name_undistort, output_2)
        # for corner_coord in corners_3d:#(3,8)
        #     corner_coord[0] = np.clip(corner_coord[0], -200, output.shape[1] + 100)
        #     corner_coord[1] = np.clip(corner_coord[1], -200, output.shape[0] + 100)
        corner_coords = distort_point(corners_3d, camera_type, camera_intrinsic, camera_distort[0])#(8,3)
        for corner_coord in corner_coords:#(3,8)
            corner_coord[0] = np.clip(corner_coord[0], -200, output.shape[1] + 100)
            corner_coord[1] = np.clip(corner_coord[1], -200, output.shape[0] + 100)
                
        output_1 = plot_3dbox_to_img(output_1, corner_coords,start_coord)
        cv2.imwrite(name, output_1)
        # Keep only corners that fall within the image.
        final_coords = post_process_coords(corner_coords)

        # Skip if the convex hull of the re-projected corners
        # does not intersect the image canvas.
        if final_coords is None:
            continue
        else:
            min_x, min_y, max_x, max_y = final_coords
        
        # for deug, visulize box
        # min_x = min_x - start_coord[0]
        # max_x = max_x - start_coord[0]
        # min_y = min_y - start_coord[1]
        # max_y = max_y - start_coord[1]
        # cv2.rectangle(output_2, (int(min_x),int(min_y)), (int(max_x), int(max_y)), (255,0,0), thickness=5)
        # cv2.imwrite(name2, output_2)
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
    # info_path = '/home/lengjing/Documents/code/dl_framework/data/nuscenes/nuscenes_infos_train.pkl'
    root_path = '/home/lengjing/Documents/code/dl_framework/data/hozon_dataset'
    # date_name = 'gt_box'
    dst_root = '/home/lengjing/Documents/code/dl_framework/gt_box'
    date_name = '2022_0804_87_driving_lidar'
    pkl_name = '2022_0804_87_driving_lidar_car_475_truck_206_construction_63_ridingTricycle_15_ridingMotorcycle_4.pkl'
    import os
    info_path = os.path.join(root_path, 'pkl', date_name, pkl_name)
    dst_path = os.path.join(dst_root, date_name)
    Path(dst_path).mkdir(exist_ok=True, parents=True)
    dataset_type = 'hozon'
    export_2d_annotation(info_path, dst_path, dataset_type)
