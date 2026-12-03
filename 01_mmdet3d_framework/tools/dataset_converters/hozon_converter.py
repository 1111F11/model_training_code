from __future__ import annotations
import numpy as np
import os.path as osp
import mmcv
from mmengine.utils import track_iter_progress
from pyquaternion import Quaternion
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points
from mmdet3d.structures.bbox_3d.utils  import points_cam2img
from shapely.geometry import MultiPoint, box
from typing import List, Tuple, Union
from collections import OrderedDict
import cv2
# from mmdet3d.core.bbox import LiDARInstance3DBoxes 
# from mmdet3d.core.bbox.structures.box_3d_mode import Box3DMode
# from projects.mmdet3d_plugin.utils.visual.show_utils import draw_lidar_bbox3d_on_img,plot_rect3d_on_img
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils import parse_args, HozonData
from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v2 import parse_args
from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v4 import HozonDataV4 as HozonData
from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_testdata import HozonTestData
from tools.data_utils.hozon_data_script.utils.static import get_sort_category_counter
import json
from pathlib import Path
from mmengine import load, dump
from nuscenes.utils.data_classes import Box
hozon_categories = HozonData.CLASSES

def _fill_trainval_infos(data,is_test=False, dataset_type='HozonDataV4'):
    infos=[]
    # if dataset_type == 'HozonDataObj':
    #     param_data = data.get_params_data()
    for idx in track_iter_progress(list(range(data.get_frame_nums()))):
        if not is_test:
            param_data = data.get_params_data_each(idx)
        else:
            param_data = data.get_params_data()
        lidar_path = data.get_lidar_path(idx)
        time_stamp = data.get_timestamp(idx)
        info_token = data.info_tokens[idx]
        info = {
            'lidar_path': lidar_path,
            'token': info_token,
            'cams': dict(),
            'lidar2ego_translation': np.zeros(3),
            'lidar2ego_rotation':np.array([1.0, 0.0, 0.0, 0.0]), 
            'ego2global_translation': np.zeros(3),
            'ego2global_rotation': np.array([1.0, 0.0, 0.0, 0.0]),
            'timestamp': time_stamp,
        }
        l2e_r = info['lidar2ego_rotation']
        l2e_t = info['lidar2ego_translation']
        e2g_r = info['ego2global_rotation']
        e2g_t = info['ego2global_translation']
        l2e_r_mat = l2e_r
        e2g_r_mat = e2g_r
        # fill other camera info
        camera_types = data.cam_sort_type
        for cam_type in camera_types:
            # get cam info, contain depth image
            image_path = data.get_image_path(idx, cam_type)
            image_token = data.get_image_token(idx, cam_type)
            # image_id = data.get_image_id(idx, cam_type)
            cam_info = obtain_sensor2top(param_data, image_path, l2e_t, l2e_r_mat,
                                        e2g_t, e2g_r_mat, cam_type, time_stamp)
            cam_info['cam_intrinsic']=param_data['intrinsics'][cam_type]
            cam_info['cam_distort']=param_data['cam_distort'][cam_type]
            cam_info['image_token']=image_token
            cam_info['image_id']=image_token
            info['cams'].update({cam_type: cam_info})
            # filename = str(datum_data['timestamp'])

        # obtain annotation
        if not is_test and (dataset_type == 'HozonDataObj' or dataset_type == 'HozonDataObjLane' or dataset_type == 'HozonDataOcc'):
            
            boxes_all = data.get_boxes(idx)
            boxes = []
            for box in boxes_all:
                if isinstance(box, Box):
                    boxes.append(box)
            boxes_token = [b.token for b in boxes]
            annotations = data.get_annotations(idx)[:len(boxes)]
            locs = np.array([b.center for b in boxes]).reshape(-1, 3) #x,y,z
            if len(boxes) == 0:
                dims = np.zeros((0,3))
            else:
                dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)

            rots = np.array([b.orientation.yaw_pitch_roll[0]
                             for b in boxes]).reshape(-1, 1)
            velocity = np.array(
                [(0.0,0.0) for anno in annotations])
            valid_flag = np.array(
                [(anno['num_lidar_pts']) > 0
                 for anno in annotations],
                dtype=bool).reshape(-1)
            names = [b.name for b in boxes]
            names = np.array(names)
            #gt_boxes is : (x,y,z, l, w, h)
            gt_boxes = np.concatenate([locs, dims[:, [1, 0, 2]], rots], axis=1)
            assert len(gt_boxes) == len(
                annotations), f'{len(gt_boxes)}, {len(annotations)}'
            info['gt_boxes'] = gt_boxes
            info['gt_names'] = names
            info['gt_velocity'] = velocity.reshape(-1, 2)
            info['num_lidar_pts'] = np.array(
                [a['num_lidar_pts'] for a in annotations])
            info['valid_flag'] = valid_flag
            info['boxes_token'] = boxes_token
        if not is_test and 'Lane' in dataset_type:
            gt_lanes = data.get_gt_lanes(idx)
            info['gt_line'] = []
            for gt_lane in gt_lanes:
                if not isinstance(gt_lane, Box):
                    info['gt_line'].append(gt_lane)
            # if len(info['gt_line']) == len(gt_lanes):
            #     print('---------------------------------------no boxes  ', info_token)
        if not is_test and "Occ" in dataset_type:
            info['occ_path'] = data.get_occ_path(idx)
        infos.append(info)
    return infos

def _fill_trainval_infos_2d3d(data,is_test=False):
    infos=[]
    param_data = data.get_params_data()
    for idx in track_iter_progress(list(range(data.get_frame_number()))):
        lidar_path = data.get_lidar_path(idx)
        time_stamp = data.get_timestamp(idx)
        info_token = data.info_tokens[idx]
        info = {
            'lidar_path': lidar_path,
            'token': info_token,
            'cams': dict(),
            'lidar2ego_translation': np.zeros(3),
            'lidar2ego_rotation':np.array([1.0, 0.0, 0.0, 0.0]), 
            'ego2global_translation': np.zeros(3),
            'ego2global_rotation': np.array([1.0, 0.0, 0.0, 0.0]),
            'timestamp': time_stamp,
        }
        l2e_r = info['lidar2ego_rotation']
        l2e_t = info['lidar2ego_translation']
        e2g_r = info['ego2global_rotation']
        e2g_t = info['ego2global_translation']
        l2e_r_mat = l2e_r
        e2g_r_mat = e2g_r
        # fill other camera info
        camera_types = data.cam_sort_type
        for cam_type in camera_types:
            # get cam info, contain depth image
            image_path = data.get_image_path(idx, cam_type)
            image_token = data.get_image_token(idx, cam_type)
            # image_id = data.get_image_id(idx, cam_type)
            cam_info = obtain_sensor2top(param_data, image_path, l2e_t, l2e_r_mat,
                                        e2g_t, e2g_r_mat, cam_type, time_stamp)
            cam_info['cam_intrinsic']=param_data['intrinsics'][cam_type]
            cam_info['cam_distort']=param_data['cam_dist'][cam_type]
            cam_info['image_token']=image_token
            cam_info['image_id']=image_token
            info['cams'].update({cam_type: cam_info})
            # filename = str(datum_data['timestamp'])

        # obtain annotation
        if not is_test:
            boxes = data.get_boxes(idx)
            boxes_token = [b.token for b in boxes]
            annotations = data.get_annotations(idx)
            locs = np.array([b.center for b in boxes]).reshape(-1, 3) #x,y,z
            if len(boxes) == 0:
                dims = np.zeros((0,3))
            else:
                dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)

            rots = np.array([b.orientation.yaw_pitch_roll[0]
                             for b in boxes]).reshape(-1, 1)
            velocity = np.array(
                [(0.0,0.0) for anno in annotations])
            valid_flag = np.array(
                [(anno['num_lidar_pts']) > 0
                 for anno in annotations],
                dtype=bool).reshape(-1)
            names = [b.name for b in boxes]
            names = np.array(names)
            #gt_boxes is : (x,y,z, l, w, h)
            gt_boxes = np.concatenate([locs, dims[:, [1, 0, 2]], rots], axis=1)
            assert len(gt_boxes) == len(
                annotations), f'{len(gt_boxes)}, {len(annotations)}'
            info['gt_boxes'] = gt_boxes
            info['gt_names'] = names
            info['gt_velocity'] = velocity.reshape(-1, 2)
            info['num_lidar_pts'] = np.array(
                [a['num_lidar_pts'] for a in annotations])
            info['valid_flag'] = valid_flag
            info['boxes_token'] = boxes_token

            ## Add 2d_box anno
            gt_boxes_2d = data.get_boxes_2d(idx)
            info['gt_boxes_2d'] = gt_boxes_2d
            info['gt_names_2d'] = names

        infos.append(info)
    return infos
        

def obtain_sensor2top(param_data,
                      image_path,
                      l2e_t,
                      l2e_r_mat,
                      e2g_t,
                      e2g_r_mat,
                      cam_type,
                      time_stamp):
    """Obtain the info with RT matric from general sensor to Top LiDAR.

    Args:
        nusc (class): Dataset class in the nuScenes dataset.
        sensor_token (str): Sample data token corresponding to the
            specific sensor type.
        l2e_t (np.ndarray): Translation from lidar to ego in shape (1, 3).
        l2e_r_mat (np.ndarray): Rotation matrix from lidar to ego
            in shape (3, 3).
        e2g_t (np.ndarray): Translation from ego to global in shape (1, 3).
        e2g_r_mat (np.ndarray): Rotation matrix from ego to global
            in shape (3, 3).
        sensor_type (str): Sensor to calibrate. Default: 'lidar'.

    Returns:
        sweep (dict): Sweep information after transformation.
    """
    sweep = {
        'data_path': image_path,
        'type': cam_type,
        'sensor2ego_translation': np.zeros(3),
        'sensor2ego_rotation': np.array([1.0, 0.0, 0.0, 0.0]),
        'ego2global_translation': np.zeros(3),
        'ego2global_rotation': np.array([1.0, 0.0, 0.0, 0.0]),
        'timestamp': time_stamp
    }
    # l2e_r_s = sweep['sensor2ego_rotation']
    # l2e_t_s = sweep['sensor2ego_translation']
    # e2g_r_s = sweep['ego2global_rotation']
    # e2g_t_s = sweep['ego2global_translation']

    # # obtain the RT from sensor to Top LiDAR
    # # sweep->ego->global->ego'->lidar
    # l2e_r_s_mat = l2e_r_s
    # e2g_r_s_mat = e2g_r_s
    # R = (l2e_r_s_mat.T @ e2g_r_s_mat.T) @ (
    #     np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    # T = (l2e_t_s @ e2g_r_s_mat.T + e2g_t_s) @ (
    #     np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    # T -= e2g_t @ (np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
    #               ) + l2e_t @ np.linalg.inv(l2e_r_mat).T

    sweep['lidar2sensor_rotation'] = param_data['extrinsics'][cam_type]['rotation']  # points @ R.T + T
    sweep['lidar2sensor_translation'] = param_data['extrinsics'][cam_type]['translation']
    # sweep['sensor2lidar_rotation'] = sweep['lidar2sensor_rotation'].T  # points @ R.T + T
    # sweep['sensor2lidar_translation'] = -sweep['sensor2lidar_rotation'] @ sweep['lidar2sensor_translation']
    return sweep


def export_2d_annotation(info_path, mono3d=True, nviews=7,pre_fix='train'):
    """Export 2d annotation from the info file and raw data.

    Args:
        root_path (str): Root path of the raw data.
        info_path (str): Path of the info file.
        version (str): Dataset version.
        mono3d (bool): Whether to export mono3d annotation. Default: True.
    """
    if nviews == 7:
        camera_types = ['front_wide', 'front_narrow', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
        image_shape = (1920,1080)
    elif nviews == 6:
        camera_types = ['front_wide', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
        image_shape = (1920,1080)
    elif nviews == 2:
        camera_types = ['front_wide', 'front_narrow']
        image_shape = (1920,1080)
    elif nviews == 1:
        camera_types = ['front_wide']
        image_shape = (1920,1080)
    nusc_infos = mmcv.load(info_path)['infos']
    cat2Ids = [
        dict(id=HozonData.CLASSES.index(cat_name), name=cat_name)
        for cat_name in hozon_categories
    ]
    coco_2d_dict = dict(annotations=[], images=[], categories=cat2Ids)
    anno_id = 0
    for info in mmcv.track_iter_progress(nusc_infos):
        for cam in camera_types:
            cam_info = info['cams'][cam]
            # (height, width, _) = mmcv.imread(cam_info['data_path']).shape
            # (height, width, _) = cv2.imread(cam_info['data_path']).shape
            coco_infos = get_2d_boxes(
                info,
                cam_info,
                # visibilities=['', '1', '2', '3', '4'],
                image_shape=image_shape,
                mono3d=mono3d)
            
            
            coco_2d_dict['images'].append(
                dict(
                    file_name=cam_info['data_path'].split('data/hozon/')[-1],
                    id=cam_info['image_id'],
                    token=cam_info['image_token'],
                    cam2ego_rotation=cam_info['sensor2ego_rotation'],
                    cam2ego_translation=cam_info['sensor2ego_translation'],
                    ego2global_rotation=info['ego2global_rotation'],
                    ego2global_translation=info['ego2global_translation'],
                    lidar2sensor_translation = cam_info['lidar2sensor_translation'],
                    lidar2sensor_rotation = cam_info['lidar2sensor_rotation'],
                    cam_intrinsic=cam_info['cam_intrinsic'],
                    width=image_shape[0],
                    height=image_shape[1]))
            for coco_info in coco_infos:
                if coco_info is None:
                    continue
                # add an empty key for coco format
                coco_info['segmentation'] = []
                coco_info['id'] = anno_id
                coco_2d_dict['annotations'].append(coco_info)
                anno_id += 1
    category_counter = static_2d_category(coco_2d_dict)
    category_counter = get_sort_category_counter(category_counter)
    pkl_name = get_name_from_counter(category_counter)
    if mono3d:
        json_prefix = f'{pkl_name}_mono3d'
    else:
        json_prefix = f'{pkl_name}'
    out_dir = info_path.rsplit('/', 1)[0]
    dump(coco_2d_dict, f'{out_dir}/{pre_fix}_{json_prefix}.coco.json')

def static_2d_category(coco_2d_dict):
    categories = coco_2d_dict['categories']
    category_counter = dict()
    for category in categories:
        category_counter[category['name']] = 0
    for anno in coco_2d_dict['annotations']:
        category_name = anno['category_name']
        if category_name in category_counter:
            category_counter[category_name] += 1
        else:
            assert 'Not support categories'
    return category_counter

def get_2d_boxes( info,
                  cam_info,
                  image_shape,
                  mono3d=True):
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
    camera_intrinsic = cam_info['cam_intrinsic']
    # Get all the annotation with the specified visibilties.

    repro_recs = []

    gt_boxes = info['gt_boxes']
    gt_names = info['gt_names']
    filename = cam_info['data_path']
    image_token = cam_info['image_token']
    boxes_token = info['boxes_token']
    # for debug, visualize 3d box and 2d box
    for gt_bbox,gt_name, box_token in zip(gt_boxes, gt_names,boxes_token):

        # Augment sample_annotation with token information.
        # Get the box in lidar coordinate.
        rotation1 = Quaternion(axis=[0,0,1], radians=float(gt_bbox[6]))
        box = Box(gt_bbox[:3], [gt_bbox[4], gt_bbox[3], gt_bbox[5]], rotation1, name=gt_name, token=box_token)
                    
        # # Move them to the calibrated sensor frame.
        translation = cam_info['lidar2sensor_translation']
        rotation = cam_info['lidar2sensor_rotation']
        
        box.rotate(Quaternion(matrix=rotation,rtol=1e-5, atol=1e-5))
        box.translate(np.array(translation))

        # Filter out the corners that are not in front of the calibrated
        # sensor.
        corners_3d = box.corners()#(3,8)
        in_front = np.argwhere(corners_3d[2, :] > 0).flatten()
        corners_3d = corners_3d[:, in_front]
        
        # Project 3d box to 2d.
        corner_coords = view_points(corners_3d, camera_intrinsic,
                                    True).T[:, :2].tolist()#（8,2)
        # Keep only corners that fall within the image.
        final_coords = post_process_coords(corner_coords,imsize=image_shape)

        # Skip if the convex hull of the re-projected corners
        # does not intersect the image canvas.
        if final_coords is None:
            continue
        else:
            min_x, min_y, max_x, max_y = final_coords

        # Generate dictionary record to be included in the .json file.
        repro_rec = generate_record(gt_name, min_x, min_y, max_x, max_y, image_token, filename)

        # If mono3d=True, add 3D annotations in camera coordinates
        if mono3d and (repro_rec is not None):
            loc = box.center.tolist()

            dim = box.wlh
            dim[[0, 1, 2]] = dim[[1, 2, 0]]  # convert wlh to our lhw
            dim = dim.tolist()

            rot = box.orientation.yaw_pitch_roll[0]
            rot = [-rot]  # convert the rot to our cam coordinate

            velo = [0,0]
            repro_rec['bbox_cam3d'] = loc + dim + rot
            repro_rec['velo_cam3d'] = velo

            center3d = np.array(loc).reshape([1, 3])
            center2d = points_cam2img(
                center3d, camera_intrinsic, with_depth=True) #(1,3)

            repro_rec['center2d'] = center2d.squeeze().tolist()
            # normalized center2D + depth
            # if samples with depth < 0 will be removed
            if repro_rec['center2d'][2] <= 0:
                continue
            
            repro_rec['attribute_name'] = -1
            repro_rec['attribute_id'] = -1
            repro_rec['box_token'] = box_token

        repro_recs.append(repro_rec)

    return repro_recs

def post_process_coords(
    corner_coords: List, imsize: Tuple[int, int] = (1600, 900)
) -> Union[Tuple[float, float, float, float], None]:
    """Get the intersection of the convex hull of the reprojected bbox corners
    and the image canvas, return None if no intersection.

    Args:
        corner_coords (list[int]): Corner coordinates of reprojected
            bounding box.
        imsize (tuple[int]): Size of the image canvas.

    Return:
        tuple [float]: Intersection of the convex hull of the 2D box
            corners and the image canvas.
    """
    polygon_from_2d_box = MultiPoint(corner_coords).convex_hull
    img_canvas = box(0, 0, imsize[0], imsize[1])

    if polygon_from_2d_box.intersects(img_canvas):
        img_intersection = polygon_from_2d_box.intersection(img_canvas)
        intersection_coords = np.array(
            [coord for coord in img_intersection.exterior.coords])

        min_x = min(intersection_coords[:, 0])
        min_y = min(intersection_coords[:, 1])
        max_x = max(intersection_coords[:, 0])
        max_y = max(intersection_coords[:, 1])

        return min_x, min_y, max_x, max_y
    else:
        return None

def generate_record(gt_name, x1: float, y1: float, x2: float, y2: float,
                    sample_data_token: str, filename: str) -> OrderedDict:
    """Generate one 2D annotation record given various informations on top of
    the 2D bounding box coordinates.

    Args:
        ann_rec (dict): Original 3d annotation record.
        x1 (float): Minimum value of the x coordinate.
        y1 (float): Minimum value of the y coordinate.
        x2 (float): Maximum value of the x coordinate.
        y2 (float): Maximum value of the y coordinate.
        sample_data_token (str): Sample data token.
        filename (str):The corresponding image file where the annotation
            is present.

    Returns:
        dict: A sample 2D annotation record.
            - file_name (str): flie name
            - image_id (str): sample data token
            - area (float): 2d box area
            - category_name (str): category name
            - category_id (int): category id
            - bbox (list[float]): left x, top y, dx, dy of 2d box
            - iscrowd (int): whether the area is crowd
    """
    coco_rec = dict()

    coco_rec['file_name'] = filename
    coco_rec['image_id'] = sample_data_token
    coco_rec['area'] = (y2 - y1) * (x2 - x1)

    if gt_name not in HozonData.CLASSES:
        return None
    cat_name = gt_name
    coco_rec['category_name'] = cat_name
    coco_rec['category_id'] = HozonData.CLASSES.index(cat_name)
    coco_rec['bbox'] = [x1, y1, x2 - x1, y2 - y1]
    coco_rec['iscrowd'] = 0

    return coco_rec

def get_name_from_counter(category_counter):
    pkl_name = ''
    for i, key in enumerate(category_counter.keys()):
        if i >=5:
            break
        pkl_name += '{}_{}_'.format(key, category_counter[key])
    pkl_name = pkl_name[:-1]
    return pkl_name

def create_hozon_infos(root_path,
                        out_dir,
                        date_folder,
                        filter_folder=None,
                        filter_mode='None',
                        param_type='SensorCalibration',
                        param_name=None,
                        data_folder='data',
                        is_test=False,
                        nviews=7,
                        intrinsic_scale=None,
                        anno_folder_seq=None,
                        pre_fix='train',
                        version='trainval',
                        folder_mode='sync',
                        use_2d=False,
                        obtain_suffix='resize',
                        dataset_type='HozonData',
                        pc_range=None,
                        use_bezier=False, 
                        bezier_method='bezier_Endpointfixed',
                        bezier_control_points=5):
    # if dataset_type == 'HozonDataV3':
    #     from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v3 import HozonDataV3 as HozonData
    # elif dataset_type == 'HozonData':
    #     from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v2 import HozonData as HozonData
    # elif dataset_type == 'HozonDataV3TS':
    #     from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v3ts import HozonDataV3TS as HozonData
    # elif dataset_type == 'HozonData2d3d':
    #     from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_2d3d import HozonData2d3d
    # elif dataset_type == 'HozonDataV4':
    #     from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4 import HozonDataV4 as HozonData
    # elif dataset_type == 'HozonDataLane':
        # from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4_lane import HozonDataLane as HozonData
        # from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_lane import HozonDataLane as HozonData
    print(' ======================== dataset_type ==============================:', dataset_type)
    if filter_folder == 'None':
        filter_folder = None
    if pre_fix != 'test' or folder_mode == 'sync':
        if not use_2d:
            if dataset_type == 'HozonDataV4':
                from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v4 import HozonDataV4 as HozonData
                hozon_data = HozonData(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode, 
                    param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
                    nviews=nviews, anno_folder_seq=anno_folder_seq, obtain_suffix=obtain_suffix, pc_range=pc_range)
            elif dataset_type == 'HozonDataLane':
                from tools.data_utils.hozon_data_script.data_converter.hozon_data_lane import HozonDataLane as HozonData
                hozon_data = HozonData(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode, 
                    param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
                    nviews=nviews, anno_folder_seq=anno_folder_seq, obtain_suffix=obtain_suffix, pc_range=pc_range,
                    use_bezier=use_bezier,bezier_method=bezier_method, bezier_control_points=bezier_control_points)
            elif dataset_type == 'HozonDataLaneArrow':
                from tools.data_utils.hozon_data_script.data_converter.hozon_data_lane_arrow import HozonDataLaneArrow as HozonData
                hozon_data = HozonData(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode, 
                    param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
                    nviews=nviews, anno_folder_seq=anno_folder_seq, obtain_suffix=obtain_suffix, pc_range=pc_range,
                    use_bezier=use_bezier,bezier_method=bezier_method, bezier_control_points=bezier_control_points)
            elif dataset_type == 'HozonDataLaneArrowSplit':
                # from tools.data_utils.hozon_data_script.data_converter.hozon_data_lane_arrow_split import HozonDataLaneArrowSplit as HozonData
                # from tools.data_utils.hozon_data_script.data_converter.hozon_data_lane_arrow_split_v2_lane import HozonDataLaneArrowSplitV2Lane as HozonData
                # from tools.data_utils.hozon_data_script.data_converter.hozon_data_lane_arrow_split_v3_lane_roadedge import HozonDataLaneArrowSplitV2LaneRoadEdge as HozonData
                from tools.data_utils.hozon_data_script.data_converter.hozon_data_lane_arrow_split_v3_lane_roadedge_point import HozonDataLaneArrowSplitV2LaneRoadEdgePoint as HozonData
                hozon_data = HozonData(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode,
                    param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
                    nviews=nviews, anno_folder_seq=anno_folder_seq, obtain_suffix=obtain_suffix, pc_range=pc_range,
                    use_bezier=use_bezier,bezier_method=bezier_method, bezier_control_points=bezier_control_points)
            elif dataset_type == 'HozonDataObj':
                from tools.data_utils.hozon_data_script.data_converter.hozon_data_obj import HozonDataObj as HozonData
                hozon_data = HozonData(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode, 
                    param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
                    nviews=nviews, anno_folder_seq=anno_folder_seq, obtain_suffix=obtain_suffix)
            elif dataset_type == 'HozonDataObjLane':
                from tools.data_utils.hozon_data_script.data_converter.hozon_data_ob_lane import HozonDataObjLane as HozonData
                hozon_data = HozonData(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode, 
                    param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
                    nviews=nviews, anno_folder_seq=anno_folder_seq, obtain_suffix=obtain_suffix)
            elif dataset_type == 'HozonDataOcc':
                from tools.data_utils.hozon_data_script.data_converter.hozon_data_occ import HozonDataOcc as HozonData
                hozon_data = HozonData(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode, 
                    param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
                    nviews=nviews, anno_folder_seq=anno_folder_seq, obtain_suffix=obtain_suffix)
        else:
            dataset_type == 'HozonData2d3d'
            from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_2d3d import HozonData2d3d
            hozon_data = HozonData2d3d(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode, 
                param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
                nviews=nviews, anno_folder_seq=anno_folder_seq,obtain_suffix=obtain_suffix)
    else:
        hozon_data = HozonTestData(root_path, date_folder, filter_folder,is_test=is_test, filter_mode=filter_mode, 
            param_type=param_type, param_name=param_name, data_folder=data_folder, intrinsic_scale=intrinsic_scale,
            nviews=nviews, anno_folder_seq=anno_folder_seq,obtain_suffix=obtain_suffix)
            
    if not use_2d: 
        train_hozon_infos = _fill_trainval_infos(hozon_data, is_test, dataset_type)
    else:
        train_hozon_infos = _fill_trainval_infos_2d3d(hozon_data, is_test, dataset_type)
    metadata = dict(version=version)
    data = dict(infos=train_hozon_infos, metadata=metadata)
    if is_test:
        pkl_name = date_folder
        category_counter = 0
        frame_nums = hozon_data.get_frame_nums()
        category_counter_polygon=0
        category_counter_point=0
        category_counter_roadedge=0
    else:
        category_counter =  get_sort_category_counter(hozon_data.category_counter)
        pkl_name = get_name_from_counter(category_counter)
        frame_nums = hozon_data.get_frame_nums()
        if 'Lane' in dataset_type:
            category_counter_polygon =  get_sort_category_counter(hozon_data.category_counter_polygon)
            category_counter_point =  get_sort_category_counter(hozon_data.category_counter_point)
            category_counter_roadedge =  get_sort_category_counter(hozon_data.category_counter_roadedge)

    pkl_name = '{}_{}'.format(pre_fix, pkl_name)
    info_path = osp.join(out_dir, pkl_name + '.pkl')
    dump(data, info_path)
    
    folder_list = [Path(out_dir).stem]
    if 'Lane' in dataset_type:
        new_dict = dict(
            date_folder=folder_list,
            category_nums=category_counter,
            category_polygon_nums=category_counter_polygon,
            category_point_nums=category_counter_point,
            category_edge_nums=category_counter_roadedge,
            frame_nums=frame_nums
        )
    else:
        new_dict = dict(
            date_folder=folder_list,
            category_nums=category_counter,
            frame_nums=frame_nums
        )
    dump_to_json(new_dict, out_dir, pkl_name)
    return pkl_name

def dump_to_json(category_counter, root_path, pkl_name):
    json_name = osp.join(root_path, '{}.json'.format(pkl_name))
    with open(json_name, 'w') as f:
        f.write(json.dumps(category_counter, indent=4))

def get_filter_folder(file_txt):
    folder_list = []
    with open(file_txt) as f:
        line_txt = f.readlines()
        for line in line_txt:
            folder_list.append(line.split('\n')[0].split('.')[0])
    return folder_list


if __name__ == '__main__':
    # root_path = './data/baidu2'
    # info_prefix = 'hozon'
    # root_path = './data/toutiao'
    # root_path = './data/baidu2'
    # info_prefix = 'hozon'
    # create_baidu_infos(root_path, info_prefix)
    args = parse_args()
    root_path = args.root_path
    date_folder = args.date_folder
    # root_path = './data/hozon_dataset'
    # date_folder = '2022_0302_cross_static_baidu_third'
    # date_folder = '2022_0302_road_toutiao_small'
    filter_folder = None
    dst_path = args.root_path + '/pkl'
    is_filter=True
    # filter_folder = get_filter_folder(root_path+'/result_' + date_folder + '.txt')
    create_hozon_infos(root_path, dst_path, date_folder, filter_folder,is_filter)
