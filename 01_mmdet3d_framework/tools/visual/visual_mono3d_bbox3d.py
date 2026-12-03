import mmcv
from projects.mmdet3d_plugin.utils.visual.show_utils import draw_camera_bbox3d_on_img
from nuscenes.utils.data_classes import Box
import cv2
from pathlib import Path
import os
from pyquaternion import Quaternion
import numpy as np
from nuscenes.utils.geometry_utils import view_points
from projects.mmdet3d_plugin.utils.visual.show_utils import plot_rect3d_on_img
from mmdet3d.core.bbox import CameraInstance3DBoxes
def get_params(image_list):
    params_dict = {}
    for image in image_list:
        id = image['id']
        params_dict.update({id:image})
    return params_dict

def get_anno(annos):
    anno_id = {}
    for anno in annos:
        if anno['image_id'] not in anno_id:
            anno_id[anno['image_id']] = [anno]
        else:
            anno_id[anno['image_id']].append(anno)
    return anno_id

def show_json_image(root_dir, json_file, dst_folder):
    hozon_data = mmcv.load(json_file, 'json')
    categories = hozon_data['categories']
    image_list = hozon_data['images']
    annos = hozon_data['annotations']
    anno_id = get_anno(annos)
    params_dict = get_params(image_list)
    for image_id, annos in anno_id.items():
        image = params_dict[image_id]
        img_name = image['file_name']
        view = image['sensor_name']
        if not Path(root_dir + '/' + img_name).exists():
            continue
        raw_image = cv2.imread(root_dir + '/' + img_name)
        camera_intrinsic = np.array(image['cam_intrinsic'])
        Path(dst_folder, view).mkdir(parents=True, exist_ok=True)
        dst_file = os.path.join(dst_folder, view, Path(img_name).name)
        gt_bboxes_cam3d = []
        for anno in annos:
            bbox_cam3d = anno['bbox_cam3d']
            gt_name = anno['category_name']
            bbox_cam3d_update = bbox_cam3d[:3]+[bbox_cam3d[5], bbox_cam3d[4], bbox_cam3d[3], bbox_cam3d[6] - np.pi/2]
            bbox_cam3d_update = np.array(bbox_cam3d_update).reshape(1, -1)
            gt_bboxes_cam3d.append(bbox_cam3d_update.squeeze())
            
        gt_bboxes_cam3d = np.array(gt_bboxes_cam3d, dtype=np.float32)
        gt_bboxes_cam3d = CameraInstance3DBoxes(
            gt_bboxes_cam3d,
            box_dim=gt_bboxes_cam3d.shape[-1],
            origin=(0.5, 0.5, 0.5))
        pts = gt_bboxes_cam3d.corners
        raw_image = draw_camera_bbox3d_on_img(gt_bboxes_cam3d, raw_image, camera_intrinsic)
        cv2.imwrite(dst_file, raw_image)

if __name__ == '__main__':
    filename='/home/lengjing/Documents/hozon/sensetime/hozon_data.json'
    # root_dir = 'sensetime_data/20221017_82_special_car'
    root_dir = '/home/lengjing/Documents/hozon/sensetime/data'
    folder='20221017_82_special_car_extract'
    subfolder = 'HZ082_20221017_112810'
    save_json_file = subfolder+'.json'
    dst_folder = './visual_box'
    show_json_image(root_dir, save_json_file, dst_folder)