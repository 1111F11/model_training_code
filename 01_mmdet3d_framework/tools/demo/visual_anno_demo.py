from argparse import ArgumentParser
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v2 import parse_args, HozonData
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v3 import HozonDataV3 as HozonData
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v3ts import HozonDataV3TS as HozonData
from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4 import HozonDataV4 as HozonData
from projects.mmdet3d_plugin.utils.visual.show_detection import show_proj_det_result_meshlab,show_proj_det_result_meshlab2
from tools.visual.vis_bev_general import VisualBev
import mmcv
import cv2
import numpy as np
import os
from tools.visual.visual_utils  import str2bool
def define_config(args):
    args.draw_pred = False
    args.draw_gt = True
    args.show_lidar = args.show_lidar
    args.format = 'image'
    args.save_path = args.show_dir
    args.dataset_type = 'hozon'
    args.show_range = (30, 30)
    args.canva_size = (2000,2000)
    args.interval = 1.0
    args.vis_thresh = 0.0
    
    
def main():
    parser = ArgumentParser()
    parser.add_argument('--root_dir', help='image_folder')
    parser.add_argument('--date_folder', help='image_folder')
    parser.add_argument(
        '--param_name', type=str, default='demo', help='param_folder')
    parser.add_argument(
        '--show_dir', type=str, default='demo', help='dir to save results')
    parser.add_argument(
        '--nviews', type=int, default=7, help='dir to save results')
    parser.add_argument(
        '--scale_factor', type=int, default=2, help='bev or mono3d')
    parser.add_argument(
        '--scale_factor_img', type=int, default=2, help='bev or mono3d')
    parser.add_argument(
        '--canva_size', type=tuple, default=(2000,2000), help='bev or mono3d')
    parser.add_argument(
        '--show_range', type=tuple, default=(50,50), help='bev or mono3d')
    parser.add_argument(
        '--interval', type=int, default=1, help='bev or mono3d')
    parser.add_argument('--show-lidar',
                        type=str2bool,
                        default=True,
                        help='Path to nuScenes dataset')
    args = parser.parse_args()
    
    hozon_data = HozonData(args.root_dir, args.date_folder, filter_folder=None, is_test=False, 
                filter_mode='occlude', param_type='SensorCalibration', param_name=args.param_name, data_folder='data', 
                intrinsic_scale=(0.5, 0.5, 0, 0), nviews=args.nviews, anno_folder_seq=None,use_preprocess=True)
    hozon_data.save_statics_to_file(args.show_dir)
    
    define_config(args)
    visual_bev = VisualBev(config=args, is_load=False, cam_sort=hozon_data.cam_sort_type, use_raw_shape=True)
    
    for i in range(len(hozon_data.image_path_list)):
        # input camera sort: ['23','27','25', '33','26', '28']
        image_paths = hozon_data.get_sort_image_paths(i)
        frame_name = hozon_data.get_frame_name(i)
        lidar2imgs, lidar2cams, cam_intrinsics, cam_dists = hozon_data.get_sort_lidar2cam_img()
        lidar_path = hozon_data.get_lidar_path(i)
        print(lidar_path)
        imgs = []
        for name in image_paths:
            if name == 'None':
                img = np.zeros((1080,1920,3), np.uint8)
            else:
                img = mmcv.imread(name)
            imgs.append(img)
        file_name = frame_name
        pred_boxes = []
        pred_labels = []
        pred_scores = []
        lidar_bboxes_gt, class_bboxes_gt, boxes_token = _demo_mm_gt(hozon_data, i)
        gt_boxes, gt_category, gt_scores = visual_bev.get_gt_data(lidar_bboxes_gt, class_bboxes_gt)
        visual_bev.run(file_name, imgs, pred_boxes, pred_labels, pred_scores, gt_boxes, gt_category, gt_scores,lidar2cams, cam_intrinsics, cam_dists,lidar_path,boxes_token)
   
   
def _demo_mm_gt(data, idx):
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
    gt_names_3d = np.array(names)
    #gt_boxes is : (x,y,z, l, w, h)
    gt_boxes = np.concatenate([locs, dims[:, [1, 0, 2]], rots], axis=1)
    assert len(gt_boxes) == len(
        annotations), f'{len(gt_boxes)}, {len(annotations)}'
    gt_labels_3d = []
    for cat in gt_names_3d:
        if cat in data.CLASSES:
            gt_labels_3d.append(data.CLASSES.index(cat))
        else:
            gt_labels_3d.append(-1)
        # assert cat in self.CLASSES
    gt_labels_3d = np.array(gt_labels_3d)
    return gt_boxes, gt_labels_3d, boxes_token

if __name__ == '__main__':
    main()