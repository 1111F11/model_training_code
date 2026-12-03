# Copyright (c) Phigent Robotics. All rights reserved.
import argparse
from distutils.log import info
import json
import pickle
import cv2
import numpy as np
import os
from pyquaternion.quaternion import Quaternion
from mmdet3d.structures import LiDARInstance3DBoxes as LB
import open3d as o3d
import mmcv
from pathlib import Path
import math
from tools.visual.visual_utils import *
from tools.visual.vis_bev_box import VisualBevBox
def parse_args():
    parser = argparse.ArgumentParser(description='Visualize the predicted '
                                                 'result of nuScenes')
    parser.add_argument('--res',
                        default=None,
                        help='Path to the predicted result in json format')
    parser.add_argument('--show-range',
                        nargs='+',
                        type=int,
                        # default=50,
                        help='Range of visualization in BEV')
    parser.add_argument('--canva-size',
                        nargs='+',
                        type=int,
                        # default=1000,
                        help='Size of canva in pixel')
    parser.add_argument('--vis-frames',
                        type=int,
                        default=500,
                        help='Number of frames for visualization')
    parser.add_argument('--scale-factor',
                        type=int,
                        default=4,
                        help='Trade-off between image-view and bev in size of '
                             'the visualized canvas')
    parser.add_argument('--filter_score_thr',
                        type=float,
                        default=0.3,
                        help='Threshold the predicted results')
    parser.add_argument('--draw-gt', action='store_true')
    parser.add_argument('--draw-pred', action='store_true')
    parser.add_argument('--version',
                        type=str,
                        default='val',
                        help='Version of nuScenes dataset')
    parser.add_argument('--root_path',
                        type=str,
                        default='./data/nuscenes',
                        help='Path to nuScenes dataset')
    parser.add_argument('--save_path',
                        type=str,
                        default='./vis',
                        help='Path to save visualization results')
    parser.add_argument(
        '--format',
        type=str,
        default='video',
        choices=['video', 'image'],
        help='The desired format of the visualization result')
    parser.add_argument('--fps',
                        type=int,
                        default=20,
                        help='Frame rate of video')
    parser.add_argument('--video-prefix',
                        type=str,
                        default='vis',
                        help='name of video')
    parser.add_argument('--pkl_path',
                        type=str,
                        default='./data/nuscenes',
                        help='Path to nuScenes dataset')
    parser.add_argument('--dataset_type',
                        type=str,
                        default='nusc',
                        help='Path to nuScenes dataset')
    parser.add_argument('--interval',
                        type=int,
                        default='1',
                        help='Path to nuScenes dataset')
    parser.add_argument('--nviews',
                        type=int,
                        default=6,
                        help='Path to nuScenes dataset')
    parser.add_argument('--show-lidar',
                        type=str2bool,
                        default=True,
                        help='Path to nuScenes dataset')
    args = parser.parse_args()
    return args

pred_gt_color_map = {0: (255, 0, 0),
    1: (0, 0, 255)}
forward_color = (0,0,255)
from palettable.colorbrewer.qualitative import Dark2_4, Set3_12
from palettable.colorbrewer.diverging import PiYG_8, PuOr_8
from palettable.cartocolors.diverging import ArmyRose_7, Earth_7
from palettable.cartocolors.qualitative import Bold_7
from palettable.wesanderson import Moonrise5_6
from palettable.tableau import BlueRed_6

class VisualBevLaneV2(VisualBevBox):
    def __init__(self, config, is_load, cam_sort=None, use_raw_shape=False) -> None:
        

        super().__init__(config, is_load, cam_sort, use_raw_shape)
        self.category_map_color={
            'ped_crossing':(255,0,0),
            'divider':(0,255,0),
            'boundary':(0,0,255)
        }

        self.lane_map_color=  BlueRed_6.colors + Moonrise5_6.colors + ArmyRose_7.colors + Dark2_4.colors + \
             Bold_7.colors + Set3_12.colors + Earth_7.colors +PiYG_8.colors + PuOr_8.colors
        self.fix_num_per_lane = config.fix_num_per_lane

        if config.dataset_type == 'nusc':
            self.map_lane_type_classes = ['divider', 'ped_crossing','boundary']
            self.map_lane_type_classes = ['divider', 'ped_crossing','boundary']

            self.map_lane_shape_classes = []
            self.CLASS2LABEL ={
                'road_divider': 3,
                'lane_divider': 0,
                'ped_crossing': 1,
                'contours': 2,
                'others': -1
            }
        elif config.dataset_type == 'hozon':
            # self.map_lane_type_classes = ['normal', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion', 
            #     'wait_line', 'left_waiting_zone', 'straight_waiting_zone', 'cross_guide_line', 'crosswalk']

            # self.map_lane_type_classes = ['normal','fishbone', 'stop_lane', 'merge_diversion', 'split_diversion']
            # self.map_lane_type_classes = ['normal', 'road_edge', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion', 'ignore']
            # self.map_lane_type_classes = ['merge_diversion', 'split_diversion']
            # self.map_lane_shape_classes = ['single_solid', 'single_dashed', 'double_soild', 'double_dashed', 'double_left_soild', 'double_right_soild', 'other']
            # self.map_lane_shape_classes = ['single_solid', 'single_dashed', 'double_soild', 'double_dashed', 'double_left_soild', 'double_right_soild', 
            #                                 'thick_dashed', 'colored_three_line', 'reversible_line', 'point_line'
            #                                 'other']
            self.map_classes_line = ['normal', 'fishbone', 'stop_line',  'cross_guide_line']
            self.map_classes_polygon = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'no_parking_zone', 'slow_down']
            self.map_classes_point = ['split_point', 'merge_point']

            self.shape_type = ['single_solid', 'single_dashed', 'double_solid', 'double_dashed', 'double_left_solid', 'double_right_solid', 'colored_three_line','thick_dashed','point_line','reversible_line', 'other']
            self.color_type = ['white', 'yellow', 'blue', 'orange', 'red','other']
            self.split_type = ['normal','merge_diversion', 'split_diversion']

            self.map_lane_arrow_classes = ['zhixingjiantou', 'zhixinghuozuozhuan', 'zhixinghuoyouzhuan', 'zhixinghuodiaotou', 'zuozhuan', 
                                        'zuozhuanhuodiaotou', 'zuowanhuoxiangzuoheliu', 'youzhuan', 'youwanhuoxiangyouheliu','zuoyouzhuanwan',
                                        'diaotou', 'jinzhibiaoji', 'jinzhizuowanbiaoji', 'jinzhiyouwanbiaoji', 'jinzhidiaotoubiaoji',
                                        'zhixinghuozuozhuanhuoyouzhuan', 'zhixinghuodiaotouhuozuozhuan', 'youzhuanhuodiaotou', 'renxinghengdaoyugaobiaoshi']
            self.map_lane_split_classes = ['normal','merge_diversion', 'split_diversion']
            self.map_lane_splitpoint_classes = ['split_point', 'merge_point']

            self.map_classes_edge = ['road_edge']
            edge_type=['maluyan', 'pingdiluyan', 'zhuitong', 'shuima', 'weilan']
            self.edge_attrs_dict={
                'edge_type': edge_type
            }
            
        elif config.dataset_type == 'openlane':
            self.map_lane_type_classes = ['centerline']
       
        
        self.id2cat_label = {i: name for i, name in enumerate(self.map_classes_line)}
        self.id2cat_label_polygon = {i: name for i, name in enumerate(self.map_classes_polygon)}
        self.id2cat_label_splitpoint = {i: name for i, name in enumerate(self.map_classes_point)}
        self.id2cat_label_edge = {i: name for i, name in enumerate(self.map_classes_edge)}
        # s
        self.id2cat_shape = {i: name for i, name in enumerate(self.shape_type)}
        # self.id2cat_splitpoint = {i: name for i, name in enumerate(self.map_lane_splitpoint_classes)}
        # self.id2cat_arrow = {i: name for i, name in enumerate(self.map_lane_arrow_classes)}
        # self.id2cat_color = {i: name[:3] for i, name in enumerate(self.map_lane_color_classes)}
        self.id2cat_label.update({-1:'ignore_ignore', -2:'neg_neg'})
        self.id2cat_label_polygon.update({-1:'ignore_ignore', -2:'neg_neg'})
        self.id2cat_label_splitpoint.update({-1:'ignore_ignore', -2:'neg_neg'})
        self.id2cat_shape.update({-1:'ignore_ignore', -2:'neg_neg'})

        self.id2cat_label_edge.update({-1:'ignore_ignore', -2:'neg_neg'})

        self.code_size = config.code_size
        # load predicted results
        self.task_label = {
            'line': self.id2cat_label,
            'polygon': self.id2cat_label_polygon,
            'splitpoint': self.id2cat_label_splitpoint,
            'edge': self.id2cat_label_edge
        }

    def set_show_range(self):
        # self.show_range=[(-30,-15,30,15), (30,-15,90,15),(-90,-15,-30,15)]
        if self.dataset_type == 'argo':
            self.show_range=[(-30,-30,30,30)]
        elif self.dataset_type == 'nusc':
            # self.show_range=[(-30,-15,30,15)]
            self.show_range=[(-50.0,-50.0,50.0,50)]
        elif self.dataset_type == 'hozon':
            # self.show_range=[(0,-15,120,15)]
            # self.show_range=[(-50,-30,120,30)]
            self.show_range = [self.show_range]
        elif self.dataset_type == 'openlane':
            # self.show_range=[(-30,-15,30,15)]
            self.show_range = [(-50,-25,50,25)]

    def init_canvas(self, config, show_range, draw_self_car, draw_mesh):
        canvas = np.zeros((int(self.canva_size[0]), int(self.canva_size[1]), 3), dtype=np.uint8)
        # canvas = np.ones((int(self.canva_size[0]), int(self.canva_size[1]), 3), dtype=np.uint8)
        # canvas = canvas*255
        canvas = draw_scale_meter2(config.interval, canvas, self.canva_size, show_range, draw_self_car, draw_mesh,draw_lane=False)
        return canvas

    def choose_dataset_type(self,config):
        
        if config.dataset_type == 'nusc':
            views = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                    'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
            if self.use_raw_shape:
                img_shape = (1600* self.scale_factor_img,900* self.scale_factor_img)
            else:
                img_shape = (config.input_shape[0]* self.scale_factor_img, config.input_shape[1]* self.scale_factor_img)

            show_rows = 2
            show_columns = 3
            self.dataset_type = 'nusc'
            self.nviews = 6
        if config.dataset_type == 'argo':
            views = ['ring_front_left', 'ring_front_center', 'ring_front_right',
                     'ring_side_left','ring_rear_left', 'ring_side_right', 'ring_rear_right']
            if self.use_raw_shape:
                img_shape = (1600* self.scale_factor_img,900* self.scale_factor_img)
            else:
                img_shape = (config.input_shape[0]* self.scale_factor_img, config.input_shape[1]* self.scale_factor_img)

            show_rows = 2
            show_columns = 4
            self.dataset_type = 'argo'
            self.nviews = 7
        if config.dataset_type == 'openlane':
            views = ['ring_front_left', 'ring_front_center', 'ring_front_right',
                     'ring_side_left','ring_rear_left', 'ring_side_right', 'ring_rear_right']
            if self.use_raw_shape:
                img_shape = (1600* self.scale_factor_img,900* self.scale_factor_img)
            else:
                img_shape = (config.input_shape[0]* self.scale_factor_img, config.input_shape[1]* self.scale_factor_img)

            show_rows = 2
            show_columns = 4
            self.dataset_type = 'openlane'
            self.nviews = 7
        elif config.dataset_type == 'hozon' and config.nviews == 6:
            views =  ['front_left', 'front_wide', 'front_right', 'back_left', 'back', 'back_right']
            if self.use_raw_shape:
                img_shape = (1920* self.scale_factor_img,1080* self.scale_factor_img)
            else:
                img_shape = (config.input_shape[0]* self.scale_factor_img, config.input_shape[1]* self.scale_factor_img)

            show_rows = 2
            show_columns = 3
            self.dataset_type = 'hozon'
            self.nviews = 6
        elif config.dataset_type == 'hozon' and config.nviews == 5:
            views =  ['front_left', 'front_right', 'back_left', 'back', 'back_right']
            if self.use_raw_shape:
                img_shape = (1920* self.scale_factor_img,1080* self.scale_factor_img)
            else:
                img_shape = (config.input_shape[0]* self.scale_factor_img, config.input_shape[1]* self.scale_factor_img)    
            show_rows = 2
            show_columns = 3
            self.dataset_type = 'hozon'
            self.nviews = 5
        elif config.dataset_type == 'hozon' and config.nviews == 1:
            views =  ['front_wide']
            if self.use_raw_shape:
                img_shape = (3840* self.scale_factor_img,2160* self.scale_factor_img)
            else:
                img_shape = (config.input_shape[0]* self.scale_factor_img, config.input_shape[1]* self.scale_factor_img)
            show_rows = 1
            show_columns = 1
            self.dataset_type = 'hozon'
            self.nviews = 1
        elif config.dataset_type == 'hozon' and config.nviews == 2:
            views =  ['front_wide', 'front_narrow']
            if self.use_raw_shape:
                img_shape = (1920* self.scale_factor_img,1080* self.scale_factor_img)
            else:
                img_shape = (config.input_shape[0]* self.scale_factor_img, config.input_shape[1]* self.scale_factor_img)
            show_rows = 1
            show_columns = 2
            self.dataset_type = 'hozon'
            self.nviews = 2
        elif config.dataset_type == 'hozon' and config.nviews == 7:
            views =   ['front_left', 'front_wide', 'front_narrow', 'front_right', 'back_left', 'back', 'back_right']
            # img_shape =  (1920,1080)
            if self.use_raw_shape:
                img_shape =  (1920* self.scale_factor_img,1080* self.scale_factor_img)
            else:
                img_shape = (config.input_shape[0]* self.scale_factor_img, config.input_shape[1]* self.scale_factor_img)
                # img_shape = (1280* self.scale_factor_img, 800* self.scale_factor_img)
            show_rows = 2
            show_columns = 4
            self.dataset_type = 'hozon'
            self.nviews = 7
        else:
            assert "No Support dataset_type"
        return views, img_shape, show_rows, show_columns

    def get_lanes_points(self, pred_lanes, pred_category, pred_scores,pred_attr,
                        num_pts=50, task='line',infer_type='gt'):
        if len(pred_lanes) == 0:
            pred_lanes = np.zeros((0, num_pts, self.code_size), dtype=np.float32)
        else:
            if infer_type == 'gt':
                pred_lanes = pred_lanes[:,0,...]
        # pred_flag = np.ones((len(pred_scores)), dtype=np.bool)
       
        ######### valid box
        valid_ids = []
        valid_category = []
        valid_scores = []
        valid_pts= []
        valid_attr = []
        for id in range(len(pred_scores)):
            category = self.task_label[task][pred_category[id]]
            if category in  self.filter_score_thr:
                thres = self.filter_score_thr[category]
            else:
                thres = 0.4
            if pred_scores[id] > thres:
                valid_category.append(pred_category[id])
                valid_scores.append(pred_scores[id])
                valid_pts.append(pred_lanes[id,...]) #(num_lane, attr)
                if infer_type == 'pred':
                    attr = np.array([pred_attr.attr[i][1][id].cpu().numpy() for i in range(len(pred_attr.attr))])
                else:
                    attr = pred_attr[id].cpu().numpy()
                valid_attr.append(attr)
                # valid_attr.append([pred_lane_shape_category[id], pred_lane_shape_scores[id]])

        if len(valid_category) == 0:
            valid_pts = np.zeros((0, self.fix_num_per_lane, self.code_size), dtype=np.float32)
            valid_attr = np.zeros((0, 2), dtype=np.float32)
            valid_category = np.zeros((0), dtype=np.int32)
            valid_scores = np.zeros((0), dtype=np.int32)
        else:
            valid_pts = np.array(valid_pts)
            valid_attr = valid_attr
            valid_category = np.array(valid_category)
            valid_scores = np.array(valid_scores)
        
        return valid_pts, valid_scores, valid_category, valid_attr
    
    def draw_lanes_in_image(self,img, lane_pts, lidar2cam, cam_dist, cam_intrinsic, camera_name, 
                               category=None,global_id=[], scores=None, img_aug_matrix=None):
        show_img = img.copy()
        # cam_distort =  infos['cams'][view]['cam_distort']
        # draw instances
        if camera_name == 'front_wide':
            camera_model = 'fisheye'
        elif camera_name in ['front_left', 'front_narrow', 'front_right', 'back_left', 'back', 'back_right']:
            camera_model = 'pinhole'
        else:
            camera_model = 'null'
            
        num_lanes, num_pts, dim_pts = lane_pts.shape
        if dim_pts == 2:
            lane_pts_zeros = np.zeros((num_lanes, num_pts, 1))
            lane_pts_3d = np.concatenate((lane_pts, lane_pts_zeros), axis=2)
        else:
            lane_pts_3d = lane_pts
        pts_3d = lane_pts_3d.reshape(-1,3)
        pts_img, valid = lidar2img(pts_3d, lidar2cam, cam_dist, cam_intrinsic, camera_model, img_aug_matrix)
        # pts_img, valid = lidar2img2(pts_3d, lidar2cam, cam_dist, cam_intrinsic, camera_model)
        pts_img = pts_img.reshape(num_lanes, num_pts, 2).astype(np.int32)
        valid = valid.reshape(num_lanes, num_pts)
        
        num_lanes_valid,_,_ = pts_img.shape
        for i in range(num_lanes_valid):
            # color = self.category_map_color[category[i]]
            color = self.lane_map_color[i]
            
            # for pt1,pt2 in zip(lanes_pts_img_valid[i,:-1],lanes_pts_img_valid[i,1:]):
            for j in range(len(pts_img[i])-1):
                if valid[i,j] == False:
                    continue
                pt1 = pts_img[i,j]
                pt2 = pts_img[i,j+1]
                # cv2.line(show_img,pt1, pt2,color=color,thickness=2)
                if (pt1 < 0).any() or (pt2 < 0).any():
                    continue
                if pt1[0] > show_img.shape[1] or pt1[1] > show_img.shape[0] or \
                    pt2[0] > show_img.shape[1] or pt2[1] > show_img.shape[0]:
                    continue
                cv2.line(show_img,pt1, pt2,color=color,thickness=5)
                # cv2.arrowedLine(show_img,pt1, pt2,color=color,thickness=5,tipLength=0.3)
                # cv2.imwrite('show.jpg', show_img)
            for j in range(len(pts_img[i])):
                if valid[i,j] == False:
                    continue
                cv2.circle(show_img,(int(pts_img[i,j,0]), int(pts_img[i,j,1])),2,color,2)
        return show_img


    def draw_lanes_in_bev(self, canvas, lanes_pts, scores, category,lane_attr,show_range,task):
        # draw instances
        canvas_show = canvas.copy()
        num_lanes, num_pts, dim_pts = lanes_pts.shape
        # pts_2d = lanes_pts.reshape(-1,dim_pts)
        lanes_pts_img = lidar2img_coord(lanes_pts, show_range, self.canva_size)
        lanes_pts_img = lanes_pts_img.reshape(num_lanes,num_pts, dim_pts).astype(np.int32)
        lanes_pts_img = lanes_pts_img[:, :, :2]
        num_lanes_valid,_,_ = lanes_pts_img.shape
        for i in range(num_lanes_valid):
            # color = self.color_map[int(pred_flag[rid])]
            # color = self.category_map_color[category[rid]]
            color = self.lane_map_color[i]
            if category[i] == -1:
                continue
            if task == 'line':
                for pt1,pt2 in zip(lanes_pts_img[i,:-1],lanes_pts_img[i,1:]):
                    # cv2.line(canvas_show,pt1, pt2,color=color,thickness=2)
                    cv2.arrowedLine(canvas_show,pt1, pt2,color=color,thickness=5, tipLength=0.3)
                mid_index = int(len(lanes_pts_img[i]) / 2)
                center = lanes_pts_img[i, mid_index]
                if self.task_label[task][category[i]] == 'crosswalk':
                    mid_index = int(len(lanes_pts_img[i]) / 4)
                    center = lanes_pts_img[i, mid_index]
                shape_cat = self.id2cat_shape[lane_attr[i][0]].split('_')
                shape_txt = shape_cat[0][0] + shape_cat[1][0]
                cv2.putText(canvas_show, shape_txt, (int(center[0]), int(center[1])+100), fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=2,
                            color=(0,255,0))
                cv2.putText(canvas_show, self.task_label[task][category[i]][:2], (int(center[0]), int(center[1])), fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=2,
                        color=(0,0,255))
            
                cv2.putText(canvas_show, str(round(scores[i],2)), (int(center[0]), int(center[1])+150), fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=2,
                        color=(0,255,0))
                
            if task == 'polygon':
                for pt1,pt2 in zip(lanes_pts_img[:,:4,:][i,:-1],lanes_pts_img[:,:4,:][i,1:]):
                    cv2.line(canvas_show,pt1, pt2,color=color,thickness=4)
                cv2.line(canvas_show,lanes_pts_img[i,-1], lanes_pts_img[i,0],color=color,thickness=4)
                center = lanes_pts_img[i,0] + 10
                cv2.putText(canvas_show, self.task_label[task][category[i]][:2], (int(center[0]), int(center[1])), fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=1,
                        color=(0,0,255))
                cv2.putText(canvas_show, str(round(scores[i],2)), (int(center[0]), int(center[1])+150), fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=2,
                        color=(0,255,0))

            if task == 'edge':
                color = (0,0,255)
                edge_cat = self.edge_attrs_dict['edge_type'][lane_attr[i][0]][:2]
                mid_index = int(len(lanes_pts_img[i]) / 2)
                center = lanes_pts_img[i, mid_index]
                cv2.putText(canvas_show, edge_cat, (int(center[0]), int(center[1])+100), fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=2,
                            color=(0,255,0))
                cv2.putText(canvas_show, str(round(scores[i],2)), (int(center[0]), int(center[1])+200), fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=2,
                        color=(0,255,0))
                for pt1,pt2 in zip(lanes_pts_img[i,:-1],lanes_pts_img[i,1:]):
                    cv2.line(canvas_show,pt1, pt2,color=color,thickness=6)

            for pt in lanes_pts_img[i]:
                cv2.circle(canvas_show,(int(pt[0]), int(pt[1])),5,color,5)
        return canvas_show

    def get_pred_data_lane_nusc(self, visual_bev, infos):
        if visual_bev.draw_pred:
            pred_res = visual_bev.res['results'][infos['token']]
            #pred box : ([cx, cy, cz, w, l, h, rot], dim=-1), center is (0.5,0.5,0.5)
            pred_boxes = [pred_res[rid]['translation'] + [pred_res[rid]['size'][1],pred_res[rid]['size'][0],pred_res[rid]['size'][2]] +
                        [Quaternion(pred_res[rid]['rotation']).yaw_pitch_roll[0]] + [0,0] for rid in range(len(pred_res))]
            pred_category = [pred_res[rid]['detection_name'] for rid in range(len(pred_res))]
        else:
            pred_boxes = []
            pred_category = []
        if visual_bev.draw_pred:
            pred_scores = [pred_res[rid]['detection_score'] for rid in range(len(pred_res))]
        else:
            pred_scores = []
        return pred_boxes, pred_category, pred_scores

    def get_gt_data_lane(self, gt_lanes, gt_names, gt_split):
        '''
        gt_lanes: (num_lanes, num_pad, num_pts, 2)
        '''
        if self.draw_gt:
            if gt_lanes.shape[0] == 0:
                gt_lanes = np.zeros((0,19,2))
                gt_category = []
            else:
                gt_lanes = gt_lanes[:,0,...]
                gt_category = gt_names.tolist()
                gt_category_split = gt_split.tolist()
            gt_scores = [1 for _ in range(gt_lanes.shape[0])]
        else:
            gt_category = []
            gt_scores = []
            gt_lanes = []

        return gt_lanes, gt_category,gt_category_split, gt_scores
    
    def fuse_image_and_bev(self, pred_imgs, gt_imgs, pred_canvas, gt_canvas):
        # fuse image-view and bev
        num_canvas = len(pred_canvas)
        col_space = 100
        img_width = max(self.img_shape[0] * self.show_columns, self.canva_size[0]*2+col_space)
        img = np.zeros((self.img_shape[1] * self.show_rows + num_canvas*self.canva_size[1], img_width, 3),
                    dtype=np.uint8)
        if self.nviews == 6:
            img[:self.img_shape[1], :3 * self.img_shape[0], :] = np.concatenate(pred_imgs[:3], axis=1)
            img[self.img_shape[1]:self.img_shape[1]*2, :self.img_shape[0]*3, :] = np.concatenate(pred_imgs[3:], axis=1)
            img[:self.img_shape[1], -3 * self.img_shape[0]:, :] = np.concatenate(gt_imgs[:3], axis=1)
            img[self.img_shape[1]:self.img_shape[1]*2, -self.img_shape[0]*3:, :] = np.concatenate(gt_imgs[3:], axis=1)
            img_rows = 2
        if self.nviews == 5:
            img[:self.img_shape[1],:self.img_shape[0]] = pred_imgs[0]
            img[:self.img_shape[1],2*self.img_shape[0]:3*self.img_shape[0]] = pred_imgs[1]
            img[self.img_shape[1]:, :, :] = np.concatenate(pred_imgs[2:], axis=1)
            img_rows = 2
        elif self.nviews == 1:
            img[:self.img_shape[1], :, :] = np.concatenate(pred_imgs[0], axis=1)
        elif self.nviews == 7 and self.dataset_type == 'hozon':
            img[:self.img_shape[1], :4 * self.img_shape[0], :] = np.concatenate(pred_imgs[:4], axis=1)
            img[self.img_shape[1]:self.img_shape[1]*2, :self.img_shape[0]*3, :] = np.concatenate(pred_imgs[4:], axis=1)
            # img[:self.img_shape[1], :4 * self.img_shape[0], :] = np.concatenate(gt_imgs[:4], axis=1)
            # img[self.img_shape[1]:self.img_shape[1]*2, :self.img_shape[0]*3, :] = np.concatenate(gt_imgs[4:], axis=1)
            img_rows = 2
        elif self.nviews == 2:
            if len(pred_imgs) == 2:
                img[:self.img_shape[1], :2 * self.img_shape[0], :] = np.concatenate(pred_imgs[:2], axis=1)
                img_rows = 1
            elif len(pred_imgs) == 4:
                img[:self.img_shape[1], :2 * self.img_shape[0], :] = np.concatenate(pred_imgs[:2], axis=1)
                img[:self.img_shape[1], -2 * self.img_shape[0]:, :] = np.concatenate(pred_imgs[2:], axis=1)
                img_rows = 1
            else:
                raise NotImplementedError
        elif self.nviews == 7 and (self.dataset_type == 'argo' or self.dataset_type == 'openlane'):
            img[:self.img_shape[1], :3 * self.img_shape[0], :] = np.concatenate(pred_imgs[:3], axis=1)
            img[self.img_shape[1]:self.img_shape[1]*2, :self.img_shape[0]*4, :] = np.concatenate(pred_imgs[3:7], axis=1)
            # img[self.img_shape[1]+ self.canva_size[1] *self.scale_factor:self.img_shape[1]*2 + self.canva_size[1] *self.scale_factor, :self.img_shape[0]*2, :] = np.concatenate(imgs[3:5], axis=1)
            # img[self.img_shape[1]*2+ self.canva_size[1] *self.scale_factor:self.img_shape[1]*3 + self.canva_size[1] *self.scale_factor, :self.img_shape[0]*2, :] = np.concatenate(imgs[5:7], axis=1)
            # img[self.img_shape[1]*2:self.img_shape[1]*3, :self.img_shape[0]*2, :] = np.concatenate(imgs[5:7], axis=1)
            img_rows = 2
        
        # img = cv2.resize(img, (int(self.img_shape[0] / self.scale_factor * self.show_columns),
        #                     int(self.img_shape[1] / self.scale_factor * self.show_rows + self.canva_size[1])))
        
        col_start = int((img_width - 2*self.canva_size[0]-col_space)/2)
        # col_start=0
        row_start = int(self.img_shape[1]*img_rows)
        for i in range(num_canvas):
            # col_start += i * self.canva_size[0]
            row_start += i * self.canva_size[1]
            img[row_start:row_start + self.canva_size[1], col_start: col_start + self.canva_size[0], :] = pred_canvas[i]
            img[row_start:row_start + self.canva_size[1], col_start + self.canva_size[0] + col_space: col_start + col_space + self.canva_size[0]*2, :] = gt_canvas[i]
        # row_start = int(self.img_shape[1]*img_rows) + self.canva_size[1]
        # col_start = int((img_width - num_canvas*self.canva_size[0])/2)
        # for i in range(num_canvas):
        #     col_start +=  i * self.canva_size[0]
        #     img[row_start:row_start + self.canva_size[1], col_start: col_start + self.canva_size[0], :] = gt_canvas[i]

        return img
    
    def run(self, filename, imgs, pred_lanes, 
            pred_category, pred_scores, pred_attr, 
            gt_lanes, gt_category, gt_attr,
            lidar2cams, cam_intrinsics, cam_dists, lidar_path,
            global_id=[], num_pts=50, img_aug_matrixs=None,task='lane'):

        if self.draw_pred:
            pred_lanes_lidar, pred_scores, pred_category, pred_attr =self.get_lanes_points(pred_lanes, pred_category, pred_scores,
                            pred_attr, num_pts, task, 'pred')
        if self.draw_gt:
            
            gt_scores = np.ones(len(gt_lanes))
            gt_lanes_lidar, gt_scores, gt_category, gt_attr =self.get_lanes_points(gt_lanes, gt_category,gt_scores,
                            gt_attr ,num_pts, task, 'gt')
        
        show_imgs_pred = []
        show_imgs_gt = []
        canvas_list = []
        for i in range(self.canvas_num):
            canvas_list.append(self.canvas[i].copy())
        
        for i in self.sort_index:
        # for img, view,lidar2cam, cam_dist, cam_intrinsic  in zip(imgs, self.views, lidar2cams, cam_dists, cam_intrinsics):
            img = imgs[i].copy()

            view = self.views[i] 
            lidar2cam = lidar2cams[i]
            cam_dist = cam_dists[i]
            cam_intrinsic = cam_intrinsics[i]
            img_aug_matrix = img_aug_matrixs[i]
            if cam_dist.shape[0] == 1:
                cam_dist = cam_dist[0]
            img = cv2.resize(img, (self.scale_factor_img*img.shape[1], self.scale_factor_img*img.shape[0]))
            cam_intrinsic[0,:] *= self.scale_factor_img
            cam_intrinsic[1,:] *= self.scale_factor_img
            if self.draw_gt and self.draw_pred:
                # pred_img = self.draw_lanes_in_image(img, pred_lanes_lidar,lidar2cam, cam_dist, cam_intrinsic, view, 
                #                             pred_category, global_id, pred_scores)
                gt_img = self.draw_lanes_in_image(img, gt_lanes_lidar, lidar2cam, cam_dist, cam_intrinsic, view, 
                                            gt_category, global_id, gt_scores, img_aug_matrix)
                pred_img = self.draw_lanes_in_image(img, pred_lanes_lidar,lidar2cam, cam_dist, cam_intrinsic, view, 
                                             pred_category, global_id, pred_scores, img_aug_matrix)
            elif self.draw_gt and not self.draw_pred:
                # gt_img = self.draw_lanes_in_image(img, gt_lanes_lidar, lidar2cam, cam_dist, cam_intrinsic, view, 
                #                             gt_category, global_id, gt_scores, img_aug_matrix)
                pred_img = img
                gt_img =img
            elif not self.draw_gt and self.draw_pred:
                pred_img = self.draw_lanes_in_image(img, pred_lanes_lidar,lidar2cam, cam_dist, cam_intrinsic, view, 
                                             pred_category, global_id, pred_scores, img_aug_matrix)
                gt_img = img
            show_imgs_pred.append(pred_img)
            show_imgs_gt.append(gt_img)
        bev_canvas = list()
        if self.dataset_type == 'nusc' and self.draw_pred:
            lanes_lidar_new = pred_lanes_lidar.copy()
            lanes_lidar_new[:,:,0] = pred_lanes_lidar[:,:,1]
            lanes_lidar_new[:,:,1] = -pred_lanes_lidar[:,:,0]
            pred_lanes_lidar = lanes_lidar_new

        if self.dataset_type == 'nusc' and self.draw_gt:
            lanes_lidar_new = gt_lanes_lidar.copy()
            lanes_lidar_new[:,:,0] = gt_lanes_lidar[:,:,1]
            lanes_lidar_new[:,:,1] = -gt_lanes_lidar[:,:,0]
            gt_lanes_lidar = lanes_lidar_new

        
        for i in range(self.canvas_num):
            bev_canvas.append(canvas_list[i])
       
        bev_canvas_preds = []
        bev_canvas_gts = []
        if self.draw_gt:
            for i in range(self.canvas_num):
                bev_canvas_gts.append(self.draw_lanes_in_bev(bev_canvas[i], gt_lanes_lidar, gt_scores, gt_category,gt_attr,self.show_range[i], task))
        else:
            for i in range(self.canvas_num):
                bev_canvas_gts.append(bev_canvas[i])
        if self.draw_pred:
            for i in range(self.canvas_num):
                bev_canvas_preds.append(self.draw_lanes_in_bev(bev_canvas[i], pred_lanes_lidar, pred_scores, pred_category, pred_attr, self.show_range[i], task))
        else:
            for i in range(self.canvas_num):
                bev_canvas_preds.append(bev_canvas[i])
        img = self.fuse_image_and_bev(show_imgs_pred, show_imgs_gt, bev_canvas_preds, bev_canvas_gts)
        # self.write_file(filename, img)
        return img

def main():
    args = parse_args()
    # visual_bev = VisualBevLane(config=args, is_load=True)
    visual_bev = VisualBevLane(config=args, is_load=True, cam_sort=None,use_raw_shape=False)
    print('start visualizing results')
    for dataset, vis_frame  in zip(visual_bev.datasets, visual_bev.vis_frames):
        for infos in mmcv.track_iter_progress(dataset['infos'][:vis_frame]):
            # image view
            imgs = []
            lidar2cams = []
            cam_intrinsics = []
            cam_dists = []
            # draw lidar points
            pred_boxes, pred_category, pred_scores = visual_bev.get_pred_data(visual_bev, infos)
            gt_boxes, gt_category, gt_scores = visual_bev.get_gt_data(infos['gt_boxes'], infos['gt_names'])
            for view in visual_bev.views:
                img = cv2.imread(infos['cams'][view]['data_path'])
                camera_info = infos['cams'][view]
                lidar2cam, cam_intrinsic, cam_dist = visual_bev.get_camera_info(camera_info)
                lidar2cams.append(lidar2cam)
                cam_intrinsics.append(cam_intrinsic)
                cam_dists.append(cam_dist)
                imgs.append(img)
            filename = infos['token']
            visual_bev.run(filename, imgs, pred_boxes, pred_category, pred_scores, gt_boxes, gt_category, gt_scores,lidar2cams, cam_intrinsics, cam_dists, infos['lidar_path'])
        visual_bev.write_file(filename, img)
    if args.format == 'video':
        visual_bev.vout.release()

if __name__=='__main__':
    main()