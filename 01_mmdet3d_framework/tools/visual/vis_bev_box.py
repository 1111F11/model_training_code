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

show_category_mapping = {
    'ridingMotorcycle': 'rM',
    'ridingTricycle':'rT',
    'trafficBarrier': 'tB',
    'roadBarrier': 'rB',
    'ambulance': 'aM',
    'smallAlienVehicle': 'sA',
    'pedestrianRack': 'pedR',
    'tricycle': 'tri',
    'construction': 'const',
    'pedestrian': 'ped',
    'fireTruck': 'fT'
}
show_category_mapping = {'vehicle_car': 'car', #
            'vehicle_truck': 'truck',
            'vehicle_bus': 'bus',
            'vehicle_bicycle': 'bicycle',
            'vehicle_bicycleRack': 'bRack',#自行车集
            'vehicle_motorcycle': 'mcycle',#摩托车
            'vehicle_tricycle': 'tcycle',#三轮车
            'vehicle_ambulance': 'am', #救护车
            'vehicle_construction': 'const', #工程车
            'vehicle_fireTruck': 'fT',
            'vehicle_head': 'head',
            'vehicle_smallAlienVehicle': 'sA',
            'human_pedestrian': 'ped',#行人
            'human_pedestrianRack': 'pR',#行人
            'human_ridingMotorcycle': 'rM',#骑摩托车的人
            'human_ridingTricycle': 'rT',#骑三轮车的人
            'cone_cone': 'cone',#交通锥桶
            'trafficBarrier_trafficBarrier':'tB',#路障
            'trafficBarrier_roadBarrier':'rB',#自动升降柱
            'other_other': 'other',
            'trafficsign_stop': 'stop',
            'trafficsign_slowyield':'slow', 
            'trafficsign_nopass':'nopass', 
            'trafficsign_noentry':'noentry', 
            'trafficsign_noturningleft':'noleft',
            'trafficsign_noturningright':'noright',
            'trafficsign_nogoingstraight':'nostra',
            'trafficsign_noturningaround':'noturn',
            'trafficsign_noovertaking':'noover', 
            'trafficsign_removenoovertaking':'rmnoover', 
            'trafficsign_noparking':'nopark', 
            'trafficsign_nohonking':'nohonk', 
            'trafficsign_maximumspeedlimit':'maxspeed', 
            'trafficsign_minimumspeedlimit':'minspeed', 
            'trafficsign_speedlimitlifted':'speedlimitlift'} # 其他 

class VisualBevBox(object):
    def __init__(self, config, is_load, cam_sort=None, use_raw_shape=False) -> None:
        
        # load predicted results
        self.cam_sort = cam_sort
        self.config = config
        self.use_raw_shape = use_raw_shape
        self.class_names = config.class_names
        self.id2class_map = self.id2class()
        self.class_map2id = self.cat2id()
        self.show_range = config.show_range
        if config.draw_pred:
            if is_load:
                self.res = json.load(open(config.res, 'r'))
            self.draw_pred = True
            print('================== draw_pred')
        else:
            self.res = None
            self.draw_pred = False
        if config.draw_gt:
            print('================== draw_gt')
            self.draw_gt = True
        else:
            self.draw_gt = False
        if config.show_lidar:
            self.show_lidar = True
        else:
            self.show_lidar = False
        self.format = config.format
        self.filter_score_thr = config.filter_score_thr
        self.draw_boxes_indexes_bev = [(0, 1), (1, 2), (2, 3), (3, 0)]
        self.draw_boxes_indexes_img_view = [(0, 1), (1, 2), (2, 3), (3, 0),
                                    (4, 5), (5, 6), (6, 7), (7, 4),
                                    (0, 4), (1, 5), (2, 6), (3, 7)]
        
        # self.obstacle_map_color=  {
        #             -1: (0, 0, 255),
        #             0: (255, 255, 0),
        #             1: (0, 255, 255),
        #             2: (255, 255, 255),
        #             3: (255, 0, 255),
        #             4: (0, 0, 255),
        #             5: (0, 255, 0),
        #             6: (0, 255, 0),
        #             7: (255,0, 0),
        #             8: (255,156, 0),
        #             9: (156,0, 250),}
        
        self.obstacle_map_color=  {
                    -1: (0, 0, 255),
                    0: (255, 255, 0),
                    1: (0, 255, 255),
                    2: (0, 255, 255),
                    3: (0, 255, 255),
                    4: (255, 255, 255),
                    5: (255, 255, 255),
                    6: (255, 255, 255),
                    7: (255, 0, 255),
                    8: (255, 0, 255),
                    9: (0, 255, 0),
                    10: (0, 255, 0),
                    11: (255,0, 0),
                    12: (255,156, 0),
                    13: (156,0, 250),    
                    14: (255,0, 100),
                    15: (100, 0, 250),
                    16: (0,0, 150),}
        
        # prepare save path and medium
        self.vis_dir = config.save_path
        if not os.path.exists(self.vis_dir):
            os.makedirs(self.vis_dir)
        self.vis_frames = []
        print('saving visualized result to %s' % self.vis_dir)
        self.scale_factor = config.scale_factor
        self.scale_factor_img = config.scale_factor_img
        self.canva_size = np.array(config.canva_size).astype(int)
        self.show_range = np.array(config.show_range).astype(int)
        self.scale = np.array([self.canva_size[0] / (2*self.show_range[0]), self.canva_size[1] / (2*self.show_range[1])]) # (x,y)
        self.views, self.img_shape, self.show_rows, self.show_columns = self.choose_dataset_type(config)
        self.sort_index = self.find_sort_index(self.cam_sort)
        
        
        self.set_show_range()
        self.canvas_num = len(self.show_range)
        self.canvas = []
        for i in range(self.canvas_num):
            self.canvas.append(self.init_canvas(self.config, self.show_range[i], draw_self_car=True, draw_mesh=True))
       
        if config.format == 'video':
            fourcc = cv2.VideoWriter_fourcc(*'MP4V')
            self.vout = cv2.VideoWriter(os.path.join(self.vis_dir,
                                                '%s.mp4' % config.video_prefix),
                                fourcc, config.fps, (int(self.img_shape[0] / self.scale_factor * self.show_columns),
                                                int(self.img_shape[1] / self.scale_factor * self.show_rows +
                                                    self.canva_size[1])))
        
        
                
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

    def id2class(self):

        id2class_map = dict()
        for  id, name in enumerate(self.class_names):
            id2class_map[id] = name
        id2class_map[-1] = 'ignore'
        return id2class_map
    
    def cat2id(self):
        # cat2Ids = [
        #     dict(cat_name=self.class_names.index(cat_name))
        #     for cat_name in self.class_names
        # ]
        cat2id = dict()
        for  id, name in enumerate(self.class_names):
            cat2id[name] = id
        cat2id['null'] = -1
        return cat2id
    
    
    def init_canvas(self, config, show_range, draw_self_car, draw_mesh):
        canvas = np.zeros((int(self.canva_size[1]), int(self.canva_size[0]), 3), dtype=np.uint8)
        canvas = draw_scale_meter2(config.interval, canvas, self.canva_size, show_range, draw_self_car, draw_mesh)
        return canvas
        
    def choose_dataset_type(self,config):
        
        if config.dataset_type == 'nusc':
            views = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                    'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
            # img_shape = (1600* self.scale_factor_img,900* self.scale_factor_img) 
            img_shape = config.input_shape
            show_rows = 2
            show_columns = 3
            self.dataset_type = 'nusc'
            self.nviews = 6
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

    def get_box_points(self, boxes, category, scores):
        if len(boxes) == 0:
            corners_lidar = np.zeros((0, 3), dtype=np.float32)
            gravity_center = np.zeros((0, 3), dtype=np.float32)
            scores = np.zeros((0), dtype=np.float32)
            category = np.zeros((0), dtype=np.int32)
        else:
            corners_lidar = boxes.corners.cpu().numpy() #(N,8,3)
            gravity_center = boxes.gravity_center.cpu().numpy() #(N,8,3)
        
            category_filter =[]
            scores_filter = []
            valid_corners_filter = []
            gravity_center_filter = []
            for id in range(len(scores)):
                category_ = self.id2class_map[category[id]]
                if scores[id] > self.filter_score_thr[category_]:
                    category_filter.append(category_)
                    scores_filter.append(scores[id])
                    valid_corners_filter.append(corners_lidar[id])
                    gravity_center_filter.append(gravity_center[id])
            if len(category_filter) == 0:
                corners_lidar = np.zeros((0, 3), dtype=np.float32)
                gravity_center = np.zeros((0, 3), dtype=np.float32)
                scores = np.zeros((0), dtype=np.float32)
                category = np.zeros((0), dtype=np.int32)
            else:
                category = np.stack(category_filter, axis=0)
                scores = np.stack(scores_filter, axis=0)
                corners_lidar = np.stack(valid_corners_filter, axis=0).reshape(-1,3)
                gravity_center = np.stack(gravity_center_filter, axis=0)

        return corners_lidar, category, scores, gravity_center

    def draw_3dboxes_in_image(self,img, corners_lidar, lidar2cam, cam_dist, cam_intrinsic, camera_name, 
                               category=None,global_id=[], gravity_center=None, scores=None, img_aug_matrix=None):
        show_img = img.copy()
        # cam_distort =  infos['cams'][view]['cam_distort']
        # draw instances
        if camera_name == 'front_wide':
            camera_model = 'fisheye'
        else:
            camera_model = 'pinhole'
            
        corners_img, valid = lidar2img(corners_lidar, lidar2cam, cam_dist, cam_intrinsic, camera_model, img_aug_matrix)
        valid = valid.reshape(-1, 8)
        corners_img = corners_img.reshape(-1, 8, 2).astype(np.int32)
        valid_edge_x  = np.logical_and(corners_img[:, :,0] > 0, corners_img[:, :,0] < img.shape[1])
        valid_edge_y = np.logical_and(corners_img[:, :,1] > 0, corners_img[:, :,1] < img.shape[0])
        valid_edge = np.logical_and(valid_edge_x, valid_edge_y)
        valid_edge = np.logical_and(valid_edge, valid)
        # corners_img[:, :,0] = np.clip(corners_img[:, :,0], 0,img.shape[1])
        # corners_img[:, :,1] = np.clip(corners_img[:, :,1], 0,img.shape[0])
        # corners_img_show = corners_img.reshape(-1,8,2)*self.scale_factor_img
        # num_pred = sum(pred_flag==True)
        catids = [self.class_map2id[cat] for cat in category]
        catids = np.array(catids)
        # if show_type == 'pred':
        corners_img_valid = corners_img
        valid_edge_update = valid_edge
        valid_cat_ids = np.array(catids)
        valid_gravity_center = gravity_center
        
        if global_id != []:
            valid_gobal_id = np.array(global_id)
        else:
            valid_gobal_id = []
       
        for aid in range(valid_edge_update.shape[0]):
            for index in self.draw_boxes_indexes_img_view:
                if valid_edge_update[aid, index[0]] and valid_edge_update[aid, index[1]]:
                # if valid[aid,index[0]] and valid[aid, index[1]]:
                    cv2.line(show_img,
                            corners_img_valid[aid, index[0]],
                            corners_img_valid[aid, index[1]],
                            color=self.obstacle_map_color[valid_cat_ids[aid]],
                            thickness=2)
                    # cv2.imwrite('test.jpg', show_img)
            if np.all(valid_edge_update[aid])==True:
                txt_coord = (corners_img_valid[aid][1] + corners_img_valid[aid][2])/2
                # print(category[aid])
                score = scores[aid]
                # if valid_gobal_id != []:
                #     cv2.putText(show_img, 'id: ' +str(valid_gobal_id[aid]).split('_')[-1], (int(txt_coord[0]),int(txt_coord[1])+20), 
                #                 fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=1, fontScale=0.5,
                #                 color=(255,255,255))
                center_line = 'x: %.2f'%valid_gravity_center[aid][0]
                
                # center_line = "x: " + str(gravity_center[aid][0]) + " y: " + str(gravity_center[aid][1]) + " z: " + str(gravity_center[aid][2])
                cv2.putText(show_img, center_line, (int(txt_coord[0]),int(txt_coord[1])+40), 
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=1, fontScale=0.5,
                            color=self.obstacle_map_color[valid_cat_ids[aid]])
                
                cv2.putText(show_img, 's' + str(round(scores[aid],2)), (int(txt_coord[0]),int(txt_coord[1])-20), 
                                fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=1,
                                color=self.obstacle_map_color[valid_cat_ids[aid]])
        
                # draw forward
                lt = corners_img_valid[aid, 5,:]
                rb = corners_img_valid[aid, 7,:]
                cv2.rectangle(show_img, lt, rb, forward_color, thickness=3)
        
        return show_img

    def draw_lidar_points_in_bev(self, lidar_points, canvas, show_range):
        if self.show_lidar:
            if self.dataset_type == 'nusc':
                lidar_points = lidar_points.reshape(-1, 5)[:,:3]
                lidar_points[:, 0] = lidar_points[:, 1] # y <- -y
                lidar_points[:, 1] = -lidar_points[:, 0] # y <- -y
            bev_lidar = show_lidar_points_in_bev2(lidar_points, show_range, self.canva_size, canvas)
        return bev_lidar

    def draw_boxes_in_bev(self, canvas, corners_lidar, scores, category, show_range):
        # draw instances
        canvas_show = canvas.copy()
        corners_lidar = corners_lidar.reshape(-1, 8, 3)
        corners_lidar_tmp = corners_lidar.copy()
        if self.dataset_type == 'nusc':
            corners_lidar_tmp[:, :, 0] = corners_lidar[:, :, 1] # y <- -y
            corners_lidar_tmp[:, :, 1] = -corners_lidar[:, :, 0] # y <- -y
        corners_lidar = corners_lidar_tmp.copy()
        bottom_corners_bev = corners_lidar[:, [0, 3, 7, 4], :2]
        bottom_corners_bev = lidar2img_coord(bottom_corners_bev, show_range, self.canva_size)
                        
        bottom_corners_bev = np.round(bottom_corners_bev).astype(np.int32)
        center_bev = corners_lidar[:, [0, 3, 7, 4], :2].mean(axis=1)
        head_bev = corners_lidar[:, [4, 7], :2].mean(axis=1)
        canter_canvas = lidar2img_coord(center_bev, show_range, self.canva_size)
        center_canvas = canter_canvas.astype(np.int32)
        head_canvas = lidar2img_coord(head_bev, show_range, self.canva_size)
        # head_canvas = (head_bev + show_range) / show_range / 2.0 * self.canva_size
        catids = [self.class_map2id[cat] for cat in category]
        catids = np.array(catids)
        head_canvas = head_canvas.astype(np.int32)
        
        
        for rid in range(corners_lidar.shape[0]):
            # color = self.color_map[int(pred_flag[rid])]
            color = self.obstacle_map_color[catids[rid]]
            for index in self.draw_boxes_indexes_bev:
                cv2.line(canvas_show,
                        bottom_corners_bev[rid, index[0]],
                        bottom_corners_bev[rid, index[1]],
                        [color[0] ,
                        color[1] ,
                        color[2] ],
                        thickness=3)
            cv2.line(canvas_show, center_canvas[rid], head_canvas[rid],
                    [color[0] , color[1] , color[2]],
                    3, lineType=8)
            cv2.putText(canvas_show, 's' + str(round(scores[rid],2)), (center_canvas[rid][0],center_canvas[rid][1]-20), 
                                fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=1,
                                color=(255,255,255))

            cv2.putText(canvas_show, 'c' + str(category[rid]), (center_canvas[rid][0],center_canvas[rid][1]-60), 
                                fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=1,
                                color=(255,255,255))
            
            # if global_id != []:
            #     cv2.putText(canvas, 'id:' + str(global_id[rid]).split('_')[-1], (center_canvas[rid][0],center_canvas[rid][1]-20), 
            #                     fontFace=cv2.FONT_HERSHEY_SIMPLEX, thickness=2, fontScale=1,
            #                     color=(255,255,255))
        return canvas_show
    
    def fuse_image_and_bev(self, imgs, pred_canvas, gt_canvas):
        # fuse image-view and bev
        num_canvas = len(pred_canvas)
        col_space = 100
        img_width = max(self.img_shape[0] * self.show_columns, self.canva_size[0]*2+col_space)
        img = np.zeros((self.img_shape[1] * self.show_rows + num_canvas*self.canva_size[1], img_width, 3),
                    dtype=np.uint8)
        if self.nviews == 6:
            img[:self.img_shape[1], :3 * self.img_shape[0], :] = np.concatenate(imgs[:3], axis=1)
            img[self.img_shape[1]:self.img_shape[1]*2, :self.img_shape[0]*3, :] = np.concatenate(imgs[3:], axis=1)
            img_rows = 2
        if self.nviews == 5:
            img[:self.img_shape[1],:self.img_shape[0]] = imgs[0]
            img[:self.img_shape[1],2*self.img_shape[0]:3*self.img_shape[0]] = imgs[1]
            img[self.img_shape[1]:, :, :] = np.concatenate(imgs[2:], axis=1)
            img_rows = 2
        elif self.nviews == 1:
            img[:self.img_shape[1], :, :] = np.concatenate(imgs[0], axis=1)
        elif self.nviews == 7 and self.dataset_type == 'hozon':
            img[:self.img_shape[1], :4 * self.img_shape[0], :] = np.concatenate(imgs[:4], axis=1)
            img[self.img_shape[1]:self.img_shape[1]*2, :self.img_shape[0]*3, :] = np.concatenate(imgs[4:], axis=1)
            img_rows = 2
        elif self.nviews == 2:
            if len(imgs) == 2:
                img[:self.img_shape[1], :2 * self.img_shape[0], :] = np.concatenate(imgs[:2], axis=1)
                img_rows = 1
            elif len(imgs) == 4:
                img[:self.img_shape[1], :2 * self.img_shape[0], :] = np.concatenate(imgs[:2], axis=1)
                img[:self.img_shape[1], -2 * self.img_shape[0]:, :] = np.concatenate(imgs[2:], axis=1)
                img_rows = 1
            else:
                raise NotImplementedError
        elif self.nviews == 7 and (self.dataset_type == 'argo' or self.dataset_type == 'openlane'):
            img[:self.img_shape[1], :3 * self.img_shape[0], :] = np.concatenate(imgs[:3], axis=1)
            # img[self.img_shape[1]+ self.canva_size[1] *self.scale_factor:self.img_shape[1]*2 + self.canva_size[1] *self.scale_factor, :self.img_shape[0]*2, :] = np.concatenate(imgs[3:5], axis=1)
            # img[self.img_shape[1]*2+ self.canva_size[1] *self.scale_factor:self.img_shape[1]*3 + self.canva_size[1] *self.scale_factor, :self.img_shape[0]*2, :] = np.concatenate(imgs[5:7], axis=1)
            img[self.img_shape[1]:self.img_shape[1]*2, :self.img_shape[0]*4, :] = np.concatenate(imgs[3:7], axis=1)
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

    def write_file(self, filename, img):
        if self.format == 'image':
            
            Path(self.vis_dir, f'{filename}').parent.mkdir(exist_ok=True, parents=True)
            # print(os.path.join(vis_dir, f'{image_file}.jpg'))
            img_h, img_w, c = img.shape
            frame_resize = cv2.resize(img, (int(img_w*0.5), int(img_h*0.5)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(self.vis_dir, f'{filename}.jpg'), frame_resize)
        elif self.format == 'video':
            self.vout.write(img)


    def get_pred_data(self, visual_bev, infos):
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

    def get_gt_data(self, gt_boxes, gt_names):
        if self.draw_gt:
            if len(gt_boxes) == 0:
                corners_lidar_gt = np.zeros((0,3))
                gt_category = []
                gt_boxes = LB(np.array([]))
            else:
                # gt_boxes = \
                #     LB(gt_boxes,
                #     origin=(0.5, 0.5, 0.5))
                gt_category = gt_names.tolist()
            gt_scores = [1 for _ in range(gt_boxes.bev.shape[0])]
        else:
            gt_category = []
            gt_scores = []
            gt_boxes = []

        return gt_boxes, gt_category, gt_scores

    def get_camera_info(self,camera_info):
        camera2lidar = np.eye(4, dtype=np.float32)
        lidar2cam = np.eye(4, dtype=np.float32)
        if 'sensor2lidar_rotation' in camera_info:
            camera2lidar[:3, :3] = camera_info['sensor2lidar_rotation']
            camera2lidar[:3, 3] = camera_info['sensor2lidar_translation']
            lidar2cam = np.linalg.inv(camera2lidar)
        elif 'lidar2sensor_rotation' in camera_info:
            lidar2cam[:3, :3] = camera_info['lidar2sensor_rotation']
            lidar2cam[:3, 3] = camera_info['lidar2sensor_translation']
        if camera_info['cam_distort'].ndim == 2:
            cam_dist = np.array(camera_info['cam_distort'][0]).astype(np.float)
        else:
            cam_dist = np.array(camera_info['cam_distort']).astype(np.float)

        cam_intrinsic = camera_info['cam_intrinsic']
        return lidar2cam, cam_intrinsic, cam_dist
    
    def find_sort_index(self, input_sort):
        if input_sort == None:
            return range(len(self.views))
        else:
            return [input_sort.index(view) for view in self.views]
        
    def run(self, filename, imgs, pred_boxes, pred_category, pred_scores, 
            gt_boxes, gt_category, gt_scores,
            lidar2cams, cam_intrinsics, cam_dists, lidar_path,
            global_id=[], img_aug_matrixs=None):
        # corners_lidar, scores, sort_ids, pred_flag,category, gravity_center, global_id = self.get_box_points(pred_boxes, pred_category, pred_scores, 
        #                                                             gt_boxes, gt_category, gt_scores, global_id)
        pred_corners_lidar,  pred_category, pred_scores, pred_gravity_center= self.get_box_points(pred_boxes, pred_category, pred_scores)
        gt_corners_lidar, gt_category, gt_scores, gt_pred_gravity_center = self.get_box_points(gt_boxes, gt_category, gt_scores)
        show_imgs = []
        canvas_list = []
        for i in range(self.canvas_num):
            canvas_list.append(self.canvas[i].copy())
        bev_canvas = list()
        for i in self.sort_index:
        # for img, view,lidar2cam, cam_dist, cam_intrinsic  in zip(imgs, self.views, lidar2cams, cam_dists, cam_intrinsics):
            img = imgs[i].copy()
            view = self.views[i] 
            lidar2cam = lidar2cams[i]
            cam_dist = cam_dists[i]
            cam_intrinsic = cam_intrinsics[i]
            if cam_dist.shape[0] == 1:
                cam_dist = cam_dist[0]
            img = cv2.resize(img, (self.scale_factor_img*img.shape[1], self.scale_factor_img*img.shape[0]))
            cam_intrinsic[0,:] *= self.scale_factor_img
            cam_intrinsic[1,:] *= self.scale_factor_img
            img_aug_matrix = img_aug_matrixs[i]
            if self.draw_gt and self.draw_pred:
                if len(pred_corners_lidar) != 0:
                    img = self.draw_3dboxes_in_image(img, pred_corners_lidar,lidar2cam, cam_dist, cam_intrinsic, view, 
                                                    pred_category, global_id, pred_gravity_center, pred_scores, img_aug_matrix)
            elif self.draw_gt and not self.draw_pred:
                if len(gt_corners_lidar) != 0:
                    img = self.draw_3dboxes_in_image(img, gt_corners_lidar,lidar2cam, cam_dist, cam_intrinsic, view, 
                                                    gt_category, global_id, gt_pred_gravity_center, gt_scores, img_aug_matrix)
            elif not self.draw_gt and self.draw_pred:
                if len(pred_corners_lidar) != 0:
                    img = self.draw_3dboxes_in_image(img, pred_corners_lidar,lidar2cam, cam_dist, cam_intrinsic, view, 
                                                    pred_category, global_id, pred_gravity_center, pred_scores, img_aug_matrix)
            
            show_imgs.append(img)
        if self.show_lidar:
            if self.dataset_type == 'nusc':
                lidar_points = np.fromfile(lidar_path, dtype=np.float32)
            elif self.dataset_type == 'hozon':  
                pcd = o3d.io.read_point_cloud(lidar_path.replace(".bin",".pcd"))
                lidar_points = np.asarray(pcd.points)
            for i in range(self.canvas_num):
                bev_canvas.append(self.draw_lidar_points_in_bev(lidar_points, canvas_list[i], show_range=self.show_range[i]))
        else:
            for i in range(self.canvas_num):
                bev_canvas.append(canvas_list[i])
        bev_canvas_preds = []
        bev_canvas_gts = []
        if self.draw_gt:
            for i in range(self.canvas_num):
                bev_canvas_gts.append(self.draw_boxes_in_bev(bev_canvas[i], gt_corners_lidar,gt_scores, gt_category, show_range=self.show_range[i]))
        else:
            for i in range(self.canvas_num):
                bev_canvas_gts.append(bev_canvas[i])
        if self.draw_pred:
            for i in range(self.canvas_num):
                bev_canvas_preds.append(self.draw_boxes_in_bev(bev_canvas[i], pred_corners_lidar, pred_scores, pred_category, show_range=self.show_range[i]))
        else:
            for i in range(self.canvas_num):
                bev_canvas_preds.append(bev_canvas[i])
        
        img = self.fuse_image_and_bev(show_imgs, bev_canvas_preds, bev_canvas_gts)
        self.write_file(filename, img)
        return img

def main():
    args = parse_args()
    visual_bev = VisualBevBox(config=args, is_load=True)
        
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
