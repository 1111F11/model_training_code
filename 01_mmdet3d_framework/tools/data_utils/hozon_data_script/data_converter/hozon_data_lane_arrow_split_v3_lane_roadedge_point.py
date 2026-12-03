'''
Description: Add point type
version: V3.0
Author: lengjing
Date: 2023-11-03 14:33:16
LastEditors: lengjing
LastEditTime: 2023-11-08 18:38:31
FilePath: /dl_framework_bevfusion/tools/data_utils/hozon_data_script/data_converter/hozon_data_lane_arrow_split_v3_lane_roadedge_point.py
'''

from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v2 import HozonData
from tqdm import tqdm
import glob
import numpy as np
import os
import json
from projects.BEVLane.lane.dataset.lane_utils.bezier_lane import BezierLane
from os.path import join as osp

class HozonDataLaneArrowSplitV2LaneRoadEdgePoint(HozonData):
    """
    class HozonDataLane: lane dataset same with object dataset

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """ 
    map_classes_line = ['normal', 'fishbone', 'stop_line',  'cross_guide_line']
    map_classes_polygon = ['arrow', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'no_parking_zone', 'slow_down']
    map_classes_point = ['split_point', 'merge_point']
    map_classes_roadedge = ['road_edge']

    sort_line_classes = ['normal', 'fishbone', 'road_edge']

    map_lane_split_classes = ['merge_diversion', 'split_diversion']

    def init_category_counter(self):
        category_counter = dict()
        # for key in enumerate(self.CategoryMapping.keys()):
        for key in self.map_classes_line:
            category_counter[key] = 0
        return category_counter

    def init_category_counter_polygon(self):
        category_counter = dict()
        # for key in enumerate(self.CategoryMapping.keys()):
        for key in self.map_classes_polygon:
            category_counter[key] = 0
        return category_counter

    def init_category_counter_point(self):
        category_counter = dict()
        # for key in enumerate(self.CategoryMapping.keys()):
        for key in self.map_classes_point:
            category_counter[key] = 0
        return category_counter

    def init_category_counter_roadedge(self):
        category_counter = dict()
        # for key in enumerate(self.CategoryMapping.keys()):
        for key in self.map_classes_roadedge:
            category_counter[key] = 0
        return category_counter
    
    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',
                pc_range=None, use_bezier=False, bezier_method='bezier_Endpointfixed', 
                bezier_control_points=5):#(-x,-y,-z,x,y,z)
        self.category_counter_polygon = self.init_category_counter_polygon()
        self.category_counter_point = self.init_category_counter_point()
        self.category_counter_roadedge = self.init_category_counter_roadedge()
        super().__init__(root_path, date_folder, filter_folder, is_test, 
                        filter_mode, param_type, param_name, data_folder, 
                        intrinsic_scale, nviews, anno_folder_seq, obtain_suffix,pc_range)
        self.use_bezier = False
        

    def sort_point(self, gt_lane, is_increase=True):
        x_start = gt_lane[0, 0]
        x_end = gt_lane[-1, 0]
        gt_lane_sort = gt_lane
        if is_increase and x_start > x_end:
            gt_lane_sort = gt_lane[::-1,...]
            # print('x_start, x_end', x_start, x_end)
        if not is_increase and x_start < x_end:
            gt_lane_sort = gt_lane[::-1,...]
        return gt_lane_sort
    
    def is_small(self, gt_lane, range_thresh=50):
        # filter x range < 50
        x_start = gt_lane[0][0]
        x_end = gt_lane[-1][0]
        distance = np.power(gt_lane[-1][0] - gt_lane[0][0], 2) + np.power(gt_lane[-1][1] - gt_lane[0][1], 2)
        distance = np.sqrt(distance)
        if x_end - x_start < range_thresh:
            print('too small: ', x_start, x_end)
            return True
        else:
            return False

    def combine_lanes(self, lanes, range_attri_thresh=30):
        new_lanes = []
        new_start_x = []
        combine_lane = dict(
            pointx_xyz=list(),
            attributes=dict()
        )
        lane_xyz = list()
        pointx_attributes = list()
        for lane in lanes:
            points = [np.array([point['x'], point['y'], point['z']]) for point in lane['pointx_xyz']]
            new_lanes.append(self.sort_point(np.array(points)))
        new_start_x = [lane[0,0] for lane in new_lanes]
        new_end_x = [lane[-1,0] for lane in new_lanes]
        sort_ind = np.argsort(np.array(new_start_x), axis=0)
        for index in sort_ind:
            lane_xyz.extend(lanes[index]['pointx_xyz'])
            pointx_attributes.extend([lanes[index]['attributes']]*len(lanes[index]['pointx_xyz']))
        combine_lane['pointx_xyz'] = lane_xyz
        if (new_end_x[sort_ind[0]] - new_start_x[sort_ind[0]]) > range_attri_thresh: #and (new_end_x[sort_ind[0]] - new_start_x[sort_ind[0]]) > (new_end_x[sort_ind[1]] - new_start_x[sort_ind[1]]) :
            attr_index = sort_ind[0]
        else:
            attr_index = sort_ind[1]
        combine_lane['attributes'] = lanes[attr_index]['attributes']
        combine_lane['pointx_attributes'] = pointx_attributes
        return combine_lane

    def combine_sameid(self, gt_lanes):
        id_lane = dict()
        id_type = dict()

        filter_id = []
        for i, gt_lane in enumerate(gt_lanes):
            lane_id = gt_lane['attributes']['Lane_ID']
            lane_type = gt_lane['attributes']['Lane_type']
            point_len = int(len(gt_lane['pointx_xyz'])/2)
            if lane_type=='ignore' and abs(gt_lane['pointx_xyz'][point_len]['y']) < 10:
                lane_type = 'normal'
                gt_lane['attributes']['Lane_type']=category_name
                gt_lane['attributes']['Lane_shape']='ignore'
                gt_lane['attributes']['Lane_color']='ignore'

            if lane_type not in self.sort_line_classes:
                filter_id.append(i)
                continue
            if lane_id not in id_lane:
                id_lane[lane_id] = [i]
            else:
                id_lane[lane_id].append(i)

        remove_list = []
        gt_lanes_filer= []
        for id, index_list in id_lane.items():
            if len(index_list) > 1:
                same_lanes = [gt_lanes[index] for index in index_list]
                combine_lane = self.combine_lanes(same_lanes)
                gt_lanes_filer.append(combine_lane)
            else:
                one_lane = gt_lanes[index_list[0]]
                one_lane['pointx_attributes'] = [one_lane['attributes']] * len(one_lane['pointx_xyz'])
                # if one_lane['attributes']['Lane_type'] in self.map_classes_line:
                #     # sort line from small to large only for line
                #     points = [np.array([point['x'], point['y'], point['z']]) for point in one_lane['pointx_xyz']]
                #     points = self.sort_point(np.array(points))# N,3
                #     points_list = [dict(x=point[0],y=point[1],z=point[2]) for point in points]
                #     one_lane['pointx_xyz'] = points_list
                gt_lanes_filer.append(one_lane)
        for id in filter_id:
            gt_lanes_filer.append(gt_lanes[id])
        return gt_lanes_filer
        
    def load_anno(self, anno_file, filter_mode):
        lanes_one_frame = []
        annotations_one_frame = []
        lane_id_dict = dict()
        with open(str(anno_file),'r') as obj:
            anno = json.load(obj)
            if len(anno['BEV_lane_lines']) == 0:
                return lanes_one_frame, annotations_one_frame
            
            # ---------------------- lines ---------------------------------------
            gt_lanes = anno['BEV_lane_lines']
            # combine same lane id
            gt_lanes = self.combine_sameid(gt_lanes)
            id_split_classes = self.get_id_split_lane(gt_lanes)
            
            for gt_lane in gt_lanes:
                points_list = []
                # if len(gt_lane['pointx_xyz']) < 2:
                #     continue
                
                category_name = gt_lane['attributes']['Lane_type']
                if category_name not in self.map_classes_point:
                    point_len = int(len(gt_lane['pointx_xyz'])/2)
                    if category_name=='ignore' and abs(gt_lane['pointx_xyz'][point_len]['y']) < 10:
                        category_name = 'normal'
                        gt_lane['attributes']['Lane_type']=category_name
                        gt_lane['attributes']['Lane_shape']='ignore'
                        gt_lane['attributes']['Lane_color']='ignore'

                if category_name not in self.map_classes_line + self.map_lane_split_classes + self.map_classes_point + self.map_classes_roadedge:
                    print(f'-----------------Line: No support, {category_name} -----------------------')
                    continue

                if category_name in self.category_counter:
                    self.category_counter[category_name]=self.category_counter[category_name]+1 
                points_attr_list = []
                if category_name in self.map_classes_line + self.map_lane_split_classes:
                    for xyz, point_attr in zip(gt_lane['pointx_xyz'], gt_lane['pointx_attributes']):
                        if not isinstance(xyz, dict):
                            continue
                        x = xyz['x']
                        y = xyz['y']
                        z = xyz['z']
                        if self.pc_range is not None:
                            if (x < self.pc_range[0]) or (x > self.pc_range[3]):
                                continue
                            if (y < self.pc_range[1]) or (y > self.pc_range[4]):
                                continue
                        points_list.append(np.array([xyz['x'], xyz['y'], xyz['z']]))
                        point_attr['Lane_split'] = id_split_classes[point_attr['Lane_ID']]
                        if category_name in self.map_lane_split_classes:
                            point_attr['Lane_type'] = 'normal'
                        points_attr_list.append(point_attr)

                    if len(points_list) == 0:
                        continue
                    gt_lane['pointx_xyz'] = np.array(points_list)
                    gt_lane['pointx_attributes'] = points_attr_list
                    gt_lane['attributes']['Lane_split'] = id_split_classes[gt_lane['attributes']['Lane_ID']]
                    if category_name in self.map_lane_split_classes:
                        gt_lane['attributes']['Lane_type'] = 'normal'
                # ---------------------- point ---------------------------------------
                elif category_name in self.map_classes_point:
                    self.category_counter_point[category_name]=self.category_counter_point[category_name]+1

                    xyz = gt_lane['pointx_xyz']
                    if isinstance(xyz, list):
                        xyz = xyz[0]
                    x = xyz['x']
                    y = xyz['y']
                    z = xyz['z']
                    if self.pc_range is not None:
                        if (x < self.pc_range[0]) or (x > self.pc_range[3]):
                            continue
                        if (y < self.pc_range[1]) or (y > self.pc_range[4]):
                            continue
                    points_list.append(np.array([xyz['x'], xyz['y'], xyz['z']]))
                    if len(points_list) == 0:
                        continue
                    gt_lane.pop('pointx_xyz')
                    gt_lane.pop('attributes')
                    gt_lane['attributes_splitpoint'] = dict()
                    gt_lane['attributes_splitpoint']['point_type']=category_name
                    gt_lane['attributes_splitpoint']['split_type']=category_name
                    gt_lane['pointx_xyz_splitpoint'] = np.array(points_list)
                # ---------------------- road_edge ---------------------------------------
                elif category_name in self.map_classes_roadedge:
                    self.category_counter_roadedge[category_name]=self.category_counter_roadedge[category_name]+1
                    for xyz in gt_lane['pointx_xyz']:
                        if not isinstance(xyz, dict):
                            continue
                        x = xyz['x']
                        y = xyz['y']
                        z = xyz['z']
                        if self.pc_range is not None:
                            if (x < self.pc_range[0]) or (x > self.pc_range[3]):
                                continue
                            if (y < self.pc_range[1]) or (y > self.pc_range[4]):
                                continue
                        points_list.append(np.array([xyz['x'], xyz['y'], xyz['z']]))
                    
                    if len(points_list) == 0:
                        continue
                    gt_lane['pointx_xyz_roadedge'] = np.array(points_list)
                    if gt_lane['attributes']['Edge_type'] == 'ignore':
                        gt_lane['attributes']['edge_type'] = 'maluyan'
                    gt_lane['attributes_roadedge'] = dict()
                    gt_lane['attributes_roadedge']['roadedge_type'] = category_name
                    # gt_lane['attributes_roadedge']['edge_type'] = gt_lane['attributes']['Edge_type']
                    gt_lane['attributes_roadedge']['edge_type'] = 'maluyan'
                    gt_lane.pop('pointx_xyz')
                    gt_lane.pop('attributes')
                else:
                    assert "No support!"

                self.boxes_3d_num += 1
                lanes_one_frame.append(gt_lane)
                num_lidar_pts = 20
                annotations_one_frame.append(dict(num_lidar_pts=num_lidar_pts))
            
            # ---------------------- polygon ---------------------------------------
            if 'BEV_lane_marks' not in anno:
                return lanes_one_frame, annotations_one_frame

            gt_lanes_marks = anno['BEV_lane_marks']    
            for gt_lane in gt_lanes_marks:
                points_list = []
                gt_mark = gt_lane['attributes']['Mark_type']
                mark_attr = gt_lane['attributes']['Mark_attr']
                points_list_arrow = []
                # if gt_mar
                # ttr = 'zhixingjiantou'
                if gt_mark in self.map_classes_polygon:
                    if gt_mark in self.category_counter_polygon:
                        self.category_counter_polygon[gt_mark]=self.category_counter_polygon[gt_mark]+1 
                    else:
                        print(f'-----------------polygon: No support, {gt_mark} -----------------------')
                        continue
                    for xyz in gt_lane['pointx_xyz']:
                        x = xyz['x']
                        y = xyz['y']
                        z = xyz['z']
                        if self.pc_range is not None:
                            if (x < self.pc_range[0]) or (x > self.pc_range[3]):
                                print(f'---------------------- out of range x:{x}------------------------')
                                continue
                            if (y < self.pc_range[1]) or (y > self.pc_range[4]):
                                print(f'---------------------- out of range y:{y}------------------------')
                                continue
                        points_list.append(np.array([xyz['x'], xyz['y'], xyz['z']]))

                    if len(points_list) != 4:
                        print(f'------------------polygon: Num not equal 4, {gt_mark}, {len(points_list)}, {anno_file} -------------------------------- ')
                        continue

                    if gt_lane['attributes']['Gt_type'] == 'closed_polyline':
                        points_list.append(np.array([gt_lane['pointx_xyz'][0]['x'], gt_lane['pointx_xyz'][0]['y'], gt_lane['pointx_xyz'][0]['z']]))

                    if len(points_list) == 0:
                        continue

                    gt_lane.pop('pointx_xyz')
                    gt_lane.pop('attributes')
                    gt_lane['pointx_xyz_polygon'] = np.array(points_list)
                    gt_lane['attributes_polygon'] = dict()
                    gt_lane['attributes_polygon']['polygon_type']=gt_mark
                    gt_lane['attributes_polygon']['arrow_type']=mark_attr

                    self.boxes_3d_num += 1
                    lanes_one_frame.append(gt_lane)
                    num_lidar_pts = 20
                    annotations_one_frame.append(dict(num_lidar_pts=num_lidar_pts))

        if len(lanes_one_frame) == 0:
            return lanes_one_frame, annotations_one_frame
        return lanes_one_frame, annotations_one_frame
    

    def get_id_split_lane(self, gt_lanes):
        lane_id_dict = dict()
        for gt_lane in gt_lanes:
            id = gt_lane['attributes']['Lane_ID']
            if id not in lane_id_dict:
                lane_id_dict[id] = [gt_lane.copy()]
            else:
                lane_id_dict[id].append(gt_lane.copy())

        id_split_classes = dict()
        for id, lanes in lane_id_dict.items():
            split_type = 'normal'
            for lane in lanes:
                if lane['attributes']['Lane_type'] in self.map_lane_split_classes:
                    split_type = lane['attributes']['Lane_type']
                    break
                if lane['attributes']['Lane_type'] not in ['normal', 'fishbone']:
                    split_type = 'ignore'
                    
            id_split_classes[id] = split_type
            
        return id_split_classes
    

    def get_gt_lanes(self, index):
        # return self.gt_lines[index]
        lanes = self.boxes_list[index]
        if self.use_bezier:
            lanes_new = [lane['pointx_xyz'][:,:2] for lane in lanes]
            lanes_bezier = self.get_params_lanes_bezier(lanes_new)
            for i in range(len(lanes)):
                lanes[i]['pointx_bezier'] = lanes_bezier[i]
        
        return lanes
    
    def get_params_lanes_bezier(self, lanes):
    #    lanes = self.boxes_list[index]
       params_lanes = self.bezier_lane.get_bezier_lane(lanes)
       return params_lanes

    def get_params_data_each(self, index):
        anno_file = self.anno_folder_seq[index]
        with open(str(anno_file),'r') as obj:
            anno = json.load(obj)
            intrinsics_dict = dict()
            extrinsics_dict = dict()
            cam_dist_dict = dict()
            for camera_name in self.cam_sort_id:
                                    
                extrinsic_mat = np.array(anno['extrinsic'][camera_name])
                lidar2cam_t = extrinsic_mat[:3,3]
                lidar2cam_r = extrinsic_mat[:3,:3]
                extrinsics=dict(
                        translation=lidar2cam_t,
                        rotation=lidar2cam_r
                )
                extrinsics_dict[camera_name] = extrinsics
                
                intrinsic_mat = np.array(anno['intrinsic'][camera_name]['cam_K'])
                if camera_name == 'front_wide':
                    intrinsic_mat[0,:] *= self.intrinsic_scale[0] # scale_x
                    intrinsic_mat[1,:] *= self.intrinsic_scale[1] # scale_y
                    intrinsic_mat[0,2] -= self.intrinsic_scale[2] # crop_x
                    intrinsic_mat[1,2] -= self.intrinsic_scale[3] # crop_y
                if camera_name == 'front_narrow':
                    intrinsic_mat[0,:] *= 0.5 # scale_x
                    intrinsic_mat[1,:] *= 0.5 # scale_y
                intrinsics_dict[camera_name] = intrinsic_mat
                
                cam_distort = np.array(anno['intrinsic'][camera_name]['cam_dist'])
                cam_dist_dict[camera_name] = cam_distort

            param_data = dict(
                intrinsics=intrinsics_dict,
                extrinsics=extrinsics_dict,
                cam_distort=cam_dist_dict
            )
            return param_data