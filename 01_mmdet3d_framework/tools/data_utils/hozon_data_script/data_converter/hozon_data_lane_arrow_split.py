from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v2 import HozonData
from tqdm import tqdm
import glob
import numpy as np
import os
import json
from projects.BEVLane.lane.dataset.lane_utils.bezier_lane import BezierLane
from os.path import join as osp
def load_filter(path):
    txt = [e.strip() for e in open(path).readlines()]
    return txt

def get_file_filter(filter_folder):
    file_filter = {
        'bev_lane_data_pre_marking_20230417': load_filter(osp(filter_folder,'bev_lane_data_pre_marking_20230417.txt')), 
        'bev_lane_data_pre_marking_20230510': load_filter(osp(filter_folder,'bev_lane_data_pre_marking_20230510.txt')), 
        'bev_hozon_lane_4th_for_42_pre_mark': load_filter(osp(filter_folder,'bev_hozon_lane_4th_for_42_pre_mark.txt')), 
        'bev_hozon_lane_5th_for_41_pre_mark': load_filter(osp(filter_folder,'bev_hozon_lane_5th_for_41_pre_mark.txt')), 
        'bev_hozon_lane_6th_for_41_pre_mark': load_filter(osp(filter_folder,'bev_hozon_lane_6th_for_41_pre_mark.txt')), 
        'bev_hozon_lane_7th_for_42_pre_mark': load_filter(osp(filter_folder,'bev_hozon_lane_7th_for_42_pre_mark.txt')), 
        'bev_hozon_lane_8th_for_42_pre_mark': load_filter(osp(filter_folder,'bev_hozon_lane_8th_for_42_pre_mark.txt')), 
        'bev_hozon_lane_9th_for_41_pre_mark': load_filter(osp(filter_folder,'bev_hozon_lane_9th_for_41_pre_mark.txt')), 
        'bev_hozon_lane_11th_for_41_pre_mark': load_filter(osp(filter_folder,'bev_hozon_lane_11th_for_41_pre_mark.txt')), 
    }
    return file_filter

txt_list = ['bev_lane_data_pre_marking_20230417', 'bev_lane_data_pre_marking_20230510', 
            'bev_hozon_lane_4th_for_42_pre_mark', 'bev_hozon_lane_5th_for_41_pre_mark',
            'bev_hozon_lane_6th_for_41_pre_mark', 'bev_hozon_lane_7th_for_42_pre_mark']
# f_dict=dict()
# for txt in txt_list:
#     f_dict[txt] = open(txt + '.txt', 'wt')


class HozonDataLaneArrowSplit(HozonData):
    """
    class HozonDataLane: lane dataset same with object dataset

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """ 
    map_lane_type_classes = ['normal', 'fishbone', 'stop_line', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'cross_guide_line', 'ignore']
    map_lane_arrow_classes = ['zhixingjiantou', 'zhixinghuozuozhuan', 'zhixinghuoyouzhuan', 'zhixinghuodiaotou', 'zuozhuan', 
                             'zuozhuanhuodiaotou', 'zuowanhuoxiangzuoheliu', 'youzhuan', 'youwanhuoxiangyouheliu','zuoyouzhuanwan',
                             'diaotou', 'jinzhibiaoji', 'jinzhizuowanbiaoji', 'jinzhiyouwanbiaoji', 'jinzhidiaotoubiaoji',
                             'zhixinghuozuozhuanhuoyouzhuan', 'zhixinghuodiaotouhuozuozhuan', 'youzhuanhuodiaotou', 'renxinghengdaoyugaobiaoshi',
                             'ignore']
    map_lane_splitpoint_classes = ['merge_point', 'split_point']
    map_lane_split_classes = ['merge_diversion', 'split_diversion']

    def init_category_counter(self):
        category_counter = dict()
        # for key in enumerate(self.CategoryMapping.keys()):
        for key in self.map_lane_type_classes:
            category_counter[key] = 0
        return category_counter

    def init_category_counter_arrow(self):
        category_counter = dict()
        # for key in enumerate(self.CategoryMapping.keys()):
        for key in self.map_lane_arrow_classes:
            category_counter[key] = 0
        return category_counter

    def init_category_counter_split(self):
        category_counter = dict()
        # for key in enumerate(self.CategoryMapping.keys()):
        for key in self.map_lane_split_classes:
            category_counter[key] = 0
        return category_counter
    
    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',
                pc_range=None, use_bezier=False, bezier_method='bezier_Endpointfixed', 
                bezier_control_points=5):#(-x,-y,-z,x,y,z)
        self.category_counter_arrow = self.init_category_counter_arrow()
        self.category_counter_split = self.init_category_counter_split()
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
            print('x_start, x_end', x_start, x_end)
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
        lane_xyz=list()
        # for lane in lanes:
        #     points = [np.array([point['x'], point['y'], point['z']]) for point in lane['pointx_xyz']]
        #     new_lanes.append(self.sort_point(np.array(points)))
        new_start_x = [lane['pointx_xyz'][0,0] for lane in lanes]
        new_end_x = [lane['pointx_xyz'][-1,0] for lane in lanes]
        sort_ind = np.argsort(np.array(new_start_x), axis=0)
        for index in sort_ind:
            lane_xyz.extend(lanes[index]['pointx_xyz'])
        combine_lane['pointx_xyz'] = np.array(lane_xyz)
        if (new_end_x[sort_ind[0]] - new_start_x[sort_ind[0]]) > range_attri_thresh: #and (new_end_x[sort_ind[0]] - new_start_x[sort_ind[0]]) > (new_end_x[sort_ind[1]] - new_start_x[sort_ind[1]]) :
            attr_index = sort_ind[0]
        else:
            attr_index = sort_ind[1]
        combine_lane['attributes'] = lanes[attr_index]['attributes']
        return combine_lane

    def combine_sameid(self, gt_lanes):
        id_lane = dict()
        for i, gt_lane in enumerate(gt_lanes):
            lane_id = gt_lane['attributes']['Lane_ID']
            if 'split' in gt_lane['attributes']['Lane_type']:
                continue
            if lane_id not in id_lane:
                id_lane[lane_id] = [i]
            else:
                id_lane[lane_id].append(i)
        if not id_lane:
            return
        remove_list = []
        gt_lanes_filer= []
        for id, index_list in id_lane.items():
            if len(index_list) > 1:
                same_lanes = [gt_lanes[index] for index in index_list]
                combine_lane = self.combine_lanes(same_lanes)
                remove_list.extend(index_list)
                gt_lanes_filer.append(combine_lane)
        for index in range(len(gt_lanes)):
            if index not in remove_list:
                gt_lanes_filer.append(gt_lanes[index])
        return gt_lanes_filer
        
    def load_anno(self, anno_file, filter_mode):
        lanes_one_frame = []
        annotations_one_frame = []
        lane_id_dict = dict()
        with open(str(anno_file),'r') as obj:
            # file_filter = get_file_filter(osp(self.root_path,'filter_folder'))
            # if anno_file.parent.stem in file_filter and not anno_file.stem+'.jpg' in file_filter[anno_file.parent.stem]:
            # file_filter = get_file_filter(osp(self.root_path,'filter_folder_ignore'))
            # if not anno_file.stem in file_filter[anno_file.parent.stem]:
                # print('filter file: ', anno_file.parent.stem + '/' + anno_file.stem)
                # return lanes_one_frame, annotations_one_frame
            anno = json.load(obj)
            # print('ann:', str(anno_file))
            if len(anno['BEV_lane_lines']) == 0:
                return lanes_one_frame, annotations_one_frame
            
            gt_lanes = anno['BEV_lane_lines']
            id_split_classes = self.get_id_split_lane(gt_lanes)
            
            for gt_lane in gt_lanes:
                points_list = []
                # if len(gt_lane['pointx_xyz']) < 2:
                #     continue
                
                category_name = gt_lane['attributes']['Lane_type']
                if category_name == 'cross_guide_lane':
                    category_name = 'cross_guide_line'
                    gt_lane['attributes']['Lane_type'] = category_name
                    
                if category_name in self.category_counter:
                    self.category_counter[category_name]=self.category_counter[category_name]+1 
                else:
                    print('========= no support================',category_name, anno_file)
                if category_name != 'split_point' and category_name != 'merge_point':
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
                    gt_lane['pointx_xyz'] = np.array(points_list)
                    gt_lane['attributes']['Lane_split'] = id_split_classes[gt_lane['attributes']['Lane_ID']]
                    if category_name in self.map_lane_split_classes:
                        gt_lane['attributes']['Lane_type'] = 'normal'

                elif category_name == 'split_point' or category_name == 'merge_point':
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
                    gt_lane['attributes_splitpoint']['Lane_type']=category_name
                    gt_lane['pointx_xyz_splitpoint'] = np.array(points_list)
                else:
                    assert "No support"

                self.boxes_3d_num += 1
                lanes_one_frame.append(gt_lane)
                num_lidar_pts = 20
                annotations_one_frame.append(dict(num_lidar_pts=num_lidar_pts))
            
            if 'BEV_lane_marks' not in anno:
                return

            gt_lanes_marks = anno['BEV_lane_marks']    
            for gt_lane in gt_lanes_marks:
                points_list = []
                gt_mark = gt_lane['attributes']['Mark_type']
                points_list_arrow = []
                if gt_mark in self.map_lane_type_classes:
                    if gt_mark in self.category_counter_arrow:
                        self.category_counter_arrow[gt_mark]=self.category_counter_arrow[gt_mark]+1 
                    else:
                        print('========= no support arrow ================',category_name, anno_file)

                    for xyz in gt_lane['pointx_xyz']:
                        x = xyz['x']
                        y = xyz['y']
                        z = xyz['z']
                        if self.pc_range is not None:
                            if (x < self.pc_range[0]) or (x > self.pc_range[3]):
                                continue
                            if (y < self.pc_range[1]) or (y > self.pc_range[4]):
                                continue
                        points_list.append(np.array([xyz['x'], xyz['y'], xyz['z']]))

                    if gt_lane['attributes']['Gt_type'] == 'closed_polyline':
                        points_list.append(np.array([gt_lane['pointx_xyz'][0]['x'], gt_lane['pointx_xyz'][0]['y'], gt_lane['pointx_xyz'][0]['z']]))

                    if len(points_list) == 0:
                        continue

                    gt_lane['pointx_xyz'] = np.array(points_list)
                    # gt_lane['pointx_xyz'] = self.sort_point(gt_lane['pointx_xyz'])
                    gt_lane['attributes']['Lane_type']=gt_mark
                    gt_lane['attributes']['Lane_shape']='ignore'
                    gt_lane['attributes']['Lane_color']='ignore'
                    gt_lane['attributes']['Lane_split']='ignore'
                    self.boxes_3d_num += 1
                    lanes_one_frame.append(gt_lane)
                    num_lidar_pts = 20
                    annotations_one_frame.append(dict(num_lidar_pts=num_lidar_pts))
                if gt_mark=='arrow':
                    arrow_type = gt_lane['attributes']['Mark_attr']
                    arrow_type = arrow_type.replace('直⾏箭头', 'zhixingjiantou')
                    if arrow_type not in self.map_lane_arrow_classes:
                        print('no support arrow type: ', arrow_type)
                        continue
                    for xyz in gt_lane['pointx_xyz']:
                        x = xyz['x']
                        y = xyz['y']
                        z = xyz['z']
                        if self.pc_range is not None:
                            if (x < self.pc_range[0]) or (x > self.pc_range[3]):
                                continue
                            if (y < self.pc_range[1]) or (y > self.pc_range[4]):
                                continue
                        points_list_arrow.append(np.array([xyz['x'], xyz['y'], xyz['z']]))

                    # if 'close' in gt_lane['attributes']['Gt_type']:
                    #     points_list_arrow.append(np.array([gt_lane['pointx_xyz'][0]['x'], gt_lane['pointx_xyz'][0]['y'], gt_lane['pointx_xyz'][0]['z']]))

                    if len(points_list_arrow) == 0:
                        continue
                    gt_lane.pop('pointx_xyz')
                    gt_lane.pop('attributes')
                    gt_lane['pointx_xyz_arrow'] = np.array(points_list_arrow)
                    # gt_lane['pointx_xyz'] = self.sort_point(gt_lane['pointx_xyz'])
                    gt_lane['attributes_arrow'] = dict()
                    gt_lane['attributes_arrow']['Lane_type']=arrow_type
                    # gt_lane['attributes_arrow']['Lane_type']='null'
                    # gt_lane['attributes_arrow']['Lane_shape']='null'
                    # gt_lane['attributes_arrow']['Lane_color']='null'
                    self.boxes_3d_num += 1
                    lanes_one_frame.append(gt_lane)
                    num_lidar_pts = 20
                    annotations_one_frame.append(dict(num_lidar_pts=num_lidar_pts))

        if len(lanes_one_frame) == 0:
            return lanes_one_frame, annotations_one_frame
        # lanes_one_frame = self.combine_sameid(lanes_one_frame)
        # for gt_lane in lanes_one_frame:
        #     if 'small' in filter_mode and self.is_small(gt_lane['pointx_xyz'], range_thresh=40):
        #         gt_lane['attributes']['Lane_type'] == 'ignore'
                # print('too samll file: ', anno_file.parent.stem + '/' + anno_file.stem)
                # txt = 'bev_hozon_lane_5th_for_41_pre_mark.txt'
                # with open(txt, 'a+') as f:
                #     # f.write(anno_file.stem)
                #     f.write(anno_file.stem + '\n')
                # f_dict[anno_file.parent.stem].write(anno_file.stem)
                # f_dict[anno_file.parent.stem].write('\n')
                # return lanes_one_frame, annotations_one_frame
        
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