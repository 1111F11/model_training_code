import numpy as np
from shapely import affinity, ops
from shapely.geometry import LineString, box, MultiPolygon, MultiLineString
from .lidar_instance_line import LiDARInstanceLines, LiDARInstanceLinesAttr
# from mmcv.parallel import DataContainer as DC
from shapely import geometry as geo
import torch
class VectorizedLocalMap(object):
    CLASS2LABEL = {
        'road_divider': 0,
        'lane_divider': 0,
        'ped_crossing': 1,
        'contours': 2,
        'others': -1
    }
    def __init__(self,
                 dataroot,
                 patch_size,
                 polygon_classes=['divider','ped_crossing','boundary'],
                 line_classes=['road_divider', 'lane_divider'],
                 sample_dist=1,
                 pc_range=(-50,-50,-2,50,50,2),
                 num_samples=250,
                 padding=False,
                 fixed_ptsnum_per_line=-1,
                 fixed_ptsnum_per_polygon=5,
                 padding_value=-10000,
                 ann_map=None):
        '''
        Args:
            fixed_ptsnum_per_line = -1 : no fixed num
        '''
        super().__init__()
        self.data_root = dataroot
        # self.MAPS = ['boston-seaport', 'singapore-hollandvillage',
        #              'singapore-onenorth', 'singapore-queenstown']
        self.line_classes = line_classes
        self.polygon_classes = polygon_classes
        self.edge_classes = ['road_edge']
        self.min_x = pc_range[0]
        self.min_y = pc_range[1]
        self.max_x = pc_range[3]
        self.max_y = pc_range[4]
        self.patch_size = patch_size
        self.sample_dist = sample_dist
        self.num_samples = num_samples
        self.padding = padding
        self.fixed_num = fixed_ptsnum_per_line
        self.fixed_num_polygon = fixed_ptsnum_per_polygon
        self.padding_value = padding_value
        self.short_distance = 40
        self.long_thresh = 50
    
    def get_annotation_polyline(self, pc_range, gt_lines_3d, gt_labels_3d_lane,gt_names_3d_lane, 
                                gt_labels_3d_lane_shape, gt_names_3d_lane_shape,
                                gt_labels_3d_lane_color, gt_names_3d_lane_color):
        new_lanes = []
        new_labels= []
        new_names = []
        new_lane_shape_labels= []
        new_lane_color_labels= []
        new_lane_shape_labels_names= []
        new_lane_color_labels_names= []
        for lane, label,names, label_lane_shape, label_lane_shape_name,label_lane_color,label_lane_color_name in zip(
               gt_lines_3d, gt_labels_3d_lane, gt_names_3d_lane,
               gt_labels_3d_lane_shape, gt_names_3d_lane_shape,
               gt_labels_3d_lane_color, gt_names_3d_lane_color):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if new_lane.shape[0] == 0 or new_lane.shape[0] == 1:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
            new_names.append(names)
            new_lane_shape_labels.append(label_lane_shape)
            new_lane_color_labels.append(label_lane_color)
            new_lane_shape_labels_names.append(label_lane_shape_name)
            new_lane_color_labels_names.append(label_lane_color_name)

        # gt_instance = [geo.LineString(points) for points in new_lanes]
        # gt_instance = LiDARInstanceLines(gt_instance, self.sample_dist,
        #                 self.num_samples, self.padding, self.fixed_num, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
                gt_lines_3d=np.array(new_lanes),
                gt_labels_3d_lane=np.array(new_labels),
                gt_names_lane=np.array(new_names),
                gt_labels_3d_lane_shape=np.array(new_lane_shape_labels),
                gt_labels_3d_lane_color=np.array(new_lane_color_labels),
                gt_names_3d_lane_shape=np.array(gt_names_3d_lane_shape),
                gt_names_3d_lane_color=np.array(gt_names_3d_lane_color)
        )
        return anns_results
    
    def gen_vectorized_samples_v2(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_lane_shape_labels= []
        new_lane_color_labels= []
        new_lane_split_labels= []
        lanes = example['data_samples'].gt_instances_lane.lanes_3d
        lanes_type = example['data_samples'].gt_instances_lane.lanes_type
        lanes_color = example['data_samples'].gt_instances_lane.lanes_color
        lanes_shape = example['data_samples'].gt_instances_lane.lanes_shape
        lanes_split = example['data_samples'].gt_instances_lane.lanes_split
       
        for lane, label, label_lane_shape, label_lane_color, label_lane_split in zip(
                lanes, lanes_type, lanes_shape, lanes_color, lanes_split):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if new_lane.shape[0] <=1:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
            new_lane_shape_labels.append(label_lane_shape)
            new_lane_color_labels.append(label_lane_color)
            new_lane_split_labels.append(label_lane_split)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        
        gt_instance = [geo.LineString(points) for points in new_lanes]

        raw_anns_result = dict(
            raw_vectors=gt_instance.copy(),
            raw_labels=new_labels,
            raw_labels_shape=new_lane_shape_labels,
            raw_labels_split=new_lane_split_labels
        )

        gt_instance = LiDARInstanceLines(gt_instance, new_labels, self.sample_dist,
                        self.num_samples, self.padding, self.fixed_num, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=gt_instance,
            gt_vecs_label=torch.stack(new_labels),
            gt_vecs_label_lane_shape=torch.stack(new_lane_shape_labels),
            gt_vecs_label_lane_color=torch.stack(new_lane_color_labels),
            gt_vecs_label_lane_split=torch.stack(new_lane_split_labels),
        )
        return anns_results.copy(), raw_anns_result.copy()
    
    def gen_vectorized_samples(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_lane_shape_labels= []
        new_lane_color_labels= []
        new_lane_split_labels= []
        lanes = example['data_samples'].gt_instances_lane.lanes_3d
        lanes_type = example['data_samples'].gt_instances_lane.lanes_type
        lanes_color = example['data_samples'].gt_instances_lane.lanes_color
        lanes_shape = example['data_samples'].gt_instances_lane.lanes_shape
       
        for lane, label, label_lane_shape, label_lane_color in zip(
                lanes, lanes_type, lanes_shape, lanes_color):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if new_lane.shape[0] <=1:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
            new_lane_shape_labels.append(label_lane_shape)
            new_lane_color_labels.append(label_lane_color)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        
        gt_instance = [geo.LineString(points) for points in new_lanes]

        raw_anns_result = dict(
            raw_vectors=gt_instance.copy(),
            raw_labels=new_labels
        )

        gt_instance = LiDARInstanceLines(gt_instance, self.sample_dist,
                        self.num_samples, self.padding, self.fixed_num, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=gt_instance,
            gt_vecs_label=torch.stack(new_labels),
            gt_vecs_label_lane_shape=torch.stack(new_lane_shape_labels),
            gt_vecs_label_lane_color=torch.stack(new_lane_color_labels),
        )
        return anns_results, raw_anns_result

    def gen_vectorized_samples_line(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''
        new_lanes = []
        new_labels= []
        new_attrs= []
        lanes = example['data_samples'].gt_instances_lane.lanes_3d
        lanes_label = example['data_samples'].gt_instances_lane.lanes_label
        lanes_attr = example['data_samples'].gt_instances_lane.lanes_attr
       
        for lane, label, attr in zip(
                lanes, lanes_label, lanes_attr):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if new_lane.shape[0] <=1:
                continue
            line_string = LineString(new_lane)
            if line_string.length < self.short_distance and torch.min(new_lane[:,0]) > self.long_thresh:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
            new_attrs.append(attr)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None

        
        gt_instance = [geo.LineString(points) for points in new_lanes]

        raw_anns_result = dict(
            raw_vectors=gt_instance.copy(),
            raw_labels=new_labels,
            raw_attr=new_attrs,
        )

        gt_instance = LiDARInstanceLines(self.line_classes, gt_instance,new_labels, self.sample_dist,
                        self.num_samples, self.padding, self.fixed_num, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=gt_instance,
            gt_vecs_label=torch.stack(new_labels),
            gt_vecs_attr=torch.stack(new_attrs),
        )
        return anns_results.copy(), raw_anns_result.copy()

    def gen_vectorized_samples_line_pointattr(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_attrs= []
        new_point_labels = []
        new_point_attrs = []
        lanes = example['data_samples'].gt_instances_lane.lanes_3d
        lanes_label = example['data_samples'].gt_instances_lane.lanes_label
        lanes_attr = example['data_samples'].gt_instances_lane.lanes_attr
        point_label = example['data_samples'].gt_instances_lane.lanes_point_label
        point_attr = example['data_samples'].gt_instances_lane.lanes_point_attr
       
        for lane, label, attr, p_label, p_attr in zip(
                lanes, lanes_label, lanes_attr, point_label, point_attr):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            new_point_label = p_label[valid]
            new_point_attr = p_attr[valid]
            if new_lane.shape[0] <=1:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
            new_attrs.append(attr)
            new_point_labels.append(new_point_label)
            new_point_attrs.append(new_point_attr)

        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        gt_instance = [geo.LineString(points) for points in new_lanes]

        raw_anns_result = dict(
            raw_vectors=gt_instance.copy(),
            raw_labels=new_labels,
            raw_attr=new_attrs,
        )

        gt_instance = LiDARInstanceLinesAttr(self.line_classes, gt_instance, new_labels,
                        new_lanes, new_point_labels,new_point_attrs,
                        self.sample_dist, self.num_samples, self.padding, self.fixed_num, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        # instances_tensor, sample_label_list, sample_attr_list = gt_instance.get_fix_point_attr()
        anns_results = dict(
            gt_vecs_pts_loc=gt_instance,
            gt_vecs_label=torch.stack(new_labels),
            gt_vecs_attr=torch.stack(new_attrs)
        )
        return anns_results.copy(), raw_anns_result.copy()

    def gen_vectorized_samples_edge(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_attrs= []
        lanes = example['data_samples'].gt_instances_lane_roadedge.lanes_3d_roadedge
        lanes_label = example['data_samples'].gt_instances_lane_roadedge.lanes_label_roadedge
        lanes_attr = example['data_samples'].gt_instances_lane_roadedge.lanes_attr_roadedge
       
        for lane, label, attr in zip(
                lanes, lanes_label, lanes_attr):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if new_lane.shape[0] <=1:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
            new_attrs.append(attr)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        gt_instance = [geo.LineString(points) for points in new_lanes]

        raw_anns_result = dict(
            raw_vectors=gt_instance.copy(),
            raw_labels=new_labels,
            raw_attr=new_attrs,
        )
        gt_instance = LiDARInstanceLines(self.edge_classes, gt_instance,new_labels, self.sample_dist,
                        self.num_samples, self.padding, self.fixed_num, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=gt_instance,
            gt_vecs_label=torch.stack(new_labels),
            gt_vecs_attr=torch.stack(new_attrs),
        )
        return anns_results.copy(), raw_anns_result.copy()

    def gen_vectorized_samples_polygon(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_lane_attrs= []
        lanes = example['data_samples'].gt_instances_lane_polygon.lanes_3d_polygon
        lanes_label = example['data_samples'].gt_instances_lane_polygon.lanes_label_polygon
        lanes_attr = example['data_samples'].gt_instances_lane_polygon.lanes_attr_polygon
        for lane, label,attr in zip(lanes, lanes_label, lanes_attr):
            if lane.shape[0] == 4:
                lane = torch.cat([lane, lane[:1]])
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if new_lane.shape[0] !=self.fixed_num_polygon:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
            new_lane_attrs.append(attr)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        
        gt_instance = [geo.LineString(points) for points in new_lanes]

        raw_anns_result = dict(
            raw_vectors=torch.stack(new_lanes),
            raw_labels=torch.stack(new_labels),
            raw_attrs=torch.stack(new_lane_attrs)
        )

        gt_instance = LiDARInstanceLines(self.polygon_classes, gt_instance, new_labels, self.sample_dist,
                        self.num_samples, self.padding, self.fixed_num_polygon, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=gt_instance,
            gt_vecs_label=torch.stack(new_labels),
            gt_vecs_attr=torch.stack(new_lane_attrs),
        )
        return anns_results, raw_anns_result

    def gen_vectorized_samples_splitpoint_v2(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_lane_attrs= []
        lanes = example['data_samples'].gt_instances_lane_splitpoint.lanes_3d_splitpoint
        lanes_label = example['data_samples'].gt_instances_lane_splitpoint.lanes_label_splitpoint
        lanes_attr = example['data_samples'].gt_instances_lane_splitpoint.lanes_attr_splitpoint
        
        for lane, label, attr in zip(lanes, lanes_label, lanes_attr):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if len(new_lane) == 0:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
            new_lane_attrs.append(attr)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        
        # gt_instance = [geo.LineString(points) for points in new_lanes]

        # raw_anns_result = dict(
        #     raw_vectors=gt_instance.copy(),
        #     raw_labels=new_labels
        # )

        # gt_instance = LiDARInstanceLines(gt_instance, self.sample_dist,
        #                 self.num_samples, self.padding, self.fixed_num_arrow, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=torch.stack(new_lanes),#(num_lane,4,3)
            gt_vecs_label=torch.stack(new_labels),
            gt_vecs_attr=torch.stack(new_lane_attrs)
        )
        return anns_results, None

    def gen_vectorized_samples_arrow(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_lane_shape_labels= []
        new_lane_color_labels= []
        lanes = example['data_samples'].gt_instances_lane_arrow.lanes_3d_arrow
        lanes_type = example['data_samples'].gt_instances_lane_arrow.lanes_arrow
       
        for lane, label in zip(lanes, lanes_type):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if new_lane.shape[0] <=1:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        
        gt_instance = [geo.LineString(points) for points in new_lanes]

        raw_anns_result = dict(
            raw_vectors=gt_instance.copy(),
            raw_labels=new_labels
        )

        gt_instance = LiDARInstanceLines(gt_instance, self.sample_dist,
                        self.num_samples, self.padding, self.fixed_num_arrow, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=gt_instance,
            gt_vecs_label=torch.stack(new_labels),
        )
        return anns_results, raw_anns_result

    def gen_vectorized_samples_arrow_v2(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_lane_shape_labels= []
        new_lane_color_labels= []
        lanes = example['data_samples'].gt_instances_lane_arrow.lanes_3d_arrow
        lanes_type = example['data_samples'].gt_instances_lane_arrow.lanes_arrow
       
        for lane, label in zip(lanes, lanes_type):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:][:4,:]
            if new_lane.shape[0] !=4:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        
        # gt_instance = [geo.LineString(points) for points in new_lanes]

        # raw_anns_result = dict(
        #     raw_vectors=gt_instance.copy(),
        #     raw_labels=new_labels
        # )

        # gt_instance = LiDARInstanceLines(gt_instance, self.sample_dist,
        #                 self.num_samples, self.padding, self.fixed_num_arrow, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=torch.Tensor(np.array(new_lanes)),#(num_lane,4,3)
            gt_vecs_label=torch.stack(new_labels),
        )
        return anns_results, None


    def gen_vectorized_samples_splitpoint(self, pc_range, example):#location, lidar2global_translation, lidar2global_rotation,
        '''
        use lidar2global to get gt map layers
        '''    
        new_lanes = []
        new_labels= []
        new_lane_shape_labels= []
        new_lane_color_labels= []
        lanes = example['data_samples'].gt_instances_lane_splitpoint.lanes_3d_splitpoint
        lanes_type = example['data_samples'].gt_instances_lane_splitpoint.lanes_splitpoint
        lanes_type = example['data_samples'].gt_instances_lane_splitpoint.lanes_splitpoint
       
        for lane, label in zip(lanes, lanes_type):
            valid_x = (lane[:,0] > self.min_x) & (lane[:,0] < self.max_x)
            valid_y = (lane[:,1] > self.min_y) & (lane[:,1] < self.max_y)
            valid = valid_x & valid_y
            new_lane = lane[valid,:]
            if len(new_lane) == 0:
                continue
            new_lanes.append(new_lane)
            new_labels.append(label)
        if len(new_lanes) == 0 or len(new_labels) == 0:
            return None, None
        
        # gt_instance = [geo.LineString(points) for points in new_lanes]

        # raw_anns_result = dict(
        #     raw_vectors=gt_instance.copy(),
        #     raw_labels=new_labels
        # )

        # gt_instance = LiDARInstanceLines(gt_instance, self.sample_dist,
        #                 self.num_samples, self.padding, self.fixed_num_arrow, self.padding_value, patch_size=self.patch_size, pc_range=pc_range)
        anns_results = dict(
            gt_vecs_pts_loc=torch.Tensor(np.array(new_lanes)),#(num_lane,4,3)
            gt_vecs_label=torch.stack(new_labels),
        )
        return anns_results, None

    def get_map_geom(self, patch_box, patch_angle, layer_names, location, pc_range):
        map_geom = []
        for layer_name in layer_names:
            if layer_name in self.line_classes:
                geoms = self.get_divider_line(patch_box, patch_angle, layer_name, location, pc_range)
                map_geom.append((layer_name, geoms))
            elif layer_name in self.polygon_classes:
                geoms = self.get_contour_line(patch_box, patch_angle, layer_name, location, pc_range)
                map_geom.append((layer_name, geoms))
            elif layer_name in self.ped_crossing_classes:
                geoms = self.get_ped_crossing_line(patch_box, patch_angle, location, pc_range)
                map_geom.append((layer_name, geoms))
        return map_geom

    def _one_type_line_geom_to_vectors(self, line_geom):
        line_vectors = []
        
        for line in line_geom:
            if not line.is_empty:
                if line.geom_type == 'MultiLineString':
                    for single_line in line.geoms:
                        line_vectors.append(self.sample_pts_from_line(single_line))
                elif line.geom_type == 'LineString':
                    line_vectors.append(self.sample_pts_from_line(line))
                else:
                    raise NotImplementedError
        return line_vectors

    def _one_type_line_geom_to_instances(self, line_geom):
        line_instances = []
        
        for line in line_geom:
            if not line.is_empty:
                if line.geom_type == 'MultiLineString':
                    for single_line in line.geoms:
                        line_instances.append(single_line)
                elif line.geom_type == 'LineString':
                    line_instances.append(line)
                else:
                    raise NotImplementedError
        return line_instances

    def poly_geoms_to_vectors(self, polygon_geom, pc_range):
        roads = polygon_geom[0][1]
        lanes = polygon_geom[1][1]
        union_roads = ops.unary_union(roads)
        union_lanes = ops.unary_union(lanes)
        union_segments = ops.unary_union([union_roads, union_lanes])
        # max_x = self.patch_size[1] / 2
        # max_y = self.patch_size[0] / 2
        max_x = pc_range[3]
        max_y = pc_range[4]
        # local_patch = box(-max_x + 0.2, -max_y + 0.2, max_x - 0.2, max_y - 0.2)
        local_patch = box(pc_range[0] + 0.2, pc_range[1] + 0.2, pc_range[3] - 0.2, pc_range[4] - 0.2)
        exteriors = []
        interiors = []
        if union_segments.geom_type != 'MultiPolygon':
            union_segments = MultiPolygon([union_segments])
        for poly in union_segments.geoms:
            exteriors.append(poly.exterior)
            for inter in poly.interiors:
                interiors.append(inter)

        results = []
        for ext in exteriors:
            if ext.is_ccw:
                ext.coords = list(ext.coords)[::-1]
            lines = ext.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        for inter in interiors:
            if not inter.is_ccw:
                inter.coords = list(inter.coords)[::-1]
            lines = inter.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        return self._one_type_line_geom_to_vectors(results)

    def ped_poly_geoms_to_instances(self, ped_geom, pc_range):
        ped = ped_geom[0][1]
        union_segments = ops.unary_union(ped)
        # max_x = self.patch_size[1] / 2
        # max_y = self.patch_size[0] / 2
        max_x = pc_range[3]
        max_y = pc_range[4]
        # local_patch = box(-max_x - 0.2, -max_y - 0.2, max_x + 0.2, max_y + 0.2)
        local_patch = box(pc_range[0] + 0.2, pc_range[1] + 0.2, pc_range[3] - 0.2, pc_range[4] - 0.2)
        exteriors = []
        interiors = []
        if union_segments.geom_type != 'MultiPolygon':
            union_segments = MultiPolygon([union_segments])
        for poly in union_segments.geoms:
            exteriors.append(poly.exterior)
            for inter in poly.interiors:
                interiors.append(inter)

        results = []
        for ext in exteriors:
            if ext.is_ccw:
                ext.coords = list(ext.coords)[::-1]
            lines = ext.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        for inter in interiors:
            if not inter.is_ccw:
                inter.coords = list(inter.coords)[::-1]
            lines = inter.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        return self._one_type_line_geom_to_instances(results)


    def poly_geoms_to_instances(self, polygon_geom, pc_range):
        roads = polygon_geom[0][1]
        lanes = polygon_geom[1][1]
        union_roads = ops.unary_union(roads)
        union_lanes = ops.unary_union(lanes)
        union_segments = ops.unary_union([union_roads, union_lanes])
        # max_x = self.patch_size[1] / 2
        # max_y = self.patch_size[0] / 2
        max_x = pc_range[3]
        max_y = pc_range[4]
        # local_patch = box(-max_x + 0.2, -max_y + 0.2, max_x - 0.2, max_y - 0.2)
        local_patch = box(pc_range[0] + 0.2, pc_range[1] + 0.2, pc_range[3] - 0.2, pc_range[4] - 0.2)
        exteriors = []
        interiors = []
        if union_segments.geom_type != 'MultiPolygon':
            union_segments = MultiPolygon([union_segments])
        for poly in union_segments.geoms:
            exteriors.append(poly.exterior)
            for inter in poly.interiors:
                interiors.append(inter)

        results = []
        for ext in exteriors:
            if ext.is_ccw:
                ext.coords = list(ext.coords)[::-1]
            lines = ext.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        for inter in interiors:
            if not inter.is_ccw:
                inter.coords = list(inter.coords)[::-1]
            lines = inter.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        return self._one_type_line_geom_to_instances(results)

    def line_geoms_to_vectors(self, line_geom):
        line_vectors_dict = dict()
        for line_type, a_type_of_lines in line_geom:
            one_type_vectors = self._one_type_line_geom_to_vectors(a_type_of_lines)
            line_vectors_dict[line_type] = one_type_vectors

        return line_vectors_dict
    def line_geoms_to_instances(self, line_geom):
        line_instances_dict = dict()
        for line_type, a_type_of_lines in line_geom:
            one_type_instances = self._one_type_line_geom_to_instances(a_type_of_lines)
            line_instances_dict[line_type] = one_type_instances

        return line_instances_dict

    def ped_geoms_to_vectors(self, ped_geom, pc_range):
        ped_geom = ped_geom[0][1]
        union_ped = ops.unary_union(ped_geom)
        if union_ped.geom_type != 'MultiPolygon':
            union_ped = MultiPolygon([union_ped])

        # max_x = self.patch_size[1] / 2
        # max_y = self.patch_size[0] / 2
        max_x = pc_range[3]
        max_y = pc_range[4]
        # local_patch = box(-max_x + 0.2, -max_y + 0.2, max_x - 0.2, max_y - 0.2)
        local_patch = box(pc_range[0] + 0.2, pc_range[1] + 0.2, pc_range[3] - 0.2, pc_range[4] - 0.2)
        results = []
        for ped_poly in union_ped:
            # rect = ped_poly.minimum_rotated_rectangle
            ext = ped_poly.exterior
            if not ext.is_ccw:
                ext.coords = list(ext.coords)[::-1]
            lines = ext.intersection(local_patch)
            results.append(lines)

        return self._one_type_line_geom_to_vectors(results)

    @staticmethod
    def get_patch_coord_xyxy(patch_box, patch_angle, pc_range):
        patch_x, patch_y, patch_h, patch_w = patch_box

        x_min = patch_x + pc_range[0]
        y_min = patch_y + pc_range[1]
        x_max = patch_x + pc_range[3]
        y_max = patch_y + pc_range[4]

        patch = box(x_min, y_min, x_max, y_max)
        patch = affinity.rotate(patch, patch_angle, origin=(patch_x, patch_y), use_radians=False)

        return patch

    def get_contour_line(self,patch_box,patch_angle,layer_name,location, pc_range):
        if layer_name not in self.map_explorer[location].map_api.non_geometric_polygon_layers:
            raise ValueError('{} is not a polygonal layer'.format(layer_name))

        patch_x = patch_box[0]
        patch_y = patch_box[1]

        # patch0 = self.map_explorer[location].get_patch_coord(patch_box0, patch_angle)
        patch = self.get_patch_coord_xyxy(patch_box, patch_angle, pc_range)

        records = getattr(self.map_explorer[location].map_api, layer_name)

        polygon_list = []
        if layer_name == 'drivable_area':
            for record in records:
                polygons = [self.map_explorer[location].map_api.extract_polygon(polygon_token) for polygon_token in record['polygon_tokens']]

                for polygon in polygons:
                    new_polygon = polygon.intersection(patch)
                    if not new_polygon.is_empty:
                        new_polygon = affinity.rotate(new_polygon, -patch_angle,
                                                      origin=(patch_x, patch_y), use_radians=False)
                        new_polygon = affinity.affine_transform(new_polygon,
                                                                [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
                        if new_polygon.geom_type == 'Polygon':
                            new_polygon = MultiPolygon([new_polygon])
                        polygon_list.append(new_polygon)

        else:
            for record in records:
                polygon = self.map_explorer[location].map_api.extract_polygon(record['polygon_token'])

                if polygon.is_valid:
                    new_polygon = polygon.intersection(patch)
                    if not new_polygon.is_empty:
                        new_polygon = affinity.rotate(new_polygon, -patch_angle,
                                                      origin=(patch_x, patch_y), use_radians=False)
                        new_polygon = affinity.affine_transform(new_polygon,
                                                                [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
                        if new_polygon.geom_type == 'Polygon':
                            new_polygon = MultiPolygon([new_polygon])
                        polygon_list.append(new_polygon)

        return polygon_list

    def get_divider_line(self,patch_box,patch_angle,layer_name,location, pc_range):
        if layer_name not in self.map_explorer[location].map_api.non_geometric_line_layers:
            raise ValueError("{} is not a line layer".format(layer_name))

        if layer_name == 'traffic_light':
            return None

        patch_x = patch_box[0]
        patch_y = patch_box[1]

        patch = self.get_patch_coord_xyxy(patch_box, patch_angle, pc_range)

        line_list = []
        records = getattr(self.map_explorer[location].map_api, layer_name)
        for record in records:
            line = self.map_explorer[location].map_api.extract_line(record['line_token'])
            if line.is_empty:  # Skip lines without nodes.
                continue

            new_line = line.intersection(patch)
            if not new_line.is_empty:
                new_line = affinity.rotate(new_line, -patch_angle, origin=(patch_x, patch_y), use_radians=False)
                new_line = affinity.affine_transform(new_line,
                                                     [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
                line_list.append(new_line)

        return line_list

    def get_ped_crossing_line(self, patch_box, patch_angle, location, pc_range):
        patch_x = patch_box[0]
        patch_y = patch_box[1]

        patch = self.get_patch_coord_xyxy(patch_box, patch_angle, pc_range)
        polygon_list = []
        records = getattr(self.map_explorer[location].map_api, 'ped_crossing')
        # records = getattr(self.nusc_maps[location], 'ped_crossing')
        for record in records:
            polygon = self.map_explorer[location].map_api.extract_polygon(record['polygon_token'])
            if polygon.is_valid:
                new_polygon = polygon.intersection(patch)
                if not new_polygon.is_empty:
                    new_polygon = affinity.rotate(new_polygon, -patch_angle,
                                                      origin=(patch_x, patch_y), use_radians=False)
                    new_polygon = affinity.affine_transform(new_polygon,
                                                            [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
                    if new_polygon.geom_type == 'Polygon':
                        new_polygon = MultiPolygon([new_polygon])
                    polygon_list.append(new_polygon)

        return polygon_list

    def sample_pts_from_line(self, line):
        if self.fixed_num < 0:
            distances = np.arange(0, line.length, self.sample_dist)
            sampled_points = np.array([list(line.interpolate(distance).coords) for distance in distances])[...,:2].reshape(-1, 2)
        else:
            # fixed number of points, so distance is line.length / self.fixed_num
            distances = np.linspace(0, line.length, self.fixed_num)
            sampled_points = np.array([list(line.interpolate(distance).coords) for distance in distances])[...,:2].reshape(-1, 2)


        num_valid = len(sampled_points)

        if not self.padding or self.fixed_num > 0:
            return sampled_points, num_valid

        # fixed distance sampling need padding!
        num_valid = len(sampled_points)

        if self.fixed_num < 0:
            if num_valid < self.num_samples:
                padding = np.zeros((self.num_samples - len(sampled_points), 2))
                sampled_points = np.concatenate([sampled_points, padding], axis=0)
            else:
                sampled_points = sampled_points[:self.num_samples, :]
                num_valid = self.num_samples


        return sampled_points, num_valid

