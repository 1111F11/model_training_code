import copy

import numpy as np
from mmdet3d.registry import DATASETS
from .semantic.rasterize import preprocess_map, preprocess_map_v2
from .semantic.utils import label_onehot_encoding
from mmengine.structures import InstanceData, PixelData
from .hozon_local_map_dataset_v2 import HozonLocalMapDatasetV2
import torch
from mmseg.structures import SegDataSample
from typing import Callable, List, Optional, Set, Union
from .hozon_local_map_dataset import sample_pts_from_line
@DATASETS.register_module()
class HozonLocalMapSemanticDatasetV2(HozonLocalMapDatasetV2):
    r"""NuScenes Dataset.

    This datset add static map elements
    """
    def __init__(self,
                 map_ann_file=None, 
                 queue_length=1, 
                 sample_dist=1,
                 pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                 overlap_test=False, 
                 fixed_ptsnum_per_line=-1,
                 fixed_ptsnum_per_polygon=5,
                 eval_use_same_gt_sample_num_flag=False,
                 padding_value=-10000,
                 map_classes=None,
                 map_classes_polygon=None,
                 map_lane_shape_classes=None,
                 map_lane_color_classes=None,
                 map_lane_split_classes=None,
                 noise='None',
                 noise_std=0,
                 code_size=2,
                 lane_method_para='polyline',
                 bezier_method='bezier_Endpointfixed',
                 bezier_method_para=dict(n_control=5),
                 is_vis_on_test=False,
                 data_batch_type='lane_type',
                 metainfo_map=None,
                 thickness =1,
                 angle_class = 36,
                 bev_size=(200,200),
                 *args, 
                 **kwargs):
        super().__init__(map_ann_file, queue_length, sample_dist,pc_range,
                 overlap_test, fixed_ptsnum_per_line,fixed_ptsnum_per_polygon,eval_use_same_gt_sample_num_flag,
                 padding_value,map_classes,map_classes_polygon,
                 noise,noise_std,code_size,
                 lane_method_para, bezier_method,bezier_method_para,
                 is_vis_on_test,data_batch_type,metainfo_map, *args, **kwargs)
        
        self.canvas_size = bev_size
        self.thickness = thickness
        self.angle_class = angle_class
        self.pc_range = pc_range
        self.num_map_classes = len(map_classes)
        self.num_map_classes_shape = len(map_lane_shape_classes)
        self.map_lane_split_classes = map_lane_split_classes
        self.num_map_classes_split = len(map_lane_split_classes)

    def get_semantic_map(self, vectors, labels, num_map_classes):
        # vectors = self.get_vectors(rec)
        # convert to sample lines
        vectors = [self.vector_map.sample_pts_from_line(vector) for vector in vectors]
        # filter out -1
        filtered_vectors = []
        assert len(vectors) == len(labels)
        for i in range(len(vectors)):
            if labels[i] < 0:
                continue
            filtered_vectors.append({
                'pts': vectors[i][0],
                'pts_num': vectors[i][1],
                'type': int(labels[i])
            })
        #self.patch_size: patch_x, patch_y, patch_h, patch_w, x->w, y->h
        # self.canvas_size: canvas_h,canvas_w
        # instance_masks, forward_masks, backward_masks = preprocess_map(
        #     filtered_vectors, self.patch_size, self.canvas_size, len(self.MAPCLASSES), self.thickness, self.angle_class)
        instance_masks, forward_masks, backward_masks = preprocess_map_v2(
            filtered_vectors, self.patch_size, self.canvas_size, num_map_classes, self.thickness, self.angle_class, self.pc_range)
        semantic_masks = instance_masks != 0
        semantic_masks = torch.cat(
            [(~torch.any(semantic_masks, axis=0)).unsqueeze(0), semantic_masks])
        instance_masks = instance_masks.sum(0)
        # forward_oh_masks = label_onehot_encoding(
        #     forward_masks, self.angle_class+1)
        # backward_oh_masks = label_onehot_encoding(
        #     backward_masks, self.angle_class+1)
        # direction_masks = forward_oh_masks + backward_oh_masks
        # direction_masks = direction_masks / direction_masks.sum(0)
        return (semantic_masks, instance_masks)
        # return (semantic_masks, instance_masks, forward_masks, backward_masks, direction_masks)
    

    # def vectormap_pipeline(self, example):
    #     '''
    #     `example` type: <class 'dict'>
    #         keys: 'img_metas', 'gt_bboxes_3d', 'gt_labels_3d', 'img';
    #               all keys type is 'DataContainer';
    #               'img_metas' cpu_only=True, type is dict, others are false;
    #               'gt_labels_3d' shape torch.size([num_samples]), stack=False,
    #                             padding_value=0, cpu_only=False
    #               'gt_bboxes_3d': stack=False, cpu_only=True
    #     '''
    #     super().vectormap_pipeline(example)
    #     anns_results, raw_instances = self.vector_map.gen_vectorized_samples(self.pc_range, example)
    #     if anns_results is None:
    #         return None
    #     gt_vecs_label = anns_results['gt_vecs_label']
    #     gt_vecs_label_lane_shape = anns_results['gt_vecs_label_lane_shape']
    #     gt_vecs_label_lane_color = anns_results['gt_vecs_label_lane_color']
    #     gt_vecs_pts_loc = anns_results['gt_vecs_pts_loc']

    #     gt_instances_lane_filter = InstanceData()
    #     # gt_instances_lane = example['data_samples'].gt_instances_lane
    #     gt_instances_lane_filter.lanes_type = gt_vecs_label
    #     gt_instances_lane_filter.lanes_color = gt_vecs_label_lane_shape
    #     gt_instances_lane_filter.lanes_shape = gt_vecs_label_lane_color
    #     gt_instances_lane_filter.lanes_3d = gt_vecs_pts_loc
    #     example['data_samples'].gt_instances_lane = gt_instances_lane_filter
    #     #-------------------------------------------------------------------------------
    #     semamtic_anns = self.get_semantic_map(raw_instances['raw_vectors'], raw_instances['raw_labels'])
    #     gt_semantic_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[0]))
    #     gt_instance_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[1].unsqueeze(0)))
    #     # gt_forward_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[2].unsqueeze(0)))
    #     # gt_backward_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[3].unsqueeze(0)))
    #     gt_direction_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[4]))
    #     # example['data_samples'].gt_seg_lane = (gt_sem_seg,gt_instance_seg,gt_direction_seg,
    #     #                                         gt_forward_seg,gt_backward_seg)
    #     example['data_samples'].gt_semantic_seg = gt_semantic_seg
    #     example['data_samples'].gt_instance_seg = gt_instance_seg
    #     example['data_samples'].gt_direction_seg = gt_direction_seg
    #     #-------------------------------------------------------------------------------------
    #     ####### for debug #############
    #     ####### debug for segment visualize #############
    #     # self.debug_save_img(example, semamtic_anns)
    #     return example

    def segment_pipeline(self, example, raw_instances):
        '''
        `example` type: <class 'dict'>
            keys: 'img_metas', 'gt_bboxes_3d', 'gt_labels_3d', 'img';
                  all keys type is 'DataContainer';
                  'img_metas' cpu_only=True, type is dict, others are false;
                  'gt_labels_3d' shape torch.size([num_samples]), stack=False,
                                padding_value=0, cpu_only=False
                  'gt_bboxes_3d': stack=False, cpu_only=True
        '''
        semamtic_anns_empty = torch.zeros((0,self.canvas_size[0], self.canvas_size[1]), dtype=torch.long)
        gt_semantic_seg_empty = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns_empty))#(9,H,W)

        # example = super().vectormap_pipeline(example)
        if len(example['data_samples'].gt_instances_lane) == 0:
            example['data_samples'].gt_semantic_seg = gt_semantic_seg_empty
            example['data_samples'].gt_semantic_seg_shape = gt_semantic_seg_empty
            example['data_samples'].gt_semantic_seg_split = gt_semantic_seg_empty
            return example
        
        #-------------------------------------------------------------------------------
        semamtic_anns = self.get_semantic_map(raw_instances['raw_vectors'], raw_instances['raw_labels'], self.num_map_classes)
        gt_semantic_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[0]))#(9,H,W)
        gt_instance_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[1].unsqueeze(0)))
        # gt_direction_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[4]))
        example['data_samples'].gt_semantic_seg = gt_semantic_seg
        example['data_samples'].gt_instance_seg = gt_instance_seg
        # example['data_samples'].gt_direction_seg = gt_direction_seg

        #-------------------------------------------------------------------------------
        raw_labels_shape = [attr_[0] for attr_ in raw_instances['raw_attr']]
        semamtic_anns_shape = self.get_semantic_map(raw_instances['raw_vectors'], raw_labels_shape, self.num_map_classes_shape)
        gt_semantic_seg_shape = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns_shape[0]))
        example['data_samples'].gt_semantic_seg_shape = gt_semantic_seg_shape

        #-------------------------------------------------------------------------------
        raw_labels_split = [attr_[2] for attr_ in raw_instances['raw_attr']]
        semamtic_anns_split = self.get_semantic_map(raw_instances['raw_vectors'], raw_labels_split, self.num_map_classes_split)
        gt_semantic_seg_split = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns_split[0]))
        example['data_samples'].gt_semantic_seg_split = gt_semantic_seg_split

        #-------------------------------------------------------------------------------------
        ####### for debug #############
        ####### debug for segment visualize #############
        # self.debug_save_img(example, semamtic_anns, 'senmantic')
        # self.debug_save_img(example, semamtic_anns_shape, 'senmantic_shape')
        # self.debug_save_img(example, semamtic_anns_split, 'senmantic_split')
        return example
    
    def prepare_train_data(self, index):
        """
        Training data preparation.
        Args:
            index (int): Index for accessing the target data.
        Returns:
            dict: Training data dict of the corresponding index.
        """
        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
        example = self.pipeline(input_dict)
        if example == None:
            return None
        example, raw_instances = self.vectormap_pipeline(example)
        if example is None:
            return None
        example = self.segment_pipeline(example, raw_instances)
        return example

    def debug_save_img(self, example, semamtic_anns, task):
        from copy import deepcopy
        from PIL import Image
        import os
        import shutil
        from pathlib import Path
        from tools.visual.utils.renderer import Renderer
        base_path = 'visual/visual_seg'
        name = example['data_samples'].img_path[0].rsplit('/',1)[-1].split('.')[0]
        Path(base_path,name).mkdir(parents=True, exist_ok=True)
        semantic_path = os.path.join(base_path,name, f"SEMANTIC_{task}.png")
        semantic_mask = semamtic_anns[0].cpu().numpy()
        # semantic_mask = semantic_mask.astype('uint8') * 255
        # semantic_mask = np.moveaxis(semantic_mask, 0, -1)
        for filename in example['data_samples'].img_path:
            shutil.copy(filename, os.path.join(base_path,name))
        # Image.fromarray(semantic_mask[...,1:4]).save(semantic_path)
        if task == 'senmantic':
            map_lane_type_classes = self.MAPCLASSES
            cat2id = {name: i for i, name in enumerate(map_lane_type_classes)}
            show_type='type'
        elif task == 'senmantic_shape':
            map_lane_shape_classes = self.MAP_LANE_SHAPE_CLASSES
            cat2id = {name: i for i, name in enumerate(map_lane_shape_classes)}
            show_type='shape'
        elif task == 'senmantic_split':
            cat2id = {name: i for i, name in enumerate(self.map_lane_split_classes)}
            show_type='split'
        render = Renderer(cat2id, None, dataset='hozon', show_type=show_type)
        render_img = render.render_bev_from_mask(semantic_mask[1:])
        Image.fromarray(render_img).save(semantic_path)

  
def points2polynomial(points):
    '''
    points: (N,3)
    polynomial: (N)
    '''
    # 对这组数据进行三次多项式拟合
    x = points[:,0]
    y = points[:,1]
    c = np.polyfit(x, y, 3)
    c = c[::-1]
    return c

def output_to_vecs(detection):
    box3d = detection['boxes_3d'].numpy()
    scores = detection['scores_3d'].numpy()
    labels = detection['labels_3d'].numpy()
    if 'scores_lane_shape_3d' in detection:
        # scores_lane_loc = detection['scores_lane_loc_3d'].numpy()
        # labels_lane_loc = detection['labels_lane_loc_3d'].numpy()
        scores_lane_shape = detection['scores_lane_shape_3d'].numpy()
        labels_lane_shape = detection['labels_lane_shape_3d'].numpy()
        scores_lane_color = detection['scores_lane_color_3d'].numpy()
        labels_lane_color = detection['labels_lane_color_3d'].numpy()
    pts = detection['pts_3d'].numpy()

    vec_list = []
    for i in range(box3d.shape[0]):
        vec = dict(
            bbox = box3d[i], # xyxy
            label=labels[i],
            score=scores[i],
            pts=pts[i],
        )
        if 'scores_lane_loc_3d' in detection:
            vec.update(dict(
                # label_lane_loc=labels_lane_loc[i],
                # score_lane_loc=scores_lane_loc[i],
                label_lane_shape=labels_lane_shape[i],
                score_lane_shape=scores_lane_shape[i],
                label_lane_color=labels_lane_color[i],
                score_lane_color=scores_lane_color[i],
            ))
        vec_list.append(vec)
    return vec_list
