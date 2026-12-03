import copy

import numpy as np
from mmdet3d.registry import DATASETS
from mmdet3d.datasets import NuScenesDataset
# from .hozon_dataset import HozonDataset
from projects.BEVFusion.bevfusion.hozon_dataset import HozonDataset
import mmcv
import os
from os import path as osp
import torch
import numpy as np
import json
import pickle
from .lane_utils.bezier_lane import BezierLane
from .lane_utils.vector_map import VectorizedLocalMap
from .lane_utils.lidar_instance_line import LiDARInstanceLines
from typing import Callable, List, Optional, Set, Union

from mmengine.structures import InstanceData
mapping_id_EP40 = {
        'camera-71': 'CAM_FRONT_NARROW',
        'camera-73': 'CAM_FRONT_WIDE',
        'camera-75': 'CAM_BACK_LEFT',
        'camera-76': 'CAM_FRONT_LEFT',
        'camera-77': 'CAM_BACK_RIGHT',
        'camera-78': 'CAM_FRONT_RIGHT',
        'camera-83': 'CAM_BACK',
    }

@DATASETS.register_module()
class HozonLocalMapDataset(HozonDataset):
    r"""NuScenes Dataset.

    This datset add static map elements
    """
    # MAPCLASSES = ('normal', 'road_edge', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion')
    # METAINFOMAP = {
    #     'classes':
    #     ('normal', 'road_edge', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion')}
    # MAPCLASSES = ('normal', 'fishbone', 'stop_lane', 'merge_diversion', 'split_diversion')
    MAPCLASSES = ['normal', 'fishbone', 'stop_line', 'crosswalk', 'left_waiting_zone', 'straight_waiting_zone', 'cross_guide_line']

    METAINFOMAP = {'classes':MAPCLASSES}
    
    def __init__(self,
                 map_ann_file=None, 
                 queue_length=4, 
                #  bev_size=(200, 200), 
                 sample_dist=1,
                 pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                 overlap_test=False, 
                 fixed_ptsnum_per_line=-1,
                 eval_use_same_gt_sample_num_flag=False,
                 padding_value=-10000,
                 map_classes=None,
                 map_lane_shape_classes=None,
                 map_lane_color_classes=None,
                 noise='None',
                 noise_std=0,
                 code_size=2,
                 lane_method_para='polyline',
                 bezier_method='bezier_Endpointfixed',
                 bezier_method_para=dict(n_control=5),
                 is_vis_on_test=False,
                 data_batch_type='lane_type',
                 metainfo_map=None,
                 *args, 
                 **kwargs):
        self.metainfo_map = metainfo_map
        self.MAPCLASSES = self.get_map_classes(map_classes)
        self.NUM_MAPCLASSES = len(self.MAPCLASSES)
        self.set_mapinfo_map()
        super().__init__(*args, **kwargs)
        self.map_ann_file = map_ann_file

        self.queue_length = queue_length
        self.overlap_test = overlap_test
        # self.bev_size = bev_size
        self.data_batch_type = data_batch_type
        self.curve_bin = 4
        # if map_lane_loc_classes is not None:
        #     self.MAP_LANE_LOC_CLASSES = map_lane_loc_classes
        #     self.NUM_MAP_LANE_LOC_CLASSES = len(self.MAP_LANE_LOC_CLASSES)

        if map_lane_shape_classes is not None:
            self.MAP_LANE_SHAPE_CLASSES = map_lane_shape_classes
            self.NUM_MAP_LANE_SHAPE_CLASSES = len(self.MAP_LANE_SHAPE_CLASSES)

        if map_lane_color_classes is not None:
            self.MAP_LANE_COLOR_CLASSES = map_lane_color_classes
            self.NUM_MAP_LANE_COLOR_CLASSES = len(self.MAP_LANE_COLOR_CLASSES)

        self.pc_range = pc_range
        # patch_h = pc_range[4]-pc_range[1]
        # patch_w = pc_range[3]-pc_range[0]
        patch_w = pc_range[4]-pc_range[1]
        patch_h = pc_range[3]-pc_range[0]
        self.patch_size = (patch_h, patch_w)
        self.padding_value = padding_value
        self.fixed_num = fixed_ptsnum_per_line
        self.eval_use_same_gt_sample_num_flag = eval_use_same_gt_sample_num_flag
        self.lane_method_para = lane_method_para
        if lane_method_para == 'polyline':
            self.vector_map = VectorizedLocalMap(kwargs['data_root'], ann_map=None,
                                patch_size=self.patch_size, map_classes=self.MAPCLASSES, pc_range=pc_range,
                                fixed_ptsnum_per_line=fixed_ptsnum_per_line,sample_dist=sample_dist,
                                padding_value=self.padding_value)
        elif lane_method_para == 'bezier':
            self.bezier_lane = BezierLane(bezier_method, bezier_method_para)
        self.is_vis_on_test = is_vis_on_test
        self.noise = noise
        self.noise_std = noise_std
        self.code_size = code_size
        
       

    def set_mapinfo_map(self):
        if self.metainfo_map is not None and 'classes' in self.metainfo_map:
            # we allow to train on subset of self.METAINFO['classes']
            # map unselected labels to -1
            self.label_mapping_map = {
                i: -1
                for i in range(len(self.METAINFOMAP['classes']))
            }
            self.label_mapping_map[-1] = -1
            for label_idx, name in enumerate(self.metainfo_map['classes']):
                ori_label = self.METAINFOMAP['classes'].index(name)
                self.label_mapping_map[ori_label] = label_idx

            self.num_ins_per_cat_map = {name: 0 for name in self.metainfo_map['classes']}
        else:
            self.label_mapping_map = {
                i: i
                for i in range(len(self.METAINFOMAP['classes']))
            }
            self.label_mapping_map[-1] = -1

            self.num_ins_per_cat_map = {
                name: 0
                for name in self.METAINFOMAP['classes']
            }
        self.metainfo_map['label_mapping'] = self.label_mapping_map
        # from mmengine.logging import print_log
        # from terminaltables import AsciiTable
        # if not self.kwargs.get('lazy_init', False):
        #     # used for showing variation of the number of instances before and
        #     # after through the pipeline
        #     self.show_ins_var = False

        #     # show statistics of this dataset
        #     print_log('-' * 30, 'current')
        #     print_log(f'The length of the dataset: {len(self)}', 'current')
        #     content_show = [['category', 'number']]
        #     for cat_name, num in self.num_ins_per_cat_map.items():
        #         content_show.append([cat_name, num])
        #     table = AsciiTable(content_show)
        #     print_log(
        #         f'The number of instances per category in the dataset:\n{table.table}',  # noqa: E501
        #         'current')

    @classmethod
    def get_map_classes(cls, map_classes=None):
        """Get class names of current dataset.

        Args:
            classes (Sequence[str] | str | None): If classes is None, use
                default CLASSES defined by builtin dataset. If classes is a
                string, take it as a file name. The file contains the name of
                classes where each line contains one class name. If classes is
                a tuple or list, override the CLASSES defined by the dataset.

        Return:
            list[str]: A list of class names.
        """
        if map_classes is None:
            return cls.MAPCLASSES

        if isinstance(map_classes, str):
            # take it as a file path
            class_names = mmcv.list_from_file(map_classes)
        elif isinstance(map_classes, (tuple, list)):
            class_names = map_classes
        else:
            raise ValueError(f'Unsupported type {type(map_classes)} of map classes.')

        return class_names
    
    def vectormap_pipeline(self, example):
        '''
        `example` type: <class 'dict'>
            keys: 'img_metas', 'gt_bboxes_3d', 'gt_labels_3d', 'img';
                  all keys type is 'DataContainer';
                  'img_metas' cpu_only=True, type is dict, others are false;
                  'gt_labels_3d' shape torch.size([num_samples]), stack=False,
                                padding_value=0, cpu_only=False
                  'gt_bboxes_3d': stack=False, cpu_only=True
        '''
        gt_instances_lane_empty = InstanceData()
        gt_instances_lane_empty.lanes_type = torch.zeros((0,), dtype=torch.long)
        gt_instances_lane_empty.lanes_color = torch.zeros((0,), dtype=torch.long)
        gt_instances_lane_empty.lanes_shape = torch.zeros((0,), dtype=torch.long)
        gt_instances_lane_empty.lanes_split = torch.zeros((0,), dtype=torch.long)
        gt_instances_lane_empty.lanes_3d = torch.zeros((0,), dtype=torch.long)
        
        gt_instances_3d_empty = InstanceData()
        gt_instances_3d_empty.bboxes_3d = torch.zeros((0,), dtype=torch.long)
        gt_instances_3d_empty.labels_3d = torch.zeros((0,), dtype=torch.long)

        if len(example['data_samples'].gt_instances_lane) == 0 and len(example['data_samples'].gt_instances_3d) != 0:
            # example['data_samples'].gt_instances_lane = gt_instances_lane_empty
            # example['data_samples'].gt_instances_lane_arrow = gt_instances_lane_empty
            # example['data_samples'].gt_instances_lane_splitpoint = gt_instances_lane_empty
            # return example, None
            return None, None
        elif len(example['data_samples'].gt_instances_lane) == 0 and len(example['data_samples'].gt_instances_3d) == 0:
            return None, None
        
        anns_results= None
        anns_results_arrow = None
        anns_results_splitpoint = None
        # -----------------------------------------------------------------------------
        if 'lanes_3d' in example['data_samples'].gt_instances_lane:
            anns_results, raw_anns_result = self.vector_map.gen_vectorized_samples_v2(self.pc_range, example)
            

        if 'lanes_3d_arrow' in example['data_samples'].gt_instances_lane_arrow:
            # anns_results_arrow, _ = self.vector_map.gen_vectorized_samples_arrow(self.pc_range, example)
            anns_results_arrow, _ = self.vector_map.gen_vectorized_samples_arrow_v2(self.pc_range, example)

        if 'lanes_3d_splitpoint' in example['data_samples'].gt_instances_lane_splitpoint:
            # anns_results_arrow, _ = self.vector_map.gen_vectorized_samples_arrow(self.pc_range, example)
            anns_results_splitpoint, _ = self.vector_map.gen_vectorized_samples_splitpoint(self.pc_range, example)
        # ------------------------------------------------------------------------------
        
        if anns_results is None and len(example['data_samples'].gt_instances_3d) == 0:
            return None, None
        elif anns_results is None and len(example['data_samples'].gt_instances_3d) != 0:
            example['data_samples'].gt_instances_lane = gt_instances_lane_empty
            example['data_samples'].gt_instances_lane_arrow = gt_instances_lane_empty
            example['data_samples'].gt_instances_lane_splitpoint = gt_instances_lane_empty
            return example, None
        elif anns_results is not None and len(example['data_samples'].gt_instances_3d) == 0:
            example['data_samples'].gt_instances_3d = gt_instances_3d_empty

        gt_vecs_label = anns_results['gt_vecs_label']
        gt_vecs_label_lane_shape = anns_results['gt_vecs_label_lane_shape']
        gt_vecs_label_lane_color = anns_results['gt_vecs_label_lane_color']
        gt_vecs_label_lane_split = anns_results['gt_vecs_label_lane_split']
        gt_vecs_pts_loc = anns_results['gt_vecs_pts_loc']

        gt_instances_lane_filter = InstanceData()
        # gt_instances_lane = example['data_samples'].gt_instances_lane
        gt_instances_lane_filter.lanes_type = gt_vecs_label
        gt_instances_lane_filter.lanes_color = gt_vecs_label_lane_color
        gt_instances_lane_filter.lanes_shape = gt_vecs_label_lane_shape
        gt_instances_lane_filter.lanes_split = gt_vecs_label_lane_split
        gt_instances_lane_filter.lanes_3d = gt_vecs_pts_loc
        example['data_samples'].gt_instances_lane = gt_instances_lane_filter

        gt_instances_lane_arrow = InstanceData()

        if anns_results_arrow is not None:
            gt_instances_lane_arrow.lanes_3d = anns_results_arrow['gt_vecs_pts_loc']
            gt_instances_lane_arrow.lanes_type = anns_results_arrow['gt_vecs_label']
            gt_instances_lane_arrow.lanes_color = torch.ones_like(anns_results_arrow['gt_vecs_label']) * -1
            gt_instances_lane_arrow.lanes_shape = torch.ones_like(anns_results_arrow['gt_vecs_label']) * -1
            gt_instances_lane_arrow.lanes_split = torch.ones_like(anns_results_arrow['gt_vecs_label']) * -1
        else:
            gt_instances_lane_arrow = gt_instances_lane_empty
        
        example['data_samples'].gt_instances_lane_arrow = gt_instances_lane_arrow

        gt_instances_lane_splitpoint = InstanceData()

        if anns_results_splitpoint is not None:
            gt_instances_lane_splitpoint.lanes_3d = anns_results_splitpoint['gt_vecs_pts_loc']
            gt_instances_lane_splitpoint.lanes_type = anns_results_splitpoint['gt_vecs_label']
            gt_instances_lane_splitpoint.lanes_color = torch.ones_like(anns_results_splitpoint['gt_vecs_label']) * -1
            gt_instances_lane_splitpoint.lanes_shape = torch.ones_like(anns_results_splitpoint['gt_vecs_label']) * -1
            gt_instances_lane_splitpoint.lanes_split = torch.ones_like(anns_results_splitpoint['gt_vecs_label']) * -1
        else:
            gt_instances_lane_splitpoint = gt_instances_lane_empty
        
        example['data_samples'].gt_instances_lane_splitpoint = gt_instances_lane_splitpoint
       
        ####### for debug #############
        # from projects.BEVLane.lane.pipelines.utils import save_img_bevlane
        # gt_shifts_pts = gt_instances_3d.gt_lanes.shift_fixed_num_sampled_points_v2
        # imgs = example['images']
        # lidar2img_rt = example['lidar2img']
        # filenames = example['img_path']
        # for img, lidar2img, filename in zip(imgs, lidar2img_rt, filenames):
        #     save_img_bevlane(gt_shifts_pts, img, lidar2img,keyward=filename, max_distance=120,thickness=-1)
        ###################################
        return example,raw_anns_result
    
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
        example, _ = self.vectormap_pipeline(example)
        if example is None:
            return None
        return example
        # try:
        #     example = self.pipeline(input_dict)
        # except Exception as e:
        #     for _ in range(3):
        #         print(f"---- img_filename: {input_dict['img_filename'][0]}")
        #     print(f'errorMessage: {e}')
        #     exit(0)
        # if self.lane_method_para == 'polyline':
        #     example = self.vectormap_pipeline(example, input_dict)
        # elif self.lane_method_para == 'bezier':
        #     example = self.bezier_pipeline(example,input_dict)
        # if self.filter_empty_gt and \
        #         (example is None or ~(example['gt_labels_3d_lane']._data != -1).any()):
        #     return None

    def prepare_test_data(self, index):
        """Prepare data for testing.

        Args:
            index (int): Index for accessing the target data.

        Returns:
            dict: Testing data dict of the corresponding index.
        """
        if self.is_vis_on_test:
            self.test_mode = False
        input_dict = self.get_data_info(index)
        example = self.pipeline(input_dict)
        if self.is_vis_on_test:
            if self.lane_method_para == 'polyline':
                example = self.vectormap_pipeline(example, input_dict)
            # elif self.lane_method_para == 'bezier':
            #     example = self.bezier_pipeline(example,input_dict)
            # else:
            #     raise NotImplementedError
        return example

    def __getitem__(self, idx):
        """Get item from infos according to the given index.
        Returns:
            dict: Data dictionary of the corresponding index.
        """
        if self.test_mode:
            return self.prepare_test_data(idx)
        while True:
            data = self.prepare_train_data(idx)
            if data is None:
                idx = self._rand_another()
                continue
            return data
        
    def _format_gt(self):
        gt_annos = []
        print('Start to convert gt map format...')
        assert self.map_ann_file is not None
        if (not os.path.exists(self.map_ann_file)) :
            dataset_length = len(self)
            print('dataset_length:',dataset_length)
            prog_bar = mmcv.ProgressBar(dataset_length)
            mapped_class_names = self.MAPCLASSES
            for sample_id in range(dataset_length):
                # sample_token = self.data_infos[sample_id]['token']
                gt_anno = {}
                # gt_anno['sample_token'] =gt_vec.coords sample_token
                # gt_sample_annos = []
                gt_sample_dict = {}
                input_dict = self.get_data_info(sample_id) ### add 
                gt_sample_dict = self.vectormap_pipeline(gt_sample_dict, input_dict)
                gt_labels = gt_sample_dict['gt_labels_3d'].data.numpy()
                gt_vecs = gt_sample_dict['gt_bboxes_3d'].data.instance_list
                gt_vec_list = []
                for i, (gt_label, gt_vec) in enumerate(zip(gt_labels, gt_vecs)):
                    name = mapped_class_names[gt_label]
                    anno = dict(
                        pts=np.array(list(gt_vec.coords)),
                        pts_num=len(list(gt_vec.coords)),
                        cls_name=name,
                        type=gt_label,
                    )
                    gt_vec_list.append(anno)
                gt_anno['vectors']=gt_vec_list
                gt_annos.append(gt_anno)

                prog_bar.update()
            nusc_submissions = {
                'GTs': gt_annos
            }
            print('\n GT anns writes to', self.map_ann_file)
            mmcv.dump(nusc_submissions, self.map_ann_file)
        else:
            print(f'{self.map_ann_file} exist, not update')

    def _format_bbox(self, results, jsonfile_prefix=None,suffix='hozon'):
        """Convert the results to the standard format.

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str): The prefix of the output jsonfile.
                You can specify the output directory/filename by
                modifying the jsonfile_prefix. Default: None.

        Returns:
            str: Path of the output json file.
        """
        assert self.map_ann_file is not None
        pred_annos = []
        mapped_class_names = self.MAPCLASSES
        # if 'labels_lane_loc_3d' in results[0]:
            # lane_loc_mapped_class_names = self.MAP_LANE_LOC_CLASSES
        lane_shape_mapped_class_names = self.MAP_LANE_SHAPE_CLASSES
            # lane_color_mapped_class_names = self.MAP_LANE_COLOR_CLASSES
        print('Start to convert map detection format...')
        for sample_id, det in enumerate(mmcv.track_iter_progress(results)):
            pred_anno = {}
            vecs = output_to_vecs(det)
            # sample_token = self.data_infos[sample_id]['token']
            # pred_anno['sample_token'] = sample_token
            pred_vec_list=[]
            for i, vec in enumerate(vecs):
                anno = dict(
                    pts=vec['pts'],
                    pts_num=len(vec['pts']),
                    cls_name=mapped_class_names[vec['label']],
                    type=vec['label'],
                    confidence_level=vec['score'],
                )
                if 'label_lane_loc' in vec:
                    anno.update(dict(
                        label_lane_loc_cls_name=lane_loc_mapped_class_names[vec['label_lane_loc']],
                        label_lane_loc_type=vec['label_lane_loc'],
                        label_lane_loc_confidence_level=vec['score_lane_loc'],

                        label_lane_shape_cls_name=lane_shape_mapped_class_names[vec['label_lane_shape']],
                        label_lane_shape_type=vec['label_lane_shape'],
                        label_lane_shape_confidence_level=vec['score_lane_shape'],

                        label_lane_color_cls_name=lane_color_mapped_class_names[vec['label_lane_color']],
                        label_lane_color_type=vec['label_lane_color'],
                        label_lane_color_confidence_level=vec['score_lane_color'],
                    ))
                pred_vec_list.append(anno)

            pred_anno['vectors'] = pred_vec_list
            pred_annos.append(pred_anno)

        if not os.path.exists(self.map_ann_file):
            self._format_gt()
        else:
            print(f'{self.map_ann_file} exist, not update')

        nusc_submissions = {
            'meta': self.modality,
            'results': pred_annos,
        }

        mmcv.mkdir_or_exist(jsonfile_prefix)
        res_path = osp.join(jsonfile_prefix, 'hozon_map_results.json')
        print('Results writes to', res_path)
        mmcv.dump(nusc_submissions, res_path)
        return res_path

    def to_gt_vectors(self,
                      gt_dict):
        gt_labels = gt_dict['gt_labels_3d'].data
        gt_instances = gt_dict['gt_bboxes_3d'].data.instance_list

        gt_vectors = []

        for gt_instance, gt_label in zip(gt_instances, gt_labels):
            pts, pts_num = sample_pts_from_line(gt_instance, patch_size=self.patch_size)
            gt_vectors.append({
                'pts': pts,
                'pts_num': pts_num,
                'type': int(gt_label)
            })
        vector_num_list = {}
        for i in range(self.NUM_MAPCLASSES):
            vector_num_list[i] = []
        for vector in gt_vectors:
            if vector['pts_num'] >= 2:
                vector_num_list[vector['type']].append((LineString(vector['pts'][:vector['pts_num']]), vector.get('confidence_level', 1)))
        return gt_vectors

    def _evaluate_single(self,
                         result_path,
                         logger=None,
                         metric='chamfer',
                         result_name='pts_bbox'):
        """Evaluation for a single model in nuScenes protocol.

        Args:
            result_path (str): Path of the result file.
            logger (logging.Logger | str | None): Logger used for printing
                related information during evaluation. Default: None.
            metric (str): Metric name used for evaluation. Default: 'bbox'.
            result_name (str): Result name in the metric prefix.
                Default: 'pts_bbox'.

        Returns:
            dict: Dictionary of evaluation details.
        """
        from projects.BEVLane.lane.dataset.map_utils.mean_ap import eval_map
        from projects.BEVLane.lane.dataset.map_utils.mean_ap import format_res_gt_by_classes
        result_path = osp.abspath(result_path)
        detail = dict()
        
        print('Formating results & gts by classes')
        with open(result_path,'r') as f:
            pred_results = json.load(f)
        gen_results = pred_results['results']
        with open(self.map_ann_file,'r') as ann_f:
            gt_anns = json.load(ann_f)
        annotations = gt_anns['GTs']
        cls_gens, cls_gts = format_res_gt_by_classes(result_path,
                                                     gen_results,
                                                     annotations,
                                                     cls_names=self.MAPCLASSES,
                                                     num_pred_pts_per_instance=self.fixed_num,
                                                     eval_use_same_gt_sample_num_flag=self.eval_use_same_gt_sample_num_flag,
                                                     pc_range=self.pc_range, code_size=self.code_size)

        metrics = metric if isinstance(metric, list) else [metric]
        allowed_metrics = ['chamfer', 'iou']
        for metric in metrics:
            if metric not in allowed_metrics:
                raise KeyError(f'metric {metric} is not supported')

        for metric in metrics:
            print('-*'*10+f'use metric:{metric}'+'-*'*10)

            if metric == 'chamfer':
                thresholds = [-0.5,-1.0,-1.5]
            elif metric == 'iou':
                thresholds= np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)
            cls_aps = np.zeros((len(thresholds),self.NUM_MAPCLASSES))

            for i, thr in enumerate(thresholds):
                print('-*'*10+f'threshhold:{thr}'+'-*'*10)
                mAP, cls_ap = eval_map(
                                gen_results,
                                annotations,
                                cls_gens,
                                cls_gts,
                                threshold=thr,
                                cls_names=self.MAPCLASSES,
                                logger=logger,
                                num_pred_pts_per_instance=self.fixed_num,
                                pc_range=self.pc_range,
                                metric=metric,
                                code_size=self.code_size)
                for j in range(self.NUM_MAPCLASSES):
                    cls_aps[i, j] = cls_ap[j]['ap']

            for i, name in enumerate(self.MAPCLASSES):
                print('{}: {}'.format(name, cls_aps.mean(0)[i]))
                detail['NuscMap_{}/{}_AP'.format(metric,name)] =  cls_aps.mean(0)[i]
            print('map: {}'.format(cls_aps.mean(0).mean()))
            detail['NuscMap_{}/mAP'.format(metric)] = cls_aps.mean(0).mean()

            for i, name in enumerate(self.MAPCLASSES):
                for j, thr in enumerate(thresholds):
                    if metric == 'chamfer':
                        detail['NuscMap_{}/{}_AP_thr_{}'.format(metric,name,thr)]=cls_aps[j][i]
                    elif metric == 'iou':
                        if thr == 0.5 or thr == 0.75:
                            detail['NuscMap_{}/{}_AP_thr_{}'.format(metric,name,thr)]=cls_aps[j][i]

        return detail


    def evaluate(self,
                 results,
                 metric='bbox',
                 logger=None,
                 jsonfile_prefix=None,
                 result_names=['pts_bbox'],
                 show=False,
                 out_dir=None,
                 pipeline=None):
        """Evaluation in nuScenes protocol.

        Args:
            results (list[dict]): Testing results of the dataset.
            metric (str | list[str]): Metrics to be evaluated.
            logger (logging.Logger | str | None): Logger used for printing
                related information during evaluation. Default: None.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.
            show (bool): Whether to visualize.
                Default: False.
            out_dir (str): Path to save the visualization results.
                Default: None.
            pipeline (list[dict], optional): raw data loading for showing.
                Default: None.

        Returns:
            dict[str, float]: Results of each evaluation metric.
        """
        result_files, tmp_dir = self.format_results(results, jsonfile_prefix)

        if isinstance(result_files, dict):
            results_dict = dict()
            for name in result_names:
                print('Evaluating bboxes of {}'.format(name))
                ret_dict = self._evaluate_single(result_files[name], metric=metric)
            results_dict.update(ret_dict)
        elif isinstance(result_files, str):
            results_dict = self._evaluate_single(result_files, metric=metric)

        if tmp_dir is not None:
            tmp_dir.cleanup()

        if show:
            self.show(results, out_dir, pipeline=pipeline)
        return results_dict

    def get_cat2imgs(self):
        """Get a dict with class as key and img_ids as values, which will be
        used in :class:`ClassAwareSampler`.

        Returns:
            dict[list]: A dict of per-label image list,
            the item of the dict indicates a label index,
            corresponds to the image index that contains the label.
        """
        # if self.CLASSES is None:
        #     raise ValueError('self.CLASSES can not be None')
        # sort the label index
        len_cat = 0
        if self.data_batch_type == 'curve':
            len_cat = self.curve_bin
        elif self.data_batch_type == 'lane_type':
            len_cat = len(self.MAPCLASSES)
        cat2imgs = {i: [] for i in range(len_cat)}
        for i in range(len(self)):
            cat_ids = set(self.get_cat_ids(i))
            for cat in cat_ids:
                if cat <0:
                    continue
                cat2imgs[cat].append(i)

        for key, value in cat2imgs.items():
            print(key, len(value))
        return cat2imgs

    def get_cat_ids(self, idx: int) -> Set[int]:
        """Get category ids by index. category by classes

        Args:
            idx (int): Index of data.

        Returns:
            list[int]: All categories in the image of specified index.
        """
        if self.data_batch_type == 'curve':
            return self.get_cat_ids_by_curve(idx)
            # return self. get_cat_ids_by_type(idx)
        elif self.data_batch_type == 'lane_type':
            return self. get_cat_ids_by_type(idx)
        else:
            assert 'No support'
    
    def get_cat_ids_by_type(self, idx: int):
        """Get category ids by index. category by classes

        Args:
            idx (int): Index of data.

        Returns:
            list[int]: All categories in the image of specified index.
        """
        info = self.get_data_info(idx)
        gt_labels = info['ann_info']['gt_lanes_type'].tolist()
        return set(gt_labels)

    def get_cat_ids_by_curve(self, idx: int):
        """Get category ids by index. category by classes

        Args:
            idx (int): Index of data.

        Returns:
            list[int]: All categories in the image of specified index.
        """
        info = self.get_data_info(idx)
        cat_list = []
        lanes = info['ann_info']['gt_lanes']
        for lane in lanes:
            c = points2polynomial(lane)
            if (c[0] < 1.0 and c[0] > -1.0):
                curve_category = 0 # 压线
            # elif (c[1] < 1.0 and c[0] > -1.0):
            #     curve_category = 0 # 大角度
            elif c[2] > 1e-4 and c[2] < 8e-4:
                curve_category = 1 # 小弯道
            elif c[2] > 8e-4:
                curve_category = 2 # 大弯道
            else:
                curve_category = 3 # 直线
            cat_list.append(curve_category)
        return cat_list
    
    def parse_ann_info(self, info: dict) -> Union[dict, None]:
        """Process the `instances` in data info to `ann_info`.

        In `Custom3DDataset`, we simply concatenate all the field
        in `instances` to `np.ndarray`, you can do the specific
        process in subclass. You have to convert `gt_bboxes_3d`
        to different coordinates according to the task.

        Args:
            info (dict): Info dict.

        Returns:
            dict or None: Processed `ann_info`.
        """
        # add s or gt prefix for most keys after concat
        # we only process 3d annotations here, the corresponding
        # 2d annotation process is in the `LoadAnnotations3D`
        # in `transforms`
        ann_info = super().parse_ann_info(info)
        name_mapping = {
            'lane': 'gt_lanes',
            'lane_type_label': 'gt_lanes_type',
            'lane_shape_label': 'gt_lanes_shape',
            'lane_color_label': 'gt_lanes_color',
            'lane_split_label': 'gt_lanes_split',
            'lane_arrow': 'gt_lanes_3d_arrow',
            'lane_arrow_label': 'gt_lanes_arrow',
            'lane_splitpoint': 'gt_lanes_3d_splitpoint',
            'lane_splitpoint_label': 'gt_lanes_splitpoint',
        }
        if 'instances_lane' not in info:
            return ann_info

        instances = info['instances_lane']
        # empty gt
        if len(instances) == 0:
            return None
        else:
            keys = []
            for i in range(len(instances)):
                keys.extend(list(instances[i].keys()))
            # ann_info = dict()
            for ann_name in keys:
                temp_anns = [item[ann_name]  for item in instances if ann_name in item]
                # map the original dataset label to training label
                # if 'label' in ann_name and ann_name != 'attr_label':
                #     temp_anns = [
                #         self.label_mapping[item] for item in temp_anns
                #     ]
                if ann_name in name_mapping:
                    mapped_ann_name = name_mapping[ann_name]
                else:
                    mapped_ann_name = ann_name

                if 'label' in ann_name:
                    temp_anns_ = np.array(temp_anns).astype(np.int64)
                elif ann_name in name_mapping:
                    # temp_anns_ = np.array(temp_anns).astype(np.float32)
                    temp_anns_ = [temp.astype(np.float32) for temp in temp_anns]
                else:
                    # temp_anns_ = np.array(temp_anns)
                    temp_anns_ = temp_anns

                ann_info[mapped_ann_name] = temp_anns_
            ann_info['instances_lane'] = info['instances_lane']

            for cat_name in self.metainfo_map['classes']:
                self.num_ins_per_cat_map[cat_name] += 1
            # if 'gt_lanes_type' in ann_info:
            #     for label in ann_info['gt_lanes_type']:
            #         if label != -1:
            #             cat_name = self.metainfo_map['classes'][label]
            #             # cat_name = list(self.metainfo['categories'].keys())[list(self.metainfo['categories'].values()).index(label)]
            #             self.num_ins_per_cat_map[cat_name] += 1
            # elif 'gt_lanes_arrow' in ann_info:
            #     for label in ann_info['gt_lanes_arrow']:
            #         if label != -1:
            #             cat_name = self.metainfo_map['classes'][label]
            #             # cat_name = list(self.metainfo['categories'].keys())[list(self.metainfo['categories'].values()).index(label)]
            #             self.num_ins_per_cat_map[cat_name] += 1


        return ann_info
    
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

def sample_pts_from_line(line, 
                         fixed_num=-1,
                         sample_dist=1,
                         normalize=False,
                         patch_size=None,
                         padding=False,
                         num_samples=250,):
    if fixed_num < 0:
        distances = np.arange(0, line.length, sample_dist)
        sampled_points = np.array([list(line.interpolate(distance).coords) for distance in distances])[...,:2].reshape(-1, 2)
    else:
        # fixed number of points, so distance is line.length / fixed_num
        distances = np.linspace(0, line.length, fixed_num)
        sampled_points = np.array([list(line.interpolate(distance).coords) for distance in distances])[...,:2].reshape(-1, 2)

    if normalize:
        sampled_points = sampled_points / np.array([patch_size[1], patch_size[0]])

    num_valid = len(sampled_points)

    if not padding or fixed_num > 0:
        # fixed num sample can return now!
        return sampled_points, num_valid

    # fixed distance sampling need padding!
    num_valid = len(sampled_points)

    if fixed_num < 0:
        if num_valid < num_samples:
            padding = np.zeros((num_samples - len(sampled_points), 2))
            sampled_points = np.concatenate([sampled_points, padding], axis=0)
        else:
            sampled_points = sampled_points[:num_samples, :]
            num_valid = num_samples

        if normalize:
            sampled_points = sampled_points / np.array([patch_size[1], patch_size[0]])
            num_valid = len(sampled_points)

    return sampled_points, num_valid
