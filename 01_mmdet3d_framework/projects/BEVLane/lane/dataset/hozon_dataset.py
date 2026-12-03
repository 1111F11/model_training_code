import numpy as np
from mmdet3d.registry import DATASETS
from mmdet3d.datasets import NuScenesDataset
from os import path as osp
import mmcv
from mmdet3d.structures.bbox_3d.box_3d_mode import Box3DMode
from mmdet3d.structures.bbox_3d.coord_3d_mode import Coord3DMode
from mmdet3d.structures.bbox_3d.lidar_box3d import LiDARInstance3DBoxes
import time

import torch
from typing import Tuple
# from mmdet3d.datasets.custom_3d import Custom3DDataset
from mmdet3d.datasets.det3d_dataset import Det3DDataset
import pyquaternion
from nuscenes.utils.data_classes import Box as NuScenesBox
import tempfile
import json
from typing import Callable, List, Optional, Set, Union
from projects.BEVLane.lane.dataset.eval.data_classes import DetectionConfig, DetectionMetrics, DetectionMetricDataList
# from projects.BEVLane.lane.dataset.eval.evaluate import DetectionEval
from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v2 import HozonData
# MET_PI = np.pi
# @DATASETS.register_module()
# class HozonDataset(Det3DDataset):
#     r"""HozonDataset Dataset.

#     This class serves as the API for experiments on the NuScenes Dataset.

#     Please refer to `NuScenes Dataset <https://www.nuscenes.org/download>`_
#     for data downloading.

#     Args:
#         ann_file (str): Path of annotation file.
#         pipeline (list[dict], optional): Pipeline used for data processing.
#             Defaults to None.
#         data_root (str): Path of dataset root.
#         classes (tuple[str], optional): Classes used in the dataset.
#             Defaults to None.
#         load_interval (int, optional): Interval of loading the dataset. It is
#             used to uniformly sample the dataset. Defaults to 1.
#         with_velocity (bool, optional): Whether include velocity prediction
#             into the experiments. Defaults to True.
#         modality (dict, optional): Modality to specify the sensor data used
#             as input. Defaults to None.
#         box_type_3d (str, optional): Type of 3D box of this dataset.
#             Based on the `box_type_3d`, the dataset will encapsulate the box
#             to its original format then converted them to `box_type_3d`.
#             Defaults to 'LiDAR' in this dataset. Available options includes.
#             - 'LiDAR': Box in LiDAR coordinates.
#             - 'Depth': Box in depth coordinates, usually for indoor dataset.
#             - 'Camera': Box in camera coordinates.
#         filter_empty_gt (bool, optional): Whether to filter empty GT.
#             Defaults to True.
#         test_mode (bool, optional): Whether the dataset is in test mode.
#             Defaults to False.
#         eval_version (bool, optional): Configuration version of evaluation.
#             Defaults to  'detection_cvpr_2019'.
#         use_valid_flag (bool, optional): Whether to use `use_valid_flag` key
#             in the info file as mask to filter gt_boxes and gt_names.
#             Defaults to False.
#     """
#     # https://github.com/nutonomy/nuscenes-devkit/blob/57889ff20678577025326cfc24e57424a829be0a/python-sdk/nuscenes/eval/detection/evaluate.py#L222 # noqa
#     ErrNameMapping = {
#         'trans_err': 'mATE',
#         'scale_err': 'mASE',
#         'orient_err': 'mAOE',
#         'vel_err': 'mAVE',
#         'attr_err': 'mAAE'
#     }

#     CLASSES = HozonData.CLASSES
#     def __init__(self,
#                  ann_file,
#                  pipeline=None,
#                  data_root=None,
#                  classes=None,
#                  load_interval=1,
#                  with_velocity=True,
#                  modality=None,
#                  box_type_3d='LiDAR',
#                  filter_empty_gt=True,
#                  test_mode=False,
#                  eval_version='detection_cvpr_2019',
#                  use_valid_flag=False,
#                  config_file='projects/mmdet3d_plugin/datasets/config/detection_hozon.json',
#                  return_gt_info=False,
#                  data_batch_type='class',
#                  no_heading_class=["cone", "trafficbarrier"],
#                  num_alpha_bins=8,dataset_type='HozonDataset',
#                  **kwargs):
#         self.load_interval = load_interval
#         self.use_valid_flag = use_valid_flag
#         self.return_gt_info = return_gt_info
#         self.data_batch_type = data_batch_type
#         self.no_heading_class = no_heading_class
#         self.num_alpha_bins = num_alpha_bins

#         super().__init__(
#             data_root=data_root,
#             ann_file=ann_file,
#             pipeline=pipeline,
#             # classes=classes,
#             modality=modality,
#             box_type_3d=box_type_3d,
#             filter_empty_gt=filter_empty_gt,
#             test_mode=test_mode,
#             **kwargs)
#         self.eval_version = eval_version
#         self.with_velocity = with_velocity
#         if self.modality is None:
#             self.modality = dict(
#                 use_camera=False,
#                 use_lidar=True,
#                 use_radar=False,
#                 use_map=False,
#                 use_external=False,
#             )
#         config_file = config_file
#         self.eval_detection_configs = self.config_factory(config_file)
#         self.dataset_type = dataset_type
    
#     # def load_annotations(self, ann_file):
#     #     """Load annotations from ann_file.

#     #     Args:
#     #         ann_file (str): Path of the annotation file.

#     #     Returns:
#     #         list[dict]: List of annotations sorted by timestamps.
#     #     """
#     #     # print(ann_file.split('.')[-1])
#     #     data = mmcv.load(ann_file,file_format='pkl')
#     #     data_infos = list(sorted(data['infos'], key=lambda e: e['timestamp']))
#     #     data_infos = data_infos[::self.load_interval]
#     #     self.metadata = data['metadata']
#     #     self.version = self.metadata['version']
#     #     return data_infos

#     # def get_data_info(self, index):
#     #     """Get data info according to the given index.

#     #     Args:
#     #         index (int): Index of the sample data to get.

#     #     Returns:
#     #         dict: Data information that will be passed to the data \
#     #             preprocessing pipelines. It includes the following keys:

#     #             - sample_idx (str): Sample index.
#     #             - pts_filename (str): Filename of point clouds.
#     #             - sweeps (list[dict]): Infos of sweeps.
#     #             - timestamp (float): Sample timestamp.
#     #             - img_filename (str, optional): Image filename.
#     #             - lidar2img (list[np.ndarray], optional): Transformations \
#     #                 from lidar to different cameras.
#     #             - ann_info (dict): Annotation info.
#     #     """
#     #     info = self.data_infos[index]
#     #     # standard protocal modified from SECOND.Pytorch
#     #     input_dict = dict(
#     #         sample_idx=info['token'],
#     #         pts_filename=info['lidar_path'],
#     #         # sweeps=info['sweeps'],
#     #         timestamp=info['timestamp'],
#     #         lidar2ego_rots = info['lidar2ego_rotation'],
#     #         lidar2ego_trans = info['lidar2ego_translation']
#     #     )
#     #     if self.return_gt_info:
#     #         input_dict['info'] = info

#     #     if self.modality['use_camera']:
#     #         image_paths = []
#     #         cam_intrinsics = []
#     #         lidar2img_rts = []
#     #         lidar2cam_rts = []
#     #         cam_dist_rts = []
#     #         # sort: front_120, right_front, left_front, rear, left_rear, right_rear
#     #         for cam_type, cam_info in info['cams'].items():
#     #             if 'cam_distort' in cam_info:
#     #                 cam_dist_rts.append(cam_info['cam_distort'])
#     #             image_paths.append(cam_info['data_path'])
#     #             # obtain lidar to image transformation matrix
#     #             intrinsic = cam_info['cam_intrinsic']
#     #             lidar2cam_rt = np.eye(4)
#     #             lidar2cam_rt[:3, :3] = cam_info['lidar2sensor_rotation']
#     #             lidar2cam_rt[:3, 3] = cam_info['lidar2sensor_translation'].T
#     #             viewpad = np.eye(4)
#     #             viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
#     #             lidar2img_rt = (viewpad @ lidar2cam_rt) # change
#     #             lidar2img_rt = np.float32(lidar2img_rt)
#     #             lidar2img_rt = torch.from_numpy(lidar2img_rt)  ### tensor variable retains 4 digits after the decimal point
#     #             lidar2img_rts.append(lidar2img_rt)
#     #             cam_intrinsics.append(viewpad)
#     #             lidar2cam_rts.append(lidar2cam_rt)
#     #         lidar2img_rts = torch.stack(lidar2img_rts)
#     #         input_dict.update(
#     #             dict(
#     #                 img_filename=image_paths,
#     #                 cam_intrinsic=cam_intrinsics,             ### cam_intrinsic is np
#     #                 lidar2img=lidar2img_rts,                  ###  lider2img is tensor
#     #                 lidar2cam=lidar2cam_rts,                  #### lidar2cam is np
#     #                 cam_distort=cam_dist_rts
#     #             ))
            
#     #     if not self.test_mode:
#     #         annos = self.get_ann_info(index)
#     #         input_dict['ann_info'] = annos
        
#     #     input_dict.update(is_debug=False)
        
#     #     # self.gt_boxes = annos
#     #     # self.pred_boxes
#     #     return input_dict
    
#     # def prepare_train_data(self, index):
#     #     """Training data preparation.

#     #     Args:
#     #         index (int): Index for accessing the target data.

#     #     Returns:
#     #         dict: Training data dict of the corresponding index.
#     #     """
#     #     input_dict = self.get_data_info(index)
#     #     if input_dict is None:
#     #         return None
#     #     self.pre_pipeline(input_dict)
#     #     example = self.pipeline(input_dict)
#     #     if self.filter_empty_gt and \
#     #             (example is None or
#     #                 ~(example['gt_labels_3d_ob']._data != -1).any()):
#     #         return None
#     #     return example
    
#     def get_gt_bboxes(self):
#         gt_bboxes = []
#         for index in range(len(self.data_infos)):
#             # info = self.data_infos[index]
#             annos = self.get_ann_info(index)
#             annos['boxes_3d_ob'] = annos.pop('gt_bboxes_3d_ob')
#             annos['scores_3d_ob'] =  np.ones(len(annos['gt_labels_3d_ob']))
#             annos['labels_3d_ob'] = annos.pop('gt_labels_3d_ob')
#             annos_gts=dict(
#                 pts_bbox=annos
#             )
#             gt_bboxes.append(annos_gts)
#         return gt_bboxes

#     def evaluate(self,
#                  results,
#                  metric='bbox',
#                  logger=None,
#                  jsonfile_prefix=None,
#                  result_names=['pts_bbox'],
#                  show=False,
#                  out_dir=None,
#                  pipeline=None):
#         """Evaluation in nuScenes protocol.

#         Args:
#             results (list[dict]): Testing results of the dataset.
#             metric (str | list[str], optional): Metrics to be evaluated.
#                 Default: 'bbox'.
#             logger (logging.Logger | str, optional): Logger used for printing
#                 related information during evaluation. Default: None.
#             jsonfile_prefix (str, optional): The prefix of json files including
#                 the file path and the prefix of filename, e.g., "a/b/prefix".
#                 If not specified, a temp file will be created. Default: None.
#             show (bool, optional): Whether to visualize.
#                 Default: False.
#             out_dir (str, optional): Path to save the visualization results.
#                 Default: None.
#             pipeline (list[dict], optional): raw data loading for showing.
#                 Default: None.

#         Returns:
#             dict[str, float]: Results of each evaluation metric.
#         """
#         pred_files, tmp_dir = self.format_results(results, jsonfile_prefix, 'pred')
#         gts = self.get_gt_bboxes()
#         gt_files, tmp_dir = self.format_results(gts, jsonfile_prefix, 'gt')

#         if isinstance(pred_files, dict):
#             results_dict = dict()
#             for name in result_names:
#                 print('Evaluating bboxes of {}'.format(name))
#                 ret_dict = self._evaluate_single(pred_files[name], gt_files[name])
#             results_dict.update(ret_dict)
#         elif isinstance(pred_files, str):
#             results_dict = self._evaluate_single(pred_files, gt_files)

#         if tmp_dir is not None:
#             tmp_dir.cleanup()

#         # if show or out_dir:
#         #     self.show(results, out_dir, show=show, pipeline=pipeline)
#         return results_dict


#     def get_cat_ids(self, idx):
#         """Get category distribution of single scene.

#         Args:
#             idx (int): Index of the data_info.

#         Returns:
#             dict[list]: for each category, if the current scene
#                 contains such boxes, store a list containing idx,
#                 otherwise, store empty list.
#         """
#         info = self.data_infos[idx]
#         if self.use_valid_flag:
#             mask = info['valid_flag']
#             gt_names = set(info['gt_names'][mask])
#         else:
#             gt_names = set(info['gt_names'])

#         cat_ids = []
#         for name in gt_names:
#             if name in self.CLASSES:
#                 cat_ids.append(self.cat2id[name])
#         return cat_ids

#     def format_results(self, results, jsonfile_prefix=None, suffix='hozon'):
#         """Format the results to json (standard format for COCO evaluation).

#         Args:
#             results (list[dict]): Testing results of the dataset.
#             jsonfile_prefix (str): The prefix of json files. It includes
#                 the file path and the prefix of filename, e.g., "a/b/prefix".
#                 If not specified, a temp file will be created. Default: None.

#         Returns:
#             tuple: Returns (result_files, tmp_dir), where `result_files` is a
#                 dict containing the json filepaths, `tmp_dir` is the temporal
#                 directory created for saving json files when
#                 `jsonfile_prefix` is not specified.
#         """
#         assert isinstance(results, list), 'results must be a list'
#         # assert len(results) == len(self), (
#         #     'The length of results is not equal to the dataset len: {} != {}'.
#         #     format(len(results), len(self)))

#         if jsonfile_prefix is None:
#             tmp_dir = tempfile.TemporaryDirectory()
#             jsonfile_prefix = osp.join(tmp_dir.name, 'results')
#         else:
#             tmp_dir = None

#         # currently the output prediction results could be in two formats
#         # 1. list of dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...)
#         # 2. list of dict('pts_bbox' or 'img_bbox':
#         #     dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...))
#         # this is a workaround to enable evaluation of both formats on nuScenes
#         # refer to https://github.com/open-mmlab/mmdetection3d/issues/449
#         if not ('pts_bbox' in results[0] or 'img_bbox' in results[0]):
#             result_files = self._format_bbox(results, jsonfile_prefix, suffix)
#         else:
#             # should take the inner dict out of 'pts_bbox' or 'img_bbox' dict
#             result_files = dict()
#             for name in results[0]:
#                 print(f'\nFormating bboxes of {name}')
#                 results_ = [out[name] for out in results]
#                 tmp_file_ = osp.join(jsonfile_prefix, name)
#                 result_files.update(
#                     {name: self._format_bbox(results_, tmp_file_, suffix)})
#         return result_files, tmp_dir

#     def _format_bbox(self, results, jsonfile_prefix=None, suffix='hozon'):
#         """Convert the results to the standard format.

#         Args:
#             results (list[dict]): Testing results of the dataset.
#             jsonfile_prefix (str): The prefix of the output jsonfile.
#                 You can specify the output directory/filename by
#                 modifying the jsonfile_prefix. Default: None.

#         Returns:
#             str: Path of the output json file.
#         """
#         nusc_annos = {}
#         mapped_class_names = self.CLASSES

#         print('Start to convert detection format...')
#         for sample_id, det in enumerate(mmcv.track_iter_progress(results)):
#             annos = []
#             boxes = self.output_to_nusc_box(det)
#             sample_token = self.data_infos[sample_id]['token']
#             for i, box in enumerate(boxes):
#                 name = mapped_class_names[box.label]
#                 attr=''
#                 nusc_anno = dict(
#                     sample_token=sample_token,
#                     translation=box.center.tolist(),
#                     size=box.wlh.tolist(),
#                     rotation=box.orientation.elements.tolist(),
#                     velocity=box.velocity[:2].tolist(),
#                     detection_name=name,
#                     detection_score=box.score,
#                     attribute_name=attr)
#                 annos.append(nusc_anno)
#             nusc_annos[sample_token] = annos
#         nusc_submissions = {
#             'meta': self.modality,
#             'results': nusc_annos,
#         }

#         mmcv.mkdir_or_exist(jsonfile_prefix)
#         res_path = osp.join(jsonfile_prefix, 'results_' + suffix  + '.json')
#         print('Results writes to', res_path)
#         mmcv.dump(nusc_submissions, res_path)
#         return res_path
    
#     def _evaluate_single(self,
#                          pred_path,
#                          gt_path,
#                          logger=None,
#                          metric='bbox',
#                          result_name='pts_bbox'):
#         """Evaluation for a single model in nuScenes protocol.

#         Args:
#             result_path (str): Path of the result file.
#             logger (logging.Logger | str | None): Logger used for printing
#                 related information during evaluation. Default: None.
#             metric (str): Metric name used for evaluation. Default: 'bbox'.
#             result_name (str): Result name in the metric prefix.
#                 Default: 'pts_bbox'.

#         Returns:
#             dict: Dictionary of evaluation details.
#         """
#         output_dir = osp.join(*osp.split(pred_path)[:-1])
#         hozon_eval = DetectionEval(
#         config=self.eval_detection_configs,
#         pred_path=pred_path, 
#         gt_path=gt_path,
#         output_dir=output_dir, 
#         eval_set='val')
#         hozon_eval.main(render_curves=False)

#         # record metrics
#         metrics = mmcv.load(osp.join(output_dir, 'metrics_summary.json'))
#         detail = dict()
#         metric_prefix = f'{result_name}_NuScenes'
#         for name in self.CLASSES:
#             for k, v in metrics['label_aps'][name].items():
#                 val = float('{:.4f}'.format(v))
#                 detail['{}/{}_AP_dist_{}'.format(metric_prefix, name, k)] = val
#             for k, v in metrics['label_tp_errors'][name].items():
#                 val = float('{:.4f}'.format(v))
#                 detail['{}/{}_{}'.format(metric_prefix, name, k)] = val
#             for k, v in metrics['tp_errors'].items():
#                 val = float('{:.4f}'.format(v))
#                 detail['{}/{}'.format(metric_prefix,
#                                       self.ErrNameMapping[k])] = val

#         detail['{}/NDS'.format(metric_prefix)] = metrics['nd_score']
#         detail['{}/mAP'.format(metric_prefix)] = metrics['mean_ap']
#         return detail

#     def show(self, results, out_dir, show=False, pipeline=None):
#         """Results visualization.
#         Args:
#             results (list[dict]): List of bounding boxes results.
#             out_dir (str): Output directory of visualization result.
#             show (bool): Whether to visualize the results online.
#                 Default: False.
#             pipeline (list[dict], optional): raw data loading for showing.
#                 Default: None.
#         """
#         assert out_dir is not None, 'Expect out_dir, got none.'
#         pipeline = self._get_pipeline(pipeline)
#         for i, result in enumerate(results):
#             if 'pts_bbox' in result.keys():
#                 result = result['pts_bbox']
#             data_info = self.data_infos[i]
#             pts_path = data_info['lidar_path']
#             file_name = osp.split(pts_path)[-1].split('.')[0]
#             points = self._extract_data(i, pipeline, 'points').numpy()
#             # for now we convert points into depth mode
#             points = Coord3DMode.convert_point(points, Coord3DMode.LIDAR,
#                                                Coord3DMode.DEPTH)
#             inds = result['scores_3d'] > 0.1
#             gt_bboxes = self.get_ann_info(i)['gt_bboxes_3d'].tensor.numpy()
#             show_gt_bboxes = Box3DMode.convert(gt_bboxes, Box3DMode.LIDAR,
#                                                Box3DMode.DEPTH)
#             pred_bboxes = result['boxes_3d'][inds].tensor.numpy()
#             show_pred_bboxes = Box3DMode.convert(pred_bboxes, Box3DMode.LIDAR,
#                                                  Box3DMode.DEPTH)
#             self.show_result(points, show_gt_bboxes, show_pred_bboxes, out_dir,
#                         file_name, show)

#     def output_to_nusc_box(self, detection):
#         """Convert the output to the box class in the nuScenes.

#         Args:
#             detection (dict): Detection results.

#                 - boxes_3d (:obj:`BaseInstance3DBoxes`): Detection bbox.
#                 - scores_3d (torch.Tensor): Detection scores.
#                 - labels_3d (torch.Tensor): Predicted box labels.

#         Returns:
#             list[:obj:`NuScenesBox`]: List of standard NuScenesBoxes.
#         """
#         box3d = detection['boxes_3d']
#         if torch.is_tensor(detection['scores_3d']):
#             scores = detection['scores_3d'].numpy()
#             labels = detection['labels_3d'].numpy()

#             box_gravity_center = box3d.gravity_center.numpy()
#             box_dims = box3d.dims.numpy()
#             box_yaw = box3d.yaw.numpy()
#         else:
#             scores = detection['scores_3d']
#             labels = detection['labels_3d']

#             box_gravity_center = box3d.gravity_center.numpy()
#             box_dims = box3d.dims.numpy()
#             box_yaw = box3d.yaw.numpy()
        

#         # our LiDAR coordinate system -> nuScenes box coordinate system
#         nus_box_dims = box_dims[:, [1, 0, 2]]

#         box_list = []
#         for i in range(len(box3d)):
#             quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=box_yaw[i])
#             velocity = (*box3d.tensor[i, 7:9], 0.0)
#             # velo_val = np.linalg.norm(box3d[i, 7:9])
#             # velo_ori = box3d[i, 6]
#             # velocity = (
#             # velo_val * np.cos(velo_ori), velo_val * np.sin(velo_ori), 0.0)
#             box = NuScenesBox(
#                 box_gravity_center[i],
#                 nus_box_dims[i],
#                 quat,
#                 label=labels[i],
#                 score=scores[i],
#                 velocity=velocity)
#             box_list.append(box)
#         return box_list

#     def config_factory(self, configuration_name: str) -> DetectionConfig:
#         """
#         Creates a DetectionConfig instance that can be used to initialize a NuScenesEval instance.
#         Note that this only works if the config file is located in the nuscenes/eval/detection/configs folder.
#         :param configuration_name: Name of desired configuration in eval_detection_configs.
#         :return: DetectionConfig instance.
#         """
        
#         # Check if config exists.
#         # this_dir = os.path.dirname(os.path.abspath(__file__))
#         # cfg_path = os.path.join(this_dir, 'configs', '%s.json' % configuration_name)
#         # assert os.path.exists(cfg_path), \
#         #     'Requested unknown configuration {}'.format(configuration_name)
#         cfg_path = configuration_name
#         # Load config file and deserialize it.
#         with open(cfg_path, 'r') as f:
#             data = json.load(f)
#         cfg = DetectionConfig.deserialize(data)

#         return cfg

#     def get_cat2imgs(self):
#         """Get a dict with class as key and img_ids as values, which will be
#         used in :class:`ClassAwareSampler`.

#         Returns:
#             dict[list]: A dict of per-label image list,
#             the item of the dict indicates a label index,
#             corresponds to the image index that contains the label.
#         """
#         if self.CLASSES is None:
#             raise ValueError('self.CLASSES can not be None')
#         # sort the label index
#         len_cat = 0
#         if self.data_batch_type == 'class':
#             len_cat = len(self.CLASSES)
#         elif self.data_batch_type == 'heading':
#             len_cat = self.num_alpha_bins
#         elif self.data_batch_type == 'class_heading':
#             reminder_class = len(self.CLASSES) - len(self.no_heading_class)
#             len_cat = reminder_class * self.num_alpha_bins + len(self.no_heading_class)

#         cat2imgs = {i: [] for i in range(len_cat)}
#         for i in range(len(self)):
#             cat_ids = set(self.get_cat_ids(i))
#             for cat in cat_ids:
#                 cat2imgs[cat].append(i)

#         # for key, value in cat2imgs.items():
#         #     print(key, len(value))
#         return cat2imgs

#     def get_cat_ids(self, idx):
#         """Get category ids by index. category by classes

#         Args:
#             idx (int): Index of data.

#         Returns:
#             list[int]: All categories in the image of specified index.
#         """
#         if self.data_batch_type == 'class':
#             return self.get_cat_ids_by_class(idx)
#         elif self.data_batch_type == 'heading':
#             return self.get_cat_ids_by_heading(idx)
#         elif self.data_batch_type == 'class_heading':
#             return self.get_cat_ids_by_class_heading(idx)
#         else:
#             assert 'No support'

#     def get_cat_ids_by_class_heading(self, idx):
#         cat_list = []
#         class_list = self.get_cat_ids_by_class(idx)
#         heading_list = self.get_cat_ids_by_heading(idx)
#         for class_id, heading_id in zip(class_list, heading_list):
#             id = self.get_combine_id(class_id, heading_id)
#             cat_list.append(id)    
#         return cat_list
    
#     def get_combine_id(self, class_id, head_id):
        
#         reminder_class = len(self.CLASSES) - len(self.no_heading_class) # 7-2
#         if class_id < reminder_class:
#             id = self.num_alpha_bins*class_id + head_id
#         if class_id >= reminder_class:
#             id = self.num_alpha_bins*reminder_class
#             id += (class_id - reminder_class)
#         return id
        
#     def get_cat_ids_by_class(self, idx):
#         """Get category ids by index. category by classes

#         Args:
#             idx (int): Index of data.

#         Returns:
#             list[int]: All categories in the image of specified index.
#         """
#         cat_list = []
#         for category in self.data_infos[idx]['gt_names']:
#             cat_list.append(self.CLASSES.index(category))
#         return cat_list
    
#     def get_cat_ids_by_heading(self, idx):
#         """Get category ids by index. category by yaw

#         Args:
#             idx (int): Index of data.

#         Returns:
#             list[int]: All categories in the image of specified index.
#         """
#         bin_list = []
#         for i, box in enumerate(self.data_infos[idx]['gt_boxes']):
#             category = self.data_infos[idx]['gt_names'][i]
#             if category == 'trafficbarrier' or category == 'cone':
#                 continue
#             yaw = box[6]
#             bin_category = self.alpha_to_rot_res8(yaw)
#             bin_list.append(bin_category)
#         return bin_list
    
#     def recitify(self, alpha):
#         result=alpha
#         if alpha>MET_PI:
#             result=alpha-2 * MET_PI
#         if alpha< -MET_PI:
#             result=alpha+2 * MET_PI
#         return result

#     def alpha_to_rot_res8(self, alpha):
#         ralpha = self.recitify(alpha)
#         gap = 0.0
#         bin_category = -1

#         if ralpha > (-MET_PI / 8.0 - gap) and (ralpha < MET_PI / 8.0 + gap):
#             bin_category = 0

#         if (ralpha > -3 * MET_PI / 8.0 - gap) and (ralpha < -1 * MET_PI / 8.0 + gap):
#             bin_category = 1

#         if (ralpha > -5 * MET_PI / 8.0 - gap) and (ralpha < -3 * MET_PI / 8.0 + gap):
#             bin_category = 2

#         if (ralpha > -7 * MET_PI / 8.0 - gap) and (ralpha < -5 * MET_PI / 8.0 + gap):
#             bin_category = 3

#         if (ralpha > 7 * MET_PI / 8.0 - gap) or (ralpha < -7 * MET_PI / 8.0 + gap):
#             bin_category = 4

#         if (ralpha > 5 * MET_PI / 8.0 - gap) and (ralpha < 7 * MET_PI / 8.0 + gap):
#             bin_category = 5

#         if (ralpha > 3 * MET_PI / 8.0 - gap) and (ralpha < 5 * MET_PI / 8.0 + gap):
#             bin_category = 6

#         if (ralpha > 1 * MET_PI / 8.0 - gap) and (ralpha < 3 * MET_PI / 8.0 + gap):
#             bin_category = 7

#         assert bin_category >= 0

#         return  bin_category
