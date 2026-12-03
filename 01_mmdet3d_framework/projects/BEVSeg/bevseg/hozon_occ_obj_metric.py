# nuScenes dev-kit.
# Code written by Holger Caesar & Oscar Beijbom, 2018.

from multiprocessing import Pool
import argparse
import json
import os
from os import path as osp
import pickle
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union, Any
import numpy as np
import mmengine
import tempfile
import torch
import pyquaternion
from mmdet3d.registry import METRICS
from mmdet3d.structures import (CameraInstance3DBoxes, DepthInstance3DBoxes, LiDARInstance3DBoxes, Box3DMode)
from mmengine.evaluator import BaseMetric

from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.loaders import load_prediction, load_gt, add_center_dist, filter_eval_boxes
from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
from nuscenes.eval.detection.constants import TP_METRICS
from projects.BEVLane.lane.dataset.eval.data_classes import DetectionConfig, DetectionMetrics, DetectionBox, \
    DetectionMetricDataList
from nuscenes.eval.detection.render import summary_plot, class_pr_curve, class_tp_curve, dist_pr_curve, visualize_sample
from nuscenes.utils.data_classes import Box as NuScenesBox
from tools.data_utils.hozon_data_script.utils import tos_utils


@METRICS.register_module()
class HozonOCCMetric(BaseMetric):
    """Hozon vis evaluation metric.

    Args:
        data_root (str): Path of dataset root.
        ann_file (str): Path of annotation file.
        metric (str or List[str]): Metrics to be evaluated. Defaults to 'bbox'.
        modality (dict): Modality to specify the sensor data used as input.
            Defaults to dict(use_camera=False, use_lidar=True).
        prefix (str, optional): The prefix that will be added in the metric
            names to disambiguate homonymous metrics of different evaluators.
            If prefix is not provided in the argument, self.default_prefix will
            be used instead. Defaults to None.
        format_only (bool): Format the output results without perform
            evaluation. It is useful when you want to format the result to a
            specific format and submit it to the test server.
            Defaults to False.
        jsonfile_prefix (str, optional): The prefix of json files including the
            file path and the prefix of filename, e.g., "a/b/prefix".
            If not specified, a temp file will be created. Defaults to None.
        eval_version (str): Configuration version of evaluation.
            Defaults to 'detection_cvpr_2019'.
        collect_device (str): Device name used for collecting results from
            different ranks during distributed training. Must be 'cpu' or
            'gpu'. Defaults to 'cpu'.
        backend_args (dict, optional): Arguments to instantiate the
            corresponding backend. Defaults to None.
    """

    CLASSES = ['smallvehicle', 'bigvehicle', 'bicycle', 'bicyclist', 'pedestrian', 'tricyclist', 'cone', 'waterhorse','crashbarrels']

    def __init__(self,
                 data_root: str,
                 ann_file: str,
                 modality: dict = dict(use_camera=True, use_lidar=True),
                 limit_range: list = None,
                 occ_eval_score: list = None,
                 roadside_eval_score: list = None,
                 prefix: Optional[str] = None,
                 jsonfile_prefix: Optional[str] = None,
                 collect_device: str = 'cpu',
                 config_path: str = 'projects/BEVObj/datasets/config/detection_hozon_v4_class16.json',
                 output_dir:str = './results_occ_eval/results_occ',
                 verbose: bool = True,
                 render_curves: bool = False,
                 save_occ_img: bool = True,
                 backend_args: Optional[dict] = None) -> None:
        self.default_prefix = 'NuScenes metric'
        super(HozonOCCMetric, self).__init__(
            collect_device=collect_device, prefix=prefix)
        if modality is None:
            modality = dict(
                use_camera=True,
                use_lidar=True,
            )
        self.occ_eval_score = occ_eval_score
        self.roadside_eval_score = roadside_eval_score
        self.modality = modality
        with open(config_path, 'r') as _f:
            self.cfg = DetectionConfig.deserialize(json.load(_f))
        self.verbose = verbose
        self.output_dir = output_dir
        self.render_curves = render_curves
        if jsonfile_prefix == None:
            self.jsonfile_prefix = osp.join(self.output_dir, 'results')
        self.ann_file = ann_file
        self.save_occ_img = save_occ_img
        self.limit_range = limit_range
        self.tos_data_handler = tos_utils.TosDataHandler()
        #import pdb;pdb.set_trace()

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Process one batch of data samples and predictions.

        The processed results should be stored in ``self.results``, which will
        be used to compute the metrics when all batches have been processed.

        Args:
            data_batch (dict): A batch of data from the dataloader.
            data_samples (Sequence[dict]): A batch of outputs from the model.
        """
        for data_sample in data_samples:
            result = dict()
            
            # instance 3d
            if 'pred_instances_3d' in data_sample and len(data_sample['pred_instances_3d']) != 0:
                pred_3d = data_sample['pred_instances_3d']
                for attr_name in pred_3d:
                    pred_3d[attr_name] = pred_3d[attr_name].to('cpu')
                result['pred_instances_3d'] = pred_3d
            
            if 'pred_instances' in data_sample and len(data_sample['pred_instances']) != 0:
                pred_2d = data_sample['pred_instances']
                for attr_name in pred_2d:
                    pred_2d[attr_name] = pred_2d[attr_name].to('cpu')
                result['pred_instances'] = pred_2d
            
            if 'pred_occ' in data_sample and len(data_sample['pred_occ']) != 0:
                result['pred_occ'] = data_sample['pred_occ']
            
            sample_idx = data_sample['sample_idx']
            result['sample_idx'] = sample_idx
            self.results.append(result)

    def compute_metrics(self, results: List[dict]) -> Dict[str, float]:
        """Compute the metrics from processed results.

        Args:
            results (List[dict]): The processed results of each batch.

        Returns:
            Dict[str, float]: The computed metrics. The keys are the names of
            the metrics, and the values are corresponding results.
        """
        # object
        if len(results) != 0 and 'pred_instances_3d' in results[0]:
            pred_files, tmp_dir = self.format_results(results, self.jsonfile_prefix, 'pred')
            gts = self.get_gt_bboxes()
            gt_files, tmp_dir = self.format_results(gts, self.jsonfile_prefix, 'gt')

            if isinstance(gt_files, dict):
                for key in gt_files:
                    gt_files = gt_files[key]
            if isinstance(pred_files, dict):
                for key in pred_files:
                    pred_files = pred_files[key]
            #pred_path = '/nas_fsd/cyp_data/hozon_dataset/eval_result_dir/pts_bbox/results_pred.json'
            #gt_path = '/nas_fsd/cyp_data/hozon_dataset/eval_result_dir/pts_bbox/results_gt.json'
            self.nusc_eval = DetectionEval(config=self.cfg, pred_path=pred_files, gt_path=gt_files, eval_set='val',
                                output_dir=self.output_dir, verbose=self.verbose)
            self.nusc_eval.main(plot_examples=0, render_curves=self.render_curves)

        # occ
        if len(results) != 0 and 'pred_occ' in results[0]:
            dt_list = []
            for i, result in enumerate(results):
                output_fine = result['pred_occ']['output_fine']
                output_height_fine = result['pred_occ']['output_height_fine']
                output_roadside_fine = result['pred_occ']['output_roadside_fine']
                output_roadside_height_fine = result['pred_occ']['output_roadside_height_fine']
                C, H, W = output_fine.shape
                pred_occ_label = output_fine.argmax(axis=0)
                pred_occ_score = output_fine.max(axis=0)
                if self.occ_eval_score is not None:
                    for lb in range(len(self.occ_eval_score)):
                        mask = (pred_occ_label == lb) & (pred_occ_score < self.occ_eval_score[lb])
                        pred_occ_label[mask] = 0
                        
                mask = output_roadside_fine[1, :, :]>self.roadside_eval_score[1]
                pred_roadside_label = mask.astype(np.int32)
                pred_roadside_score = output_roadside_fine[1, :, :][mask]

                dt_list.append({
                    "pred_occ_label": pred_occ_label,
                    "pred_occ_score": pred_occ_score,
                    "pred_occ_height": output_height_fine[0],
                    "pred_roadside_label": pred_roadside_label,
                    "pred_roadside_score": pred_roadside_score,
                    "pred_roadside_height": output_roadside_height_fine[0]
                })
            if (len(dt_list) == 0):
                print("the number of dt_list is 0")
            H, W = dt_list[0]['pred_occ_label'].shape
            gt_list = self.get_occ_gt(H, W)
            
            eval = OCCEval(self.output_dir, self.save_occ_img)
            eval.eval(gt_list, dt_list, self.limit_range)
            
        metric_dict = {}
        return metric_dict

    def output_to_nusc_box(self, detection):
        """Convert the output to the box class in the nuScenes.

        Args:
            detection (dict): Detection results.

                - boxes_3d (:obj:`BaseInstance3DBoxes`): Detection bbox.
                - scores_3d (torch.Tensor): Detection scores.
                - labels_3d (torch.Tensor): Predicted box labels.

        Returns:
            list[:obj:`NuScenesBox`]: List of standard NuScenesBoxes.
        """
        box3d = detection['bboxes_3d']
        if torch.is_tensor(detection['scores_3d']):
            scores = detection['scores_3d'].numpy()
            labels = detection['labels_3d'].numpy()

            box_gravity_center = box3d.gravity_center.numpy()
            box_dims = box3d.dims.numpy()
            box_yaw = box3d.yaw.numpy()
        else:
            scores = detection['scores_3d']
            labels = detection['labels_3d']

            box_gravity_center = box3d.gravity_center.numpy()
            box_dims = box3d.dims.numpy()
            box_yaw = box3d.yaw.numpy()
        

        # our LiDAR coordinate system -> nuScenes box coordinate system
        nus_box_dims = box_dims[:, [1, 0, 2]]

        box_list = []
        for i in range(len(box3d)):
            quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=box_yaw[i])
            velocity = (*box3d.tensor[i, 7:9], 0.0)
            # velo_val = np.linalg.norm(box3d[i, 7:9])
            # velo_ori = box3d[i, 6]
            # velocity = (
            # velo_val * np.cos(velo_ori), velo_val * np.sin(velo_ori), 0.0)
            box = NuScenesBox(
                box_gravity_center[i],
                nus_box_dims[i],
                quat,
                label=labels[i],
                score=scores[i],
                velocity=velocity)
            box_list.append(box)
        return box_list

    def format_results(self, results, jsonfile_prefix=None, suffix='hozon'):
        """Format the results to json (standard format for COCO evaluation).

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.

        Returns:
            tuple: Returns (result_files, tmp_dir), where `result_files` is a
                dict containing the json filepaths, `tmp_dir` is the temporal
                directory created for saving json files when
                `jsonfile_prefix` is not specified.
        """
        assert isinstance(results, list), 'results must be a list'
        # assert len(results) == len(self), (
        #     'The length of results is not equal to the dataset len: {} != {}'.
        #     format(len(results), len(self)))

        if jsonfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            jsonfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            tmp_dir = None

        # currently the output prediction results could be in two formats
        # 1. list of dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...)
        # 2. list of dict('pts_bbox' or 'img_bbox':
        #     dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...))
        # this is a workaround to enable evaluation of both formats on nuScenes
        # refer to https://github.com/open-mmlab/mmdetection3d/issues/449
        if not ('pts_bbox' in results[0] or 'img_bbox' in results[0]):
            result_files = self._format_bbox(results, jsonfile_prefix, suffix)
        else:
            # should take the inner dict out of 'pts_bbox' or 'img_bbox' dict
            result_files = dict()
            for name in results[0]:
                print(f'\nFormating bboxes of {name}')
                results_ = [out[name] for out in results]
                tmp_file_ = osp.join(jsonfile_prefix, name)
                result_files.update(
                    {name: self._format_bbox(results_, tmp_file_, suffix)})
        return result_files, tmp_dir

    def _format_bbox(self, results, jsonfile_prefix=None, suffix='hozon'):
        """Convert the results to the standard format.

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str): The prefix of the output jsonfile.
                You can specify the output directory/filename by
                modifying the jsonfile_prefix. Default: None.

        Returns:
            str: Path of the output json file.
        """
        nusc_annos = {}
        mapped_class_names = self.CLASSES

        print('Start to convert detection format...')
        for sample_id, res in enumerate(results):
            annos = []
            if 'pred_instances_3d' in res:
                det = res['pred_instances_3d']
            else:
                det = res
            boxes = self.output_to_nusc_box(det)
            sample_token = str(res['sample_idx']) #self.data_infos[sample_id]['token']
            for i, box in enumerate(boxes):
                name = mapped_class_names[box.label]
                attr=''
                nusc_anno = dict(
                    sample_token=str(sample_token),
                    translation=box.center.tolist(),
                    size=box.wlh.tolist(),
                    rotation=box.orientation.elements.tolist(),
                    velocity=box.velocity[:2].tolist(),
                    detection_name=name,
                    detection_score=box.score,
                    attribute_name=attr)
                annos.append(nusc_anno)
            nusc_annos[sample_token] = annos
        nusc_submissions = {
            'meta': self.modality,
            'results': nusc_annos,
        }
        mmengine.mkdir_or_exist(jsonfile_prefix)
        res_path = osp.join(jsonfile_prefix, 'results_' + suffix  + '.json')
        print('Results writes to', res_path)
        mmengine.dump(nusc_submissions, res_path)
        return res_path

    def get_gt_bboxes(self):
        self.anno_list = []
        self.sample_idx = []
        data_infos = pickle.load(open(self.ann_file, 'rb'))
        for idx, data in enumerate(data_infos['data_list']):
            self.anno_list.append(data['instances'])
            self.sample_idx.append(idx)
        gt_bboxes = []
        for index in range(len(self.anno_list)):
            # info = self.data_infos[index]
            annos = self.get_ann_info(index)
            annos['bboxes_3d'] = annos.pop('gt_bboxes_3d')
            annos['scores_3d'] =  np.ones(len(annos['gt_labels_3d']))
            annos['labels_3d'] = annos.pop('gt_labels_3d')
            annos['sample_idx'] = self.sample_idx[index]
            annos_gts=dict(
                pts_bbox=annos
            )
            gt_bboxes.append(annos_gts)
        return gt_bboxes

    def get_occ_gt(self, H, W):
        from scipy.stats import mode
        def compute_mode(x):
            return mode(x, keepdims=False).mode
        data_infos = pickle.load(open(self.ann_file, 'rb'))
        gt_list = []
        for data in data_infos['data_list']:
            data_path = str(data['pts_semantic_mask_path'])
            if ":" in data_path:
                data = self.tos_data_handler.read_npy(data_path).astype(np.float32)
            else:
                data = np.load(data_path).astype(np.float32)
            ratio = data.shape[0] // W
            if ratio != 1:
                data = data.reshape(W, ratio, H, ratio, -1).transpose(0, 2, 4, 1, 3).reshape(W, H, -1, ratio*ratio)
                data = np.apply_along_axis(compute_mode, axis=-1, arr=data)
            gt_list.append({
                "data": data,
                "filename": data_path.split("/")[-1]})
        
        return gt_list

    def get_ann_info(self, index):
        """Get annotation info according to the given index.

        Args:
            index (int): Index of the annotation data to get.

        Returns:
            dict: Annotation information consists of the following keys:

                - gt_bboxes_3d (:obj:`LiDARInstance3DBoxes`):
                    3D ground truth bboxes
                - gt_labels_3d (np.ndarray): Labels of ground truths.
                - gt_names (list[str]): Class names of ground truths.
        """
        infos = self.anno_list[index]
        #info = self.data_infos[index]
        # filter out bbox containing no points
        gt_bboxes_3d = np.array([info['bbox_3d'] for info in infos])#info['bbox_3d']
        gt_names_3d = [info['bbox_label'] for info in infos] #info['bbox_label']
        gt_labels_3d = []
        for cat in gt_names_3d:
            if cat < len(self.CLASSES):
                gt_labels_3d.append(cat)
            else:
                gt_labels_3d.append(-1)
            # assert cat in self.CLASSES
        gt_labels_3d = np.array(gt_labels_3d)

        gt_velocity = np.array([info['velocity'] for info in infos])
        gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)
        # the hozon box center is [0.5, 0.5, 0.5], we change it to be
        # the same as KITTI (0.5, 0.5, 0)
        gt_bboxes_3d = LiDARInstance3DBoxes(
            gt_bboxes_3d,
            box_dim=gt_bboxes_3d.shape[-1],
            origin=(0.5, 0.5, 0.5)).convert_to(Box3DMode.LIDAR)
        anns_results = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_names=gt_names_3d)
        return anns_results


class OCCEval:
    def __init__(self,
                 output_dir: str,
                 save_img: bool = False):
        self.output_dir = output_dir
        self.is_save_img = save_img
        
        if os.path.exists(self.output_dir):
            os.system("rm -r {}".format(self.output_dir))
        os.makedirs(os.path.join(self.output_dir, 'occ'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'roadside'), exist_ok=True)

        self.class_names = ["other", "ground", "fence", "roadside", "nature","unmove_obstacle",
                            "sidewalk", "vehicle", "ped", "cyclist", "trafficbarrier"]
        self.map_color = {
            0: (128, 128, 128),   # 未知
            1: (240, 252, 255),   # 路面  雪白
            2: (255, 33, 33),     # 交通栅栏 红色
            3: (240, 194, 57),    # 路沿(Roadside), 浅黄色
            4: (0, 229, 0),       # 自然(Nature), 绿色
            5: (80, 97, 109),     # 影响行驶其他凸起物, 墨色
            6: (158, 217,   0),   # 人行道(Sidewalk)，葱绿
            7: (255, 164, 0),     # vehicle, 橙黄
            8: (141, 75, 187),    # pedestrian, 紫色
            9: (115, 151, 171),   # bicyclist, 苍青
            10: (149, 85, 57)}    # trafficbarrier, 赭色
    
    def save_image(self, gt_list, dt_list, limit_range):
        import cv2
        for i in range(len(gt_list)):
            gt = gt_list[i]
            dt = dt_list[i]
            
            filename = gt['filename']
            gt_label = gt['data'][:,:,0].astype(np.int32)
            dt_label = dt['pred_occ_label'].transpose(1, 0)
            dt_roadside_label = dt['pred_roadside_label'].transpose(1, 0)

            gt_height = gt['data'][:,:,1]
            dt_height = dt['pred_occ_height'].transpose(1, 0)
            dt_roadside_height = dt['pred_roadside_height'].transpose(1, 0)
            
            # label图片
            width, height = gt_label.shape
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = gt_label[i, j]
                    img[i, j, :] = self.map_color[lb]
            img_gt = img[::-1,::-1,::-1]
            # cv2.imwrite("{}/{}.gt.jpg".format(self.output_dir, filename), img_gt)
            
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = dt_label[i, j]
                    img[i, j, :] = self.map_color[lb]
            img_dt = img[::-1,::-1,::-1]
            # cv2.imwrite("{}/{}.dt.jpg".format(self.output_dir, filename), img_dt)
            
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = dt_roadside_label[i, j]
                    img[i, j, :] = self.map_color[lb]
            img_roadside_dt = img[::-1,::-1,::-1]

            # height图片
            gt_height_2d = (gt_height + 3) / 8 * 255
            img_height_gt = np.repeat(gt_height_2d[:,:,np.newaxis], repeats=3, axis=2).astype(np.uint8)
            img_height_gt = img_height_gt[::-1,::-1,::-1]
            
            # dt_height_2d = dt_height * 255
            dt_height_2d = (dt_height - limit_range[2]) / (limit_range[5] - limit_range[2]) * 255
            img_height_dt = np.repeat(dt_height_2d[:,:,np.newaxis], repeats=3, axis=2).astype(np.uint8)
            img_height_dt = img_height_dt[::-1,::-1,::-1]

            # dt_roadside_height_2d = dt_roadside_height * 255
            dt_roadside_height_2d = (dt_roadside_height - limit_range[2]) / (limit_range[5] - limit_range[2]) * 255
            img_roadside_height_dt = np.repeat(dt_roadside_height_2d[:,:,np.newaxis], repeats=3, axis=2).astype(np.uint8)
            img_roadside_height_dt = img_roadside_height_dt[::-1,::-1,::-1]

            img_all = np.concatenate([img_gt, img_dt, img_roadside_dt, img_height_gt, img_height_dt, img_roadside_height_dt], axis=1)
            
            # occ分类结果
            if gt['data'].shape[-1] == 2:
                cv2.imwrite("{}/{}/{}.gtdt.jpg".format(self.output_dir, 'occ', filename), img_all)
            elif gt['data'].shape[-1] == 3:
                cv2.imwrite("{}/{}/{}.gtdt.jpg".format(self.output_dir, 'roadside', filename), img_all)
    
    def eval(self, gt_list, dt_list, limit_range):
        assert len(gt_list) == len(dt_list)
        
        metric_dict = {}
        for class_idx, class_name in enumerate(self.class_names):
            if metric_dict.get(class_name, None) is None:
                metric_dict[class_name] = {
                    'tp': 0,
                    'gt_positive': 0,
                    'pred_positive': 0,
                    'height_loss': 0
                }
        
        metric_roadside_dict = {
            'roadside': {
                    'tp': 0,
                    'gt_positive': 0,
                    'pred_positive': 0,
                    'height_loss': 0
                }
        }
        
        for i in range(len(gt_list)):
            gt = gt_list[i]
            dt = dt_list[i]
            gt_label = gt['data'][:,:,0].reshape(-1).astype(np.int32)
            dt_label = dt['pred_occ_label'].transpose(1, 0).reshape(-1)
            dt_label_roadside = dt['pred_roadside_label'].transpose(1, 0).reshape(-1)
            gt_height = gt['data'][:,:,1].reshape(-1)
            dt_height = dt['pred_occ_height'].transpose(1, 0).reshape(-1)
            dt_height_roadside = dt['pred_roadside_height'].transpose(1, 0).reshape(-1)
            
            # occ分类结果
            if gt['data'].shape[-1] == 2:
                for class_idx, class_name in enumerate(self.class_names):
                    class_mask = gt_label == class_idx
                    gt_positive = class_mask.sum()
                    tp = (dt_label[class_mask] == class_idx).sum() 
                    pred_positive = (dt_label == class_idx).sum()

                    height_loss = np.abs(dt_height[class_mask] - (gt_height[class_mask] + 3) / 8).sum()
                    
                    metric_dict[class_name]['gt_positive'] += gt_positive
                    metric_dict[class_name]['tp'] += tp
                    metric_dict[class_name]['pred_positive'] += pred_positive
                    metric_dict[class_name]['height_loss'] += height_loss
            # roadside分类结果
            elif gt['data'].shape[-1] == 3:
                class_idx, class_name = 1, 'roadside'
                class_mask = gt_label == class_idx
                gt_positive = class_mask.sum()
                tp = (dt_label_roadside[class_mask] == class_idx).sum() 
                pred_positive = (dt_label_roadside == class_idx).sum()

                height_loss = np.abs(dt_height_roadside[class_mask] - (gt_height[class_mask] + 3) / 8).sum()
                
                metric_roadside_dict[class_name]['gt_positive'] += gt_positive
                metric_roadside_dict[class_name]['tp'] += tp
                metric_roadside_dict[class_name]['pred_positive'] += pred_positive
                metric_roadside_dict[class_name]['height_loss'] += height_loss


                precision = tp / (pred_positive + 1e-8)
                recall = tp / (gt_positive + 1e-8)
                metric_roadside_dict[class_name]['precision'] = precision
                metric_roadside_dict[class_name]['recall'] = recall
                metric_roadside_dict[class_name]['F1'] = 2 * precision * recall / (precision + recall + 1e-8)
                metric_roadside_dict[class_name]['iou'] = tp / (pred_positive + gt_positive - tp + 1e-8)
                metric_roadside_dict[class_name]['height_loss'] = height_loss / (gt_positive + 1e-8)

            
        all_num_gt = 0
        for class_idx, class_name in enumerate(self.class_names):
            tp = metric_dict[class_name]['tp']
            gt_positive = metric_dict[class_name]['gt_positive']
            pred_positive = metric_dict[class_name]['pred_positive']
            height_loss = metric_dict[class_name]['height_loss']

            precision = tp / (pred_positive + 1e-8)
            recall = tp / (gt_positive + 1e-8)
            metric_dict[class_name]['precision'] = precision
            metric_dict[class_name]['recall'] = recall
            metric_dict[class_name]['F1'] = 2 * precision * recall / (precision + recall + 1e-8)
            metric_dict[class_name]['iou'] = tp / (pred_positive + gt_positive - tp + 1e-8)
            metric_dict[class_name]['height_loss'] = height_loss / (gt_positive + 1e-8)
            
            if class_idx != 0:
                all_num_gt += gt_positive
        
        mean_prec = 0.0
        mean_recl = 0.0
        mean_F1 = 0.0
        mean_iou = 0.0
        mean_height_loss = 0.0
        for class_idx, class_name in enumerate(self.class_names):  # all classes
            if class_idx == 0:
                continue
            weight = metric_dict[class_name]['gt_positive'] / (all_num_gt + 1e-8)
            mean_prec += metric_dict[class_name]['precision'] * weight
            mean_recl += metric_dict[class_name]['recall'] * weight
            mean_F1 += metric_dict[class_name]['F1'] * weight
            mean_iou += metric_dict[class_name]['iou'] * weight
            mean_height_loss += metric_dict[class_name]['height_loss'] * weight
        
        print_str = "\t\tRecall \t Precision \t F1 \t iou \t Height Loss \t gt_positive\n"
        for class_idx, class_name in enumerate(self.class_names):  # all classes
            print_str += "{:<15} {:.4f}\t {:.4f}\t\t {:.4f}\t {:.4f}\t {:.4f}\t\t {}\n".format( 
                            class_name, 
                            metric_dict[class_name]['recall'], 
                            metric_dict[class_name]['precision'], 
                            metric_dict[class_name]['F1'],
                            metric_dict[class_name]['iou'],
                            metric_dict[class_name]['height_loss'], 
                            metric_dict[class_name]['gt_positive'])
        print_str+="{:<15} {:.4f}\t {:.4f}\t\t {:.4f}\t {:.4f}\t {:.4f}\t\t {}\n".format("mean", mean_recl, mean_prec, mean_F1, mean_iou, mean_height_loss, all_num_gt)

        print_str += "\n\n"
        # 路沿
        print_str += "\t\tRecall \t Precision \t F1 \t iou \t Height Loss \t gt_positive\n"

        class_idx, class_name = 1, 'roadside'
        if metric_roadside_dict[class_name]['gt_positive'] > 0:
            print_str += "{:<15} {:.4f}\t {:.4f}\t\t {:.4f}\t {:.4f}\t {:.4f}\t\t {}\n".format( 
                            class_name, 
                            metric_roadside_dict[class_name]['recall'], 
                            metric_roadside_dict[class_name]['precision'], 
                            metric_roadside_dict[class_name]['F1'],
                            metric_roadside_dict[class_name]['iou'],
                            metric_roadside_dict[class_name]['height_loss'], 
                            metric_roadside_dict[class_name]['gt_positive'])
        print(print_str)
        with open("{}/result.txt".format(self.output_dir), 'w') as fp:
            fp.writelines(print_str)
        
        from datetime import datetime
        start_time = datetime.now()
        if self.is_save_img:
            print("保存图片中，需要一段时间，可以关掉...")
            self.save_image(gt_list, dt_list, limit_range)
        end_time = datetime.now()
        elapsed_time = end_time - start_time
        print(f"保存图片耗时：{elapsed_time.total_seconds()}")

class DetectionEval:
    """
    This is the official nuScenes detection evaluation code.
    Results are written to the provided output_dir.

    nuScenes uses the following detection metrics:
    - Mean Average Precision (mAP): Uses center-distance as matching criterion; averaged over distance thresholds.
    - True Positive (TP) metrics: Average of translation, velocity, scale, orientation and attribute errors.
    - nuScenes Detection Score (NDS): The weighted sum of the above.

    Here is an overview of the functions in this method:
    - init: Loads GT annotations and predictions stored in JSON format and filters the boxes.
    - run: Performs evaluation and dumps the metric data to disk.
    - render: Renders various plots and dumps to disk.

    We assume that:
    - Every sample_token is given in the results, although there may be not predictions for that sample.

    Please see https://www.nuscenes.org/object-detection for more details.
    """
    def __init__(self,
                 config: DetectionConfig,
                 pred_path: str,
                 gt_path: str,
                 eval_set: str,
                 output_dir: str = None,
                 verbose: bool = True):
        """
        Initialize a DetectionEval object.
        :param nusc: A NuScenes object.
        :param config: A DetectionConfig object.
        :param result_path: Path of the nuScenes JSON result file.
        :param eval_set: The dataset split to evaluate on, e.g. train, val or test.
        :param output_dir: Folder to save plots and results to.
        :param verbose: Whether to print to stdout.
        """
        self.pred_path = pred_path
        self.gt_path = gt_path
        self.eval_set = eval_set
        self.output_dir = output_dir
        self.verbose = verbose
        self.cfg = config

        # Check result file exists.
        assert os.path.exists(pred_path), 'Error: The result file does not exist!'
        assert os.path.exists(gt_path), 'Error: The result file does not exist!'

        # Make dirs.
        self.plot_dir = os.path.join(self.output_dir, 'plots')
        if not os.path.isdir(self.output_dir):
            os.makedirs(self.output_dir)
        if not os.path.isdir(self.plot_dir):
            os.makedirs(self.plot_dir)

        # Load data.
        if verbose:
            print('Initializing nuScenes detection evaluation')
        self.pred_boxes, self.meta = load_prediction(self.pred_path, self.cfg.max_boxes_per_sample, DetectionBox,
                                                     verbose=verbose)
        self.gt_boxes, self.meta = load_prediction(self.gt_path, self.cfg.max_boxes_per_sample, DetectionBox,
                                                     verbose=verbose)

        assert set(self.pred_boxes.sample_tokens) == set(self.gt_boxes.sample_tokens), \
            "Samples in split doesn't match samples in predictions."

        # Filter boxes (distance, points per box, etc.).
        # if verbose:
        #     print('Filtering predictions')
        # self.pred_boxes = filter_eval_boxes(nusc, self.pred_boxes, self.cfg.class_range, verbose=verbose)
        # if verbose:
        #     print('Filtering ground truth annotations')
        # self.gt_boxes = filter_eval_boxes(nusc, self.gt_boxes, self.cfg.class_range, verbose=verbose)

        self.sample_tokens = self.gt_boxes.sample_tokens

    def evaluate(self) -> Tuple[DetectionMetrics, DetectionMetricDataList]:
        """
        Performs the actual evaluation.
        :return: A tuple of high-level and the raw metric data.
        """
        start_time = time.time()

        # -----------------------------------
        # Step 1: Accumulate metric data for all classes and distance thresholds.
        # -----------------------------------
        if self.verbose:
            print('Accumulating metric data...')
        metric_data_list = DetectionMetricDataList()
        for class_name in self.cfg.class_names:
            for dist_th in self.cfg.dist_ths:
                md = accumulate(self.gt_boxes, self.pred_boxes, class_name, self.cfg.dist_fcn_callable, dist_th)
                metric_data_list.set(class_name, dist_th, md)

        # -----------------------------------
        # Step 2: Calculate metrics from the data.
        # -----------------------------------
        if self.verbose:
            print('Calculating metrics...')
        metrics = DetectionMetrics(self.cfg)
        for class_name in self.cfg.class_names:
            # Compute APs.
            min_recall = self.cfg.min_recall[class_name]
            min_precision = self.cfg.min_precision[class_name]
            for dist_th in self.cfg.dist_ths:
                metric_data = metric_data_list[(class_name, dist_th)]
                
                ap = calc_ap(metric_data, min_recall, min_precision)
                metrics.add_label_ap(class_name, dist_th, ap)

            # Compute TP metrics.
            for metric_name in TP_METRICS:
                metric_data = metric_data_list[(class_name, self.cfg.dist_th_tp)]
                if class_name in ['traffic_cone'] and metric_name in ['attr_err', 'vel_err', 'orient_err']:
                    tp = np.nan
                elif class_name in ['barrier'] and metric_name in ['attr_err', 'vel_err']:
                    tp = np.nan
                else:
                    tp = calc_tp(metric_data, min_recall, metric_name)
                metrics.add_label_tp(class_name, metric_name, tp)

        # Compute evaluation time.
        metrics.add_runtime(time.time() - start_time)

        return metrics, metric_data_list

    def render(self, metrics: DetectionMetrics, md_list: DetectionMetricDataList) -> None:
        """
        Renders various PR and TP curves.
        :param metrics: DetectionMetrics instance.
        :param md_list: DetectionMetricDataList instance.
        """
        if self.verbose:
            print('Rendering PR and TP curves')

        def savepath(name):
            return os.path.join(self.plot_dir, name + '.pdf')

        summary_plot(md_list, metrics, min_precision=self.cfg.min_precision, min_recall=self.cfg.min_recall,
                     dist_th_tp=self.cfg.dist_th_tp, savepath=savepath('summary'))

        for detection_name in self.cfg.class_names:
            class_pr_curve(md_list, metrics, detection_name, self.cfg.min_precision, self.cfg.min_recall,
                           savepath=savepath(detection_name + '_pr'))

            class_tp_curve(md_list, metrics, detection_name, self.cfg.min_recall, self.cfg.dist_th_tp,
                           savepath=savepath(detection_name + '_tp'))

        for dist_th in self.cfg.dist_ths:
            dist_pr_curve(md_list, metrics, dist_th, self.cfg.min_precision, self.cfg.min_recall,
                          savepath=savepath('dist_pr_' + str(dist_th)))

    def main(self,
             plot_examples: int = 0,
             render_curves: bool = True) -> Dict[str, Any]:
        """
        Main function that loads the evaluation code, visualizes samples, runs the evaluation and renders stat plots.
        :param plot_examples: How many example visualizations to write to disk.
        :param render_curves: Whether to render PR and TP curves to disk.
        :return: A dict that stores the high-level metrics and meta data.
        """
        if plot_examples > 0:
            # Select a random but fixed subset to plot.
            random.seed(42)
            sample_tokens = list(self.sample_tokens)
            random.shuffle(sample_tokens)
            sample_tokens = sample_tokens[:plot_examples]

            # Visualize samples.
            example_dir = os.path.join(self.output_dir, 'examples')
            if not os.path.isdir(example_dir):
                os.mkdir(example_dir)
            for sample_token in sample_tokens:
                visualize_sample(self.nusc,
                                 sample_token,
                                 self.gt_boxes if self.eval_set != 'test' else EvalBoxes(),
                                 # Don't render test GT.
                                 self.pred_boxes,
                                 eval_range=max(self.cfg.class_range.values()),
                                 savepath=os.path.join(example_dir, '{}.png'.format(sample_token)))

        # Run evaluation.
        metrics, metric_data_list = self.evaluate()
        # Render PR and TP curves.
        if render_curves:
            self.render(metrics, metric_data_list)

        # Dump the metric data, meta and metrics to disk.
        if self.verbose:
            print('Saving metrics to: %s' % self.output_dir)
        metrics_summary = metrics.serialize()
        metrics_summary['meta'] = self.meta.copy()
        with open(os.path.join(self.output_dir, 'metrics_summary.json'), 'w') as f:
            json.dump(metrics_summary, f, indent=2)
        with open(os.path.join(self.output_dir, 'metrics_details.json'), 'w') as f:
            json.dump(metric_data_list.serialize(), f, indent=2)

        # Print high-level metrics.
        print('mAP: %.4f' % (metrics_summary['mean_ap']))
        err_name_mapping = {
            'trans_err': 'mATE',
            'scale_err': 'mASE',
            'orient_err': 'mAOE',
            'vel_err': 'mAVE',
            'attr_err': 'mAAE'
        }
        for tp_name, tp_val in metrics_summary['tp_errors'].items():
            print('%s: %.4f' % (err_name_mapping[tp_name], tp_val))
        print('NDS: %.4f' % (metrics_summary['nd_score']))
        print('Eval time: %.1fs' % metrics_summary['eval_time'])

        # Print per-class metrics.
        print()
        print('Per-class results:')
        print('Object Class\tAP\tATE\tASE\tAOE\tAVE\tAAE')
        class_aps = metrics_summary['mean_dist_aps']
        class_tps = metrics_summary['label_tp_errors']
        for class_name in class_aps.keys():
            print('%s\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f'
                  % (class_name, class_aps[class_name],
                     class_tps[class_name]['trans_err'],
                     class_tps[class_name]['scale_err'],
                     class_tps[class_name]['orient_err'],
                     class_tps[class_name]['vel_err'],
                     class_tps[class_name]['attr_err']))

        return metrics_summary



if __name__ == "__main__":

    # Settings.
    parser = argparse.ArgumentParser(description='Evaluate nuScenes detection results.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('pred_path', type=str, help='The submission as a JSON file.')
    parser.add_argument('gt_path', type=str, help='The submission as a JSON file.')
    parser.add_argument('--output_dir', type=str, default='~/nuscenes-metrics',
                        help='Folder to store result metrics, graphs and example visualizations.')
    parser.add_argument('--eval_set', type=str, default='val',
                        help='Which dataset split to evaluate on, train, val or test.')
    parser.add_argument('--dataroot', type=str, default='/data/sets/nuscenes',
                        help='Default nuScenes data directory.')
    parser.add_argument('--version', type=str, default='v1.0-trainval',
                        help='Which version of the nuScenes dataset to evaluate on, e.g. v1.0-trainval.')
    parser.add_argument('--config_path', type=str, default='',
                        help='Path to the configuration file.'
                             'If no path given, the CVPR 2019 configuration will be used.')
    parser.add_argument('--plot_examples', type=int, default=10,
                        help='How many example visualizations to write to disk.')
    parser.add_argument('--render_curves', type=int, default=1,
                        help='Whether to render PR and TP curves to disk.')
    parser.add_argument('--verbose', type=int, default=1,
                        help='Whether to print to stdout.')
    args = parser.parse_args()

    pred_path_ = os.path.expanduser(args.pred_path)
    gt_path_ = os.path.expanduser(args.gt_path)
    output_dir_ = os.path.expanduser(args.output_dir)
    eval_set_ = args.eval_set
    dataroot_ = args.dataroot
    version_ = args.version
    config_path = args.config_path
    plot_examples_ = args.plot_examples
    render_curves_ = bool(args.render_curves)
    verbose_ = bool(args.verbose)

    with open(config_path, 'r') as _f:
        cfg_ = DetectionConfig.deserialize(json.load(_f))

    nusc_eval = DetectionEval(config=cfg_, pred_path=pred_path_, gt_path=gt_path_, eval_set=eval_set_,
                              output_dir=output_dir_, verbose=verbose_)
    nusc_eval.main(plot_examples=plot_examples_, render_curves=render_curves_)
