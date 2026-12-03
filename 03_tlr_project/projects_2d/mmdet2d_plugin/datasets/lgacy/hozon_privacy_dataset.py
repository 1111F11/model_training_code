# Copyright (c) HozonAuto. All rights reserved.
import numpy as np
import mmcv
import torch
# import pyquaternion
from os import path as osp
from mmdet.datasets import DATASETS
from mmdet.datasets.coco import CocoDataset

@DATASETS.register_module()
class HozonMonoPrivacyDataset(CocoDataset):
    CLASSES = ('licenseplate', 'face')

    # PALETTE = [(220, 20, 60), (119, 11, 32)]
    PALETTE = (220, 20, 60)

    def format_results(self, results, jsonfile_prefix=None, show_score_thr=0.0,**kwargs):
        """Format the results to json (standard format for COCO evaluation).

        Args:
            results (list[tuple | numpy.ndarray]): Testing results of the
                dataset.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.

        Returns:
            tuple: (result_files, tmp_dir), result_files is a dict containing \
                the json filepaths, tmp_dir is the temporal directory created \
                for saving json files when jsonfile_prefix is not specified.
        """
        assert isinstance(results, list), 'results must be a list'
        assert len(results) == len(self), (
            'The length of results is not equal to the dataset len: {} != {}'.
            format(len(results), len(self)))
        tmp_dir = None
        result_files = self.results2json(results, jsonfile_prefix, show_score_thr)
        return result_files, tmp_dir

    def results2json(self, results, outfile_prefix, show_score_thr):
        """Dump the detection results to a COCO style json file.

        There are 3 types of results: proposals, bbox predictions, mask
        predictions, and they have different data types. This method will
        automatically recognize the type, and dump them to json files.

        Args:
            results (list[list | tuple | ndarray]): Testing results of the
                dataset.
            outfile_prefix (str): The filename prefix of the json files. If the
                prefix is "somepath/xxx", the json files will be named
                "somepath/xxx.bbox.json", "somepath/xxx.segm.json",
                "somepath/xxx.proposal.json".

        Returns:
            dict[str: str]: Possible keys are "bbox", "segm", "proposal", and \
                values are corresponding filenames.
        """
        result_files = dict()
        if isinstance(results[0], list):
            json_results = self._det2json(results, show_score_thr)
            result_files['bbox'] = f'{outfile_prefix}.bbox.json'
            result_files['proposal'] = f'{outfile_prefix}.bbox.json'
            print(outfile_prefix)
            mmcv.dump(json_results, result_files['bbox'])
        elif isinstance(results[0], tuple):
            json_results = self._segm2json(results)
            result_files['bbox'] = f'{outfile_prefix}.bbox.json'
            result_files['proposal'] = f'{outfile_prefix}.bbox.json'
            result_files['segm'] = f'{outfile_prefix}.segm.json'
            mmcv.dump(json_results[0], result_files['bbox'])
            mmcv.dump(json_results[1], result_files['segm'])
        elif isinstance(results[0], np.ndarray):
            json_results = self._proposal2json(results)
            result_files['proposal'] = f'{outfile_prefix}.proposal.json'
            mmcv.dump(json_results, result_files['proposal'])
        else:
            raise TypeError('invalid type of results')
        return result_files

    def _det2json(self, results, show_score_thr):
        """Convert detection results to COCO json style."""
        json_results = []
        box_id = 0
        for idx in range(len(self)):
            img_id = self.img_ids[idx]
            result = results[idx]
            for label in range(len(result)):
                bboxes = result[label]
                for i in range(bboxes.shape[0]):
                    if float(bboxes[i][4]) > show_score_thr:
                        data = dict()
                        data['image_id'] = img_id
                        data['bbox'] = self.xyxy2xywh(bboxes[i])
                        data['area'] =   data['bbox'][2] *  data['bbox'][3]
                        data['score'] = float(bboxes[i][4])
                        data['category_id'] = self.cat_ids[label]
                        data['id'] = box_id
                        json_results.append(data)
                        box_id += 1

        return json_results