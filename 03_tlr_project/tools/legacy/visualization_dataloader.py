import numpy as np
import cv2
import torch

from mmcv.utils import Config
from mmcv.runner import get_dist_info, init_dist
from mmcv.utils import get_git_hash

from mmdet import __version__
from mmdet.apis import init_random_seed, set_random_seed, train_detector
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
from mmdet.utils import (collect_env, get_device, get_root_logger,
                         setup_multi_processes, update_data_root)
import os
from mmcv.image import tensor2imgs

VERTICAL_COLORS = [(255, 255, 255), (0, 125, 255),
                   (0, 255, 0), (255, 0, 0)]


def vis_train(cfg,pipline_image_save_path):
    # cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
    # cv2.namedWindow("Detection", cv2.WINDOW_NORMAL)
    
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                import sys
                cur_dir = os.getcwd()
                sys.path.append(cur_dir)
                plg_lib = importlib.import_module(_module_path)
                # plg_lib = importlib.import_module('projects.mmdet3d_plugin')
                #plg_lib = importlib.import_module('.mmdet3d_plugin', package = 'projects')
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)
    
    dataset = build_dataset(cfg.data.train)
    for idx, data in enumerate(dataset):
        if idx % 1 == 0:
            if data['img_metas'].data.get('spatial2channel', False):
                img_tensor = data['img'].data
                c, h, w = img_tensor.shape
                img_tensor = img_tensor.reshape(
                    2, 2, -1, h, w,).permute(2, 3, 0, 4, 1).reshape(-1, h * 2, w * 2)
            else:
                img_tensor = data['img'].data
            img_tensor = torch.unsqueeze(img_tensor, dim=0)
            cv_img = tensor2imgs(img_tensor,
                                mean=cfg.img_norm_cfg.mean, std=cfg.img_norm_cfg.std, to_rgb=True)[0]
            img_name = os.path.basename(data['img_metas'].data['filename'])
            save_image = os.path.join(pipline_image_save_path,img_name)
            # cv2.imwrite(save_image,cv_img)
            gt_bboxes = data['gt_bboxes']._data.cpu().numpy()
            gt_labels = data['gt_labels']._data.cpu().numpy()
            for instance_idx, gt_bbox in enumerate(gt_bboxes):
                gt_bbox_int = list(map(int, gt_bbox))
                xmin, ymin, xmax, ymax = gt_bbox_int
                gt_label = gt_labels[instance_idx]
                category = dataset.CLASSES[int(gt_label)]
                cv2.rectangle(cv_img, (xmin, ymin), (xmax, ymax),
                              (0, 125, 125), thickness=2)
                cv2.putText(cv_img, category, (xmin, ymin), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 255), thickness=2)
            cv2.imwrite(save_image,cv_img)   
            # cv2.imshow("Detection", show_img)
            # cv2.imshow("Image", cv_img)
            # iret = cv2.waitKey(wait_time) & 0XFF
            # if 27 == iret:
            #     break
            # elif ord('d') == iret:
            #     wait_time = 10
            # elif ord('s') == iret:
            #     wait_time = 0


if __name__ == "__main__":
    dataset_config = "/root/wsy/workspace/TSR/dl-framework-2d/projects_2d/configs/Tsr_Pole/yolo_base_tsr_hozon.py"
    pipline_image_save_path = '/root/wsy/workspace/TSR/dl-framework-2d/work_vis/HozonCrop_v8'
    os.makedirs(pipline_image_save_path,exist_ok = True)
    cfg = Config.fromfile(dataset_config)
    vis_train(cfg,pipline_image_save_path)
