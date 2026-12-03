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
from e2e_tlr_map import *
VERTICAL_COLORS = [(255, 255, 255), (0, 125, 255),
                   (0, 255, 0), (255, 0, 0)]


def vis_train(cfg,pipline_image_save_path):    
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
                # plg_lib = importlib.import_module('.mmdet3d_plugin', package = 'projects')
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
                img_tensor = data['imgs'].data
            single_view_numpy_lists = []
            for view_index in range(img_tensor.shape[1]):
                single_view_tensor = img_tensor[:, view_index, :, :, :]
                single_view_numpy_lists.append(tensor2imgs(single_view_tensor,mean=cfg.img_norm_cfg.mean, std=cfg.img_norm_cfg.std, to_rgb=cfg.img_norm_cfg.to_rgb))
            single_view_numpy_list = np.stack(single_view_numpy_lists,  axis=1)
            T,N, H, W, C = single_view_numpy_list.shape
            # H, W, C = single_view_numpy_list.shape[2], single_view_numpy_list.shape[3], single_view_numpy_list.shape[4]

            # 创建一个大的画布，用于拼接图像
            result_image = np.zeros((T * H, N * W, C), dtype=np.uint8)

            # 遍历 single_view_numpy_list 中的图像
            for t in range(T):
                for n in range(N):
                    # 获取单个图像的数据，维度为 H, WC
                    image_data = single_view_numpy_list[t, n]
                    
                    # 将单个图像放置在相应的位置
                    result_image[t*H:(t+1)*H, n*W:(n+1)*W, :] = image_data
            img_name = os.path.basename(data['img_metas'].data['filename'])+'.jpg'
            img_save_path = os.path.join(pipline_image_save_path, 'view_index{}_'.format(view_index)+ img_name)
            cv2.imwrite(img_save_path, result_image)
            
            # 保存拼接后的图像
            # cv2.imwrite('concatenated_image.png', result_image)
            # # 显示拼接后的图像
            # cv2.imshow('Concatenated Image', result_image)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
            # rows, cols, _ = single_view_numpy_list[0][0].shape
            # stacked_img = np.zeros((rows * 5, cols * 2, 3), dtype=np.uint8)
            # for i, img in enumerate(single_view_numpy_list):
            #     row = i // 2
            #     col = i % 2
            #     stacked_img[row * rows:(row + 1) * rows, col * cols:(col + 1) * cols, :] = img
            #     img_name = os.path.basename(data['img_metas'].data['filename'])
            #     img_save_path = os.path.join(pipline_image_save_path, 'view_index{}_'.format(view_index)+img_name)
            #     # 保存图像
            # gt_labels = data['gt_labels']._data.cpu().numpy()
            # at_labels = st_map[int(gt_labels[0])]
            # lf_labels = lf_map[int(gt_labels[1])]
            # label_info = at_labels + "   "+ lf_labels
            # xmin = 200
            # ymin = 200
            # cv2.putText(stacked_img, label_info, (xmin, ymin), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            #                 (0, 255, 255), thickness=2)
            # cv2.imwrite(img_save_path, stacked_img)

if __name__ == "__main__":
    dataset_config = "/nas_fsd/wsy_data/code/Tlr_Sequence/projects_2d/configs/Tlr/e2e_tlr_two_sensorv11_22.py"
    pipline_image_save_path = '/nas_fsd/wsy_data/code/Tlr_Sequence/dataset_vis_e2e_tlr_two_sensorv11_22'
    os.makedirs(pipline_image_save_path,exist_ok = True)
    cfg = Config.fromfile(dataset_config)
    vis_train(cfg,pipline_image_save_path)
