# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import logging
import os
import os.path as osp

from mmdet3d.registry import DATASETS
from mmengine.config import Config, DictAction
from mmengine.logging import print_log
from mmengine.registry import RUNNERS
from mmengine.runner import Runner
import numpy as np
from mmdet3d.utils import replace_ceph_backend
import torch
torch.autograd.set_detect_anomaly(True)
from multiprocessing import Pool

config = "projects/BEVSeg/configs/lidar-cam_hozon_cnwfuser_rot_occ_coarse2fine.py"


cfg = Config.fromfile(config)
cfg.work_dir = "work_dirs/"
runner = Runner.from_cfg(cfg)
# cfg = replace_ceph_backend(cfg)
# dataset = DATASETS.build(cfg.train_dataloader.dataset.dataset)
dataset_rep = DATASETS.build(cfg.val_dataloader.dataset)
# import pdb; pdb.set_trace()
# for i in range(len(dataset_rep)):
#     print("{}/{}".format(i, len(dataset_rep)))
#     data = dataset_rep[i]

def work(i):
    print(i)
    data = dataset_rep[i]

for i in range(len(dataset_rep)):
    work(i)
# with Pool(20) as p:
#     p.map(work, list(range(len(dataset_rep))))


    # a = dataset[0]
    # b = dataset_rep[0]
    # torch.zeros((1440, 512, 54), dtype=torch.int32)

    # b = torch.zeros((1440, 512, 54), dtype=torch.long)
    # mask = a['data_samples'].gt_pts_seg.pts_semantic_mask
    # b[mask[:,0], mask[:,2], mask[:, 3]]=mask[:,4]