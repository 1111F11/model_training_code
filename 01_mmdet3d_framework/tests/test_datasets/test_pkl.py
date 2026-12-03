import mmcv
from mmengine.fileio import join_path, list_from_file, load
import os
data_root = 'tests/data/nuscenes'
ann_file = 'nus_info.pkl'
data_root='/home/lengjing/Documents/code/dl_framework_mmdetection3d_Orin/data/nuscenes'
ann_file = 'bevfusion_nuscenes_infos_train.pkl'
anno = load(os.path.join(data_root, ann_file))
# pass
ann_file = 'nuscenes_infos_temporal_train.pkl'
anno2 = load(os.path.join(data_root, ann_file))
pass