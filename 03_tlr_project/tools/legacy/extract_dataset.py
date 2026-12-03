import onnx
from onnx import helper
import argparse
import os
import cv2
import numpy as np
import mmcv
import json
import onnxruntime
from tqdm import tqdm
import datetime
from random import shuffle
import datetime
from PIL import Image
import torchvision.transforms as transforms
import torch
from mmcv.ops.nms import batched_nms






if __name__ == "__main__":
    data_root = '/nas_fsd/wsy_data/code/Tlr_Sequence/data/Hozon_Dataset/labeled_data_tlr/Continuous_data_tlr_EP40-0S-41_20230723_114443_merge/'
    json_path = data_root + 'Continuous_data_tlr_EP40-0S-41_20230723_114443_merge_small.json'
    
    
    
    
    image_path = "/root/wsy/dl-framework-2d/data_bin/camera-71_150851_1665369958_33333320.jpg"
    checkpoint_path = "/root/wsy/dl-framework-2d/onnx_file/element517.onnxsimplify.0.onnx"
    save_path = "/root/wsy/dl-framework-2d/data_bin/vis_onnx_result"
    time_str = get_timestr()
    save_folder_name = "ARROW_CTRB_CLEAN_CROP73#Mutil_scale_SGD" + '@' + 'test'
    save_path = os.path.join(save_path,save_folder_name)
    score_Ctrb_thr = 0.6 # CTRB目标类别置信度
    corner_Ctrb_flag_thr = 0.6 # CTRB角点类别置信度
    score_Arrow_thr = 0.6 # ARROW目标类别置信度
    corner_Arrow_flag_thr = 0.6 # ARROW角点类别置信度
    corner_Ctrb_flag_index = 7
    corner_Arrow_flag_index = 21
    nms_socres = 0.65
    mean = np.array([119, 118, 118])
    std = np.array([46, 45, 46])
    resize_num = (640, 384)
    os.makedirs(save_path,exist_ok=True)
    listfile(image_path, checkpoint_path, save_path, score_Ctrb_thr, corner_Ctrb_flag_thr, score_Arrow_thr, corner_Arrow_flag_thr, corner_Ctrb_flag_index, \
              corner_Arrow_flag_index,nms_socres,mean,std,resize_num)







