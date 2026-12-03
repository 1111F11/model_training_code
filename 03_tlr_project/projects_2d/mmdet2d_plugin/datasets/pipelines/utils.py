from fileinput import filename
import mmcv
from pathlib import Path
import os
import cv2
def save_img(results, folder):
    # dir='/media/lengjing/data/model/mmdetection3d/work_dirs/lift_spat3d_efficent_BDA/data_pipeline'
    # dir='/root/code/dl_framework/work_dirs/data_pipeline/lift_spat3d_efficent_BDA'
    root_dir = os.getcwd()
    save_dir=root_dir + '/input_data'
    # save_dir = results['save_dir']
    Path(save_dir, folder).mkdir(parents=True, exist_ok=True)
    # for i, (img, filename) in enumerate(zip(results['img'], results['ori_filename'])):
        # name = filename.split('/')[-1]
    # new_img = results['img'].copy()
    new_img = cv2.imread(results['filename'])
    offset = results['bbox_offset']
    scale_factor = results['scale_factor']
    for gt_box in results['gt_bboxes']:
        gt_box[...,:4] += offset # inverse crop
        gt_box[...,:4] /= scale_factor # resize
        new_img = cv2.rectangle(new_img, (int(gt_box[0]),int(gt_box[1])), (int(gt_box[2]),int(gt_box[3])), (255,0,0),2)
        mmcv.imwrite(new_img, save_dir+'/'+ folder + '/' + results['ori_filename'])
