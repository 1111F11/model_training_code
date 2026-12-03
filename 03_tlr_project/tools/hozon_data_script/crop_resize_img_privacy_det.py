from pathlib import Path
import mmcv
import argparse
import numpy as np
import shutil
import os
from file_io import parse_config_json
from json_utils import combine_json_list,change_json_intent_800w_oldversion, change_json_intent_200w_oldversion
def crop_resize_img_new(root_path, date_folder):
    image_folder = Path(root_path, date_folder, '800w')
    dist_folder = Path(root_path, date_folder, '200w')
    for cam_fram in sorted(list(image_folder.iterdir())):
        print('cam_fram: ', cam_fram)
        img = mmcv.imread(str(cam_fram))
        img = resize_to_samesize(img)
        dist_name = os.path.join(dist_folder, cam_fram.name)
        mmcv.imwrite(img, dist_name)


def crop_to_samesize(img, crop_size=(1080,1920), fix=True, origin_w=959, origin_h=360, image_size=(2160,3840)):
    img = img[origin_h:origin_h+crop_size[0], origin_w:origin_w+crop_size[1],...]
    return img

def resize_to_samesize(img):
    scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')
    return scaled_img

def crop_one_image(image_file):
    img = mmcv.imread(image_file)
    new_name = image_file.split('.')[0] + '.org.jpg'
    mmcv.imwrite(img, new_name)
    img = crop_to_samesize(img)
    mmcv.imwrite(img, image_file)
    
    
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file',type=str, help='process batch folder')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    # root_path = args.root_path
    # json_file = args.json_file
    # file_path = os.path.join(root_path,'ImageSet',json_file)
    # param_dict = parse_config_json(file_path)
    root_path = 'data/2d_dataset/privacy_detection'
    param_dict = dict()
    param_dict['date_folders'] = ['driving/20220927_7v_4w']
    date_folders = param_dict['date_folders']
    for date_folder in date_folders:
        print(date_folder)
        json_path = os.path.join(root_path, 'annotations_org', date_folder)
        dst_path = os.path.join(root_path, 'annotations', date_folder)
        # if os.path.isdir(dst_path):
        #     continue
        # crop_resize_img_new(root_path+'/images', date_folder)
        pass
        Path(dst_path).mkdir(parents=True, exist_ok=True)
        dst_file1=dst_path+'/800wto200w.json'
        dst_file2=dst_path+'/200w.json'
        change_json_intent_200w_oldversion(json_path + '/200w.json', date_folder, dst_file2)
        change_json_intent_800w_oldversion(json_path + '/800w.json', date_folder, dst_file1)
        dst_file = os.path.join(root_path, 'annotations', date_folder, date_folder.split('/')[-1]+'.json')
        json_list = [dst_file1,dst_file2]
        combine_json_list(json_list, dst_file)