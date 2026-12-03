from pathlib import Path
from random import shuffle
import mmcv
import argparse
import numpy as np
import shutil
import os
from utils.file_io import parse_config_json
import cv2
def crop_resize_img_new(root_path, data_folder, date_folder):
    image_folder = Path(root_path, data_folder, date_folder)
    print('image_folder', image_folder)
    for seq in sorted(list(image_folder.iterdir())):
        print('seq: ', seq)
        for date_seq in sorted(list(seq.iterdir())):
            print('date_seq: ', date_seq)
            # for frame_list in sorted(list(date_seq.iterdir())):
            for cam_fram in sorted(list(date_seq.iterdir())):
                id = cam_fram.stem.rsplit('_',3)[0]
                if str(cam_fram).split('.',1)[1] == 'org.jpg':
                    continue
                if 'org' in str(cam_fram) or 'resize' in str(cam_fram) or 'crop' in str(cam_fram):
                    continue
                if id == 'front_wide':
                    img = mmcv.imread(str(cam_fram))
                    new_name = str(cam_fram).split('.')[0] + '.org.jpg'
                    if Path(new_name).exists():
                        continue
                    shutil.copyfile(str(cam_fram), new_name)
                    img_bev = crop_to_samesize(img)
                    bev_name = str(cam_fram.parent) + '/' + cam_fram.stem + '.resizecrop.jpg'
                    mmcv.imwrite(img_bev, bev_name)
                    img_resize = resize_to_samesize(img)
                    resize_name = str(cam_fram.parent) + '/' + cam_fram.stem + '.resize.jpg'
                    mmcv.imwrite(img_resize, resize_name)
                    os.remove(str(cam_fram))
                if id == 'front_narrow':
                    img = mmcv.imread(str(cam_fram))
                    new_name = str(cam_fram).split('.')[0] + '.org.jpg'
                    if Path(new_name).exists():
                        continue
                    shutil.copyfile(str(cam_fram), new_name)
                    img = resize_to_samesize(img)
                    bev_name = str(cam_fram.parent) + '/' + cam_fram.stem + '.resize.jpg'
                    mmcv.imwrite(img, str(bev_name))
                    os.remove(str(cam_fram))

def crop_resize_img_new_tmp(root_path, data_folder, date_folder):
    image_folder = Path(root_path, data_folder, date_folder)
    for seq in sorted(list(image_folder.iterdir())):
        for date_seq in sorted(list(seq.iterdir())):
            print('date_seq: ', date_seq)
            # for frame_list in sorted(list(date_seq.iterdir())):
            for cam_fram in sorted(list(date_seq.iterdir())):
                id = cam_fram.stem.rsplit('_',3)[0]
                if id == 'front_wide' and 'org' in str(cam_fram):
                    if 'resize' in str(cam_fram):
                        os.remove(str(cam_fram))
                        continue
                    img = mmcv.imread(str(cam_fram))
                    img_resize = resize_to_samesize(img)
                    resize_name = str(cam_fram.parent) + '/' + cam_fram.stem.split('.')[0] + '.resize.jpg'
                    # print(resize_name)
                    mmcv.imwrite(img_resize, resize_name)

def crop_21_org(root_path, date_folder):
    image_folder = Path(root_path, 'data_undistort', date_folder)
    for date_seq in sorted(list(image_folder.iterdir())):
        print('date_seq: ', date_seq)
        for frame_list in sorted(list(date_seq.iterdir())):
            print('frame_list: ', frame_list)
            for cam_fram in sorted(list(frame_list.iterdir())):
                # id = cam_fram.stem.split('_')[0]
                id = cam_fram.stem.rsplit('_',3)[0]
                # if str(cam_fram).split('.',1)[1] == 'org.jpg':
                #     # print(cam_fram)
                #     continue
                # print(id)
                # if id == '23' or id == '21':
                if id == 'front_wide' and 'org' in str(cam_fram):
                    img = mmcv.imread(str(cam_fram))
                    new_name = str(cam_fram).split('.',2)[0] + '.jpg'
                    # if Path(new_name).exists():
                    #     continue
                    # new_name = new_name.replace('front_narraw', 'front_narrow')
                    # mmcv.imwrite(img, new_name)
                    img = crop_to_samesize(img)
                    mmcv.imwrite(img, new_name)

def crop_to_samesize(img, crop_size=(1080,1920), fix=True, origin_w=959, origin_h=360, image_size=(2160,3840)):
    img = img[origin_h:origin_h+crop_size[0], origin_w:origin_w+crop_size[1],...]
    # offset_w = offset_w
    # offset_h = img.shape[0] - crop_size[0] - origin_h
    # crop_y1, crop_y2 = offset_h, offset_h + crop_size[0]
    # crop_x1, crop_x2 = offset_w, offset_w + crop_size[1]
    # img = img[crop_y1:crop_y2, crop_x1:crop_x2, ...]
    return img

def resize_to_samesize(img):
    scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')
    return scaled_img

def resize(img, scale_x, scale_y):
    img_resize = cv2.resize(img, None, fx=scale_x, fy=scale_y)
    return img_resize

def crop_one_image(image_file):
    img = mmcv.imread(image_file)
    new_name = image_file.split('.')[0] + '.org.jpg'
    mmcv.imwrite(img, new_name)
    img = crop_to_samesize(img)
    mmcv.imwrite(img, image_file)
    

def test_resize_crop_image(root_path, data_folder, date_folder, result_folder, intrinsic_scale):
    scale_x = intrinsic_scale[0]
    scale_y = intrinsic_scale[1]
    crop_x = intrinsic_scale[2]
    crop_y = intrinsic_scale[3]
    image_folder = Path(root_path, data_folder, date_folder)
    for date_seq in sorted(list(image_folder.iterdir())):
        print('date_seq: ', date_seq)
        # for frame_list in sorted(list(date_seq.iterdir())):
        for cam_fram in sorted(list(date_seq.iterdir())):
            image_file = str(cam_fram)
            id = image_file.rsplit('/')[-1].rsplit('_',3)[0]
            if id == 'front_wide' and 'org' in image_file:
                img = mmcv.imread(image_file)
                img_resize = resize(img,scale_x,scale_y)
                img_crop = crop_to_samesize(img_resize, crop_size=(crop_x,crop_y))
                mmcv.imwrite(os.path.join(result_folder, cam_fram.stem + '_resize.jpg'), img_resize)
                mmcv.imwrite(os.path.join(result_folder, cam_fram.stem + '_crop.jpg'), img_crop)
                shutil.copyfile(image_file, os.path.join(result_folder, cam_fram.name))

def change_filename(root_path, data_folder, date_folder):
    image_folder = Path(root_path, data_folder, date_folder)
    for seq in sorted(list(image_folder.iterdir())):
        for date_seq in sorted(list(seq.iterdir())):
            print('date_seq: ', seq, date_seq)
            # for frame_list in sorted(list(date_seq.iterdir())):
            for cam_fram in sorted(list(date_seq.iterdir())):
                image_file = str(cam_fram)
                id = image_file.split('/')[-1].rsplit('_',3)[0]
                if image_file.split('.',1)[1] == 'org.jpg':
                    continue
                if id == 'front_wide' or id == 'front_narrow':
                    shutil.copyfile(image_file, str(cam_fram.parent) + '/' + cam_fram.stem + '.bev.jpg')
                    os.remove(image_file)

def change_filename2(root_path, data_folder, date_folder):
    image_folder = Path(root_path, data_folder, date_folder)
    for seq in sorted(list(image_folder.iterdir())):
        for date_seq in sorted(list(seq.iterdir())):
            print('date_seq: ', seq, date_seq)
            # for frame_list in sorted(list(date_seq.iterdir())):
            for cam_fram in sorted(list(date_seq.iterdir())):
                image_file = str(cam_fram)
                id = image_file.split('/')[-1].rsplit('_',3)[0]
                if id == 'front_narrow' and 'bev' in image_file:
                    # print(image_file)
                    # print(str(cam_fram.parent) + '/' + cam_fram.stem.split('.')[0] + '.resize.jpg')
                    shutil.copyfile(image_file, str(cam_fram.parent) + '/' + cam_fram.stem.split('.')[0] + '.resize.jpg')
                    os.remove(image_file)

def change_filename3(root_path, data_folder, date_folder):
    image_folder = Path(root_path, data_folder, date_folder)
    for seq in sorted(list(image_folder.iterdir())):
        for date_seq in sorted(list(seq.iterdir())):
            print('date_seq: ', seq, date_seq)
            # for frame_list in sorted(list(date_seq.iterdir())):
            for cam_fram in sorted(list(date_seq.iterdir())):
                image_file = str(cam_fram)
                id = image_file.split('/')[-1].rsplit('_',3)[0]
                if id == 'front_wide' and 'bev' in image_file:
                    # print(image_file)
                    # print(str(cam_fram.parent) + '/' + cam_fram.stem.split('.')[0] + '.resizecrop.jpg')
                    shutil.copyfile(image_file, str(cam_fram.parent) + '/' + cam_fram.stem.split('.')[0] + '.resizecrop.jpg')
                    os.remove(image_file)
    
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file',type=str, help='process batch folder')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    root_path = args.root_path
    json_file = args.json_file
    # root_path = '/home/lengjing/Documents/code/dl_framework/data/hozon_dataset'
    # json_file = 'process_data.json'
    file_path = os.path.join(root_path,'ImageSet',json_file)
    param_dict = parse_config_json(file_path)
    date_folders = param_dict['date_folders']
    data_folder  = param_dict['data_folder']
    intrinsic_scale = param_dict['intrinsic_scale']
    # result_folder = '/home/lengjing/Documents/code/dl_framework/test_data/data'
    for date_folder in date_folders:
        print(date_folder)
        # change_filename(root_path, data_folder, date_folder)
        # change_filename3(root_path, data_folder, date_folder)
        crop_resize_img_new(root_path, data_folder, date_folder)
        # crop_resize_img_new_tmp(root_path, data_folder, date_folder)
        test_resize_crop_image(root_path, data_folder, date_folder,intrinsic_scale)