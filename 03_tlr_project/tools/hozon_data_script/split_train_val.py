from genericpath import isdir
from pathlib import Path
from random import shuffle
import json
import mmcv
import os
import random
import argparse
from file_io import parse_config_json
import multiprocessing
import tqdm
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root-path', help='train config file path')
    parser.add_argument('--json-file',type=str, help='process batch folder')
    args = parser.parse_args()
    return args

def get_anno(train_list, annotations_list, i, corr_anno_list):
    annos=annotations_list[i]
    for image_item in train_list:
        image_id = image_item['id']
        if annos['image_id'] == image_id:
            corr_anno_list.append(annos)

class ParseHozonData():
    def __init__(self, root_folder, dst_folder, json_path, train_val_ratio, is_split_val=True) -> None:
        self.root_folder = root_folder
        self.dst_folder =  root_folder + '/' + dst_folder
        mmcv.mkdir_or_exist(self.dst_folder)
        self.train_val_ratio = train_val_ratio
        self.is_split_val = is_split_val
        self.json_path = root_folder + '/' + json_path
        dst_name = json_path.split('/')[-1].split('.')[0]
        train_dst_file = os.path.join(self.dst_folder, 'train_' +dst_name + '.json')
        if os.path.isfile(train_dst_file):
            return
        with open(str(self.json_path),'r') as obj:
            anno = json.load(obj)
            self.image_list = anno['images']
            self.annotations_list = anno['annotations']
            self.categories = anno['categories']
        print('image len:', len(self.image_list))
        random.shuffle(self.image_list)

        if not is_split_val:
            self.train_val_ratio = 1
        self.train_list, self.val_list = self.split_train_val()
        ## Add 
       

        self.train_anno_list, self.train_list = self.get_anno_list(self.train_list)
        
        if self.val_list is not None:
            self.val_anno_list, self.val_list = self.get_anno_list(self.val_list)
        print('total image len:', len(self.image_list))
        print('train image len:', len(self.train_list))
        print('val image len:', len(self.val_list))
        self.write_new_json(self.train_list, self.train_anno_list, train_dst_file)

        if self.val_list is not None:
            self.write_new_json(self.val_list, self.val_anno_list, os.path.join(self.dst_folder, 'val_' +dst_name + '.json'))
        print('train_dst:', os.path.join(self.dst_folder, 'train_' +dst_name + '.json'))
        print('val_dst:', os.path.join(self.dst_folder, 'val_' +dst_name + '.json'))

    def split_train_val(self):
        total_len = len(self.image_list)
        train_len = int(total_len * self.train_val_ratio)
        val_len = total_len - train_len

        train_list = self.image_list[:train_len]
        val_list = self.image_list[train_len:]
        
        return train_list, val_list

    def make_dict(self):
        annotation_dict=dict()
        for i in range((len(self.annotations_list))):
            anno = self.annotations_list[i]
            image_id = anno['image_id']
            if image_id not in annotation_dict:
                annotation_dict[image_id]= [anno]
            else:
                annotation_dict[image_id].append(anno)
        return annotation_dict

    def get_anno_list(self, train_list):
        corr_anno_list = []
        image_list = []
        # for annos in self.annotations_list:
        annotation_dict = self.make_dict()
        for i in range(len(train_list)):
            if train_list[i]['id'] not in annotation_dict:
                continue
            image_list.append(train_list[i])
            corr_anno_list.extend(annotation_dict[train_list[i]['id']])
        
        return corr_anno_list, image_list

    def write_new_json(self, image_list, anno_list, dst_file):
        image_dict = dict(
            images=image_list,
            annotations=anno_list,
            categories=self.categories
        )
        with open(dst_file, 'w') as f:
            json.dump(image_dict, f, indent=2)

def main():
    args = parse_args()
    root_path = args.root_path
    json_file = args.json_file
    file_path = os.path.join(root_path,'ImageSet',json_file)
    param_dict = parse_config_json(file_path)
    # root_path = 'data/2d_dataset/class_detection'
    # param_dict = dict()
    # param_dict['date_folders'] = [
    #     '20220921_0922_0923_82']
        # 'driving/2022_05_13_1v_2k',
        # # 'driving/2022_06_22_6v_1w',
        # 'driving/2022_08_22_7v_3w']
    train_val_ratio = 0.9
    date_folders = param_dict['date_folders']
    for date_folder in date_folders:
        dst_folder= 'annotations'+ '/' + date_folder
        json_path= dst_folder + '/' + date_folder.split('/')[-1] + '.json'
        print(json_path)
        ParseHozonData(root_path, dst_folder, json_path, train_val_ratio,is_split_val=True)




if __name__ == '__main__':
    main()

    
