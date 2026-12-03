import os
import cv2
import mmcv
import json
from tqdm import tqdm
import torch.nn.functional as F

import torch
from mmcv.ops import RoIPool
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

from mmdet.core import get_classes
from mmdet.models import build_detector
import warnings
from pathlib import Path
from tlr_tools.tlr_map import *
from tlr_tools.tlr_tools_utils import *
from argparse import ArgumentParser

def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

def init_detector(config, checkpoint=None, device='cuda:0', cfg_options=None):
    if isinstance(config, (str, Path)):
        config = mmcv.Config.fromfile(config)
    elif not isinstance(config, mmcv.Config):
        raise TypeError('config must be a filename or Config object, '
                        f'but got {type(config)}')
    if cfg_options is not None:
        config.merge_from_dict(cfg_options)
    if 'pretrained' in config.model:
        config.model.pretrained = None
    
    if hasattr(config, 'plugin'):
        if config.plugin:
            import importlib
            if hasattr(config, 'plugin_dir'):
                plugin_dir = config.plugin_dir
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
                _module_dir = os.path.dirname(config.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)    
    
    elif 'init_cfg' in config.model.backbone:
        config.model.backbone.init_cfg = None
    config.model.train_cfg = None
    model = build_detector(config.model, test_cfg=config.get('test_cfg'))
    if checkpoint is not None:
        checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
        if 'CLASSES' in checkpoint.get('meta', {}):
            model.CLASSES = checkpoint['meta']['CLASSES']
        else:
            warnings.simplefilter('once')
            warnings.warn('Class names are not saved in the checkpoint\'s '
                          'meta data, use COCO classes by default.')
            model.CLASSES = get_classes('coco')
    model.cfg = config  # save the config in the model for convenience
    model.to(device)
    model.eval()

    if device == 'npu':
        from mmcv.device.npu import NPUDataParallel
        model = NPUDataParallel(model)
        model.cfg = config

    return model
    
class ModelNet(torch.nn.Module):
    def __init__(self, config_file, checkpoint_file, resize_region, device):
        super().__init__()
        self.device = device
        self.model = init_detector(config_file, checkpoint_file, device=device)
        self.config = mmcv.Config.fromfile(config_file)
 
    def forward(self, img):
        B, T, N, C, H, W = img.size()
        img = img.view(B * T * N, C, H, W)
        features = self.model.extract_feat(img)
        results = dict()

        ### e2etlr head ###
        sizeinfo = [B, T, N]
        last_feature = features[-1]
        e2etlr_task_out = self.model.task_heads[1](last_feature, sizeinfo)
        e2etlr_task_results_list = self.model.task_heads[1].get_decode(*e2etlr_task_out)
        results[self.model.task_heads[1].task_name] = e2etlr_task_results_list
        return results

def inference_frame(data_infos, model, args):
    ### extract needed vis data ###
    inference_sequence_images = []
    for data_index, data_info in enumerate(data_infos):
        if data_index % args.vis_step_num != 0 :
            continue
        inference_sequence_images.append(data_info)
    
    ### build dataset ###
    e2etlr_json_dataset = E2etlrJsonDataset(args, inference_sequence_images)
    e2etlr_data_loader = DataLoader(e2etlr_json_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    ### inference model and vis images ###
    for datas in tqdm(e2etlr_data_loader, total=len(e2etlr_data_loader)):
        imgs, imgs_paths, imgs_labels = datas
        imgs = imgs.to(args.device)
        results = model(imgs)
        eletlr_pred_result = results['e2etlr']

        ### e2etlr result decode and vis images ###
        for index in range(imgs_labels.shape[0]):
            img_label = imgs_labels[index]

            ### decode ####
            img_txt_infos = []
            ### decode e2etlr class ###
            for model_index in range(5):
                model_pred = eletlr_pred_result[model_index][index]
                predict_scores = torch.max(model_pred)
                predict_scores_index = torch.argmax(model_pred)
                e2e_type_name = e2e_type_names[model_index]
                e2e_type_id2name = e2e_type_id2names[model_index]
                label = img_label[model_index]
                if model_index == 0:
                    text_info = e2e_type_name +'_score: '+ str("{:.4f}".format(model_pred[0].item())) + " , " +  str("{:.4f}".format(model_pred[1].item()))   + "  " + \
                            e2e_type_id2name[int(predict_scores_index)] + " ,  label is " +   e2e_type_id2name[int(label)]
                elif model_index != 4:
                    text_info = e2e_type_name +'_score: '+ str("{:.4f}".format(model_pred[0].item())) + " , " +  str("{:.4f}".format(model_pred[1].item()))   + "  " + \
                            str("{:.4f}".format(model_pred[2].item())) + " , " + e2e_type_id2name[int(predict_scores_index)] + " ,  label is " +   e2e_type_id2name[int(label)]
                else:
                    if predict_scores < args.e2etlrrighthreshold:
                        predict_scores_index = -1
                    text_info = e2e_type_name +'_score: '+ str("{:.4f}".format(model_pred[0].item())) + " , " +  str("{:.4f}".format(model_pred[1].item()))   + "  " + \
                        str("{:.4f}".format(model_pred[2].item())) + " , " +  str("{:.4f}".format(model_pred[3].item()))   + "  " + \
                            e2e_type_id2name[int(predict_scores_index)] + " ,  label is " +   e2e_type_id2name[int(label)]
                img_txt_infos.append(text_info)

            ### vis images ####
            front_img = cv2.imread(imgs_paths['front_img_path'][index])
            fishfront_img = cv2.imread(imgs_paths['fishfront_img_path'][index])
            save_image = cv2.hconcat([front_img, fishfront_img])
            cv2.putText(save_image, img_txt_infos[0], (200,1800), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 0, 255), 4)
            cv2.putText(save_image, img_txt_infos[1], (200,2000), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 255, 0), 4)
            cv2.putText(save_image, img_txt_infos[2], (4000,1600), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 0, 0), 4)
            cv2.putText(save_image, img_txt_infos[3], (4000,1800), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 255, 0), 4)
            cv2.putText(save_image, img_txt_infos[4], (4000,2000), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 255, 0), 4)
            image_save_path = os.path.join(args.save_path, os.path.basename(imgs_paths['front_img_path'][index]))
            cv2.imwrite(image_save_path, save_image)       
             
def listfile(args, model):
    ### load data json ###
    with open(args.json_path, 'r') as json_file:
        json_infos = json.load(json_file)

    ### process data json ###
    data_infos = []
    data_paths = json_infos['eval_mdoel']
    for data_path in data_paths:
        ann_file = os.path.join(args.data_root, data_path[0], data_path[1])
        with open(ann_file, 'r') as f:
            single_json_infos = json.load(f)
        if args.extract_frame_model[0] != 'interval_continuous_frame_extraction':
            print('e2e model is not interval_continuous_frame_extraction')
            exit
        sequence_lists = interval_continuous_frame_extraction(single_json_infos, args.extract_frame_model)
        data_info = load_single_json_annotations(sequence_lists, os.path.join(args.data_root, data_path[0]), only_vis_right=True)
        data_infos.extend(data_info)
    
    ### inference ###
    inference_frame(data_infos, model, args)

if __name__ == "__main__":
    ### make args ###
    args = parse_args()

    ### set input data info ###
    args.data_root = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/'
    json_name = 'label_data_tlr_orin/combine_mdc&orin_4.2_add_4.18base_4.19.json'
    # json_name = 'label_data_tlr_orin/model_data_distribution_small.json'
    args.json_path = os.path.join(args.data_root, json_name)

    ### set model info ###
    args.config_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/Hozon_tlr_mutilhead_sequencev1.py"
    args.checkpoint_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/train_model/tlr_sequence_data_4.19_right_empty/epoch_50.pth"

    ### set output info ###
    save_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/evalution_file"
    save_folder_name = "tlr_sequence_data_4.19_right_empty"
    args.save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(args.save_path, exist_ok=True)
    
    ### set other info ###
    args.crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    args.resize_region = [1920, 640]
    args.vis_type_names = ['broadcategory', 'turn_around', 'left', 'straight']
    args.extract_frame_model = ['interval_continuous_frame_extraction', 5]
    args.vis_step_num = 1
    args.batch_size = 6
    args.num_workers = 20
    args.e2etlrrighthreshold = 0.45
    args.device = 'cuda'
    
    model = ModelNet(args.config_path, args.checkpoint_path, args.resize_region, device=args.device).eval()
    
    ### run ###
    listfile(args, model)
