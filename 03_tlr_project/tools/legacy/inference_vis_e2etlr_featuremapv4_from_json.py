import argparse
import os
import cv2
import numpy as np
import mmcv
import json
import math
from tqdm import tqdm
import datetime
import torch.nn.functional as F
from random import shuffle

import torch
from mmcv.ops import RoIPool
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

from mmdet.core import get_classes
from mmdet.datasets import replace_ImageToTensor
from mmdet.datasets.pipelines import Compose
from mmdet.models import build_detector
import warnings
from pathlib import Path
from e2e_tlr_map import *
from vis_feature_map_utils import *

color_map_e2etlr = {
    'e2etlr': (255, 0, 0)
}

def init_detector(config, checkpoint=None, device='cuda:0', cfg_options=None):
    """Initialize a detector from config file.

    Args:
        config (str, :obj:`Path`, or :obj:`mmcv.Config`): Config file path,
            :obj:`Path`, or the config object.
        checkpoint (str, optional): Checkpoint path. If left as None, the model
            will not load any weights.
        cfg_options (dict): Options to override some settings in the used
            config.

    Returns:
        nn.Module: The constructed detector.
    """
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

def inference_detector(model, imgs, img_name, config_path):

    imgs = [imgs]
    is_batch = False

    cfg = mmcv.Config.fromfile(config_path)
    device = next(model.parameters()).device  # model device
    test_pipeline = Compose(cfg.test_pipeline)

    datas = []
    for img in imgs:
        # prepare data
        img_info = {}
        img_info['seqimgs'] = img['seqimgs']
        img_info['seqimgsname'] = img_name
        data = dict(img_info=img_info, ann_info = [])
        # build the data pipeline
        data = test_pipeline(data)
        datas.append(data)
 
    
    data = collate(datas, samples_per_gpu=len(imgs))
    # just get the actual data from DataContainer
    data['img_metas'] = data['img_metas']
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        data = scatter(data, [device])[0]
    else:
        for m in model.modules():
            assert not isinstance(
                m, RoIPool
            ), 'CPU inference with RoIPool is not supported currently.'

    # forward the model
    # with torch.no_grad():
    results = model(**data)
  
    return results
    



class ModelNet(torch.nn.Module):
    def __init__(self, config_file, checkpoint_file, resize_region, device):
        super().__init__()
        self.device = device
        self.model = init_detector(config_file, checkpoint_file, device=device)
        self.layer_name = self.get_net_conv_name(self.model)
        self.handlers = []
        self.vis_middle_feature_process = {}
        self.config = mmcv.Config.fromfile(config_file)
        self.resize_size = resize_region
 
        
    def get_net_conv_name(self,net):
        for name, m in net.named_modules():
            # print(name)
            if name == "backbone.layer4.1.conv2":
            # if name == "model.resnet.layer4.1.conv2":
                return name
        return None
    
    def _get_features_hook(self, module, input, output):
        # print("!!!!!!!!!!!")
        self.feature = output
        # print("feature shape:{}".format(output.size()))

    def _get_grads_hook(self, module, input_grad, output_grad):
        # print("#$##########")
        self.gradient = output_grad[0]
        
    def _register_hook(self):
        for handle in self.handlers:
            handle.remove()
        for (name, module) in self.model.named_modules():
            if name == self.layer_name:
                self.handlers.append(module.register_forward_hook(self._get_features_hook)) # 对某个特征层注册
                self.handlers.append(module.register_backward_hook(self._get_grads_hook))

    def gen_cam(self, image, mask):
        """
        生成CAM图
        :param image: [H,W,C],原始图像
        :param mask: [H,W],范围0~1
        :return: tuple(cam,heatmap)
        """
        # mask转为heatmap
        image = image / 255.0
        heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
        heatmap = np.float32(heatmap) / 255
        # heatmap = heatmap[..., ::-1]  # gbr to rgb

        # 合并heatmap到原始图像
        cam = heatmap + np.float32(image)
        return self.norm_image(cam), (heatmap * 255).astype(np.uint8)

    def forward(self, img_metas, imgs):
        self._register_hook()
        B = imgs.size(0)
        if imgs is not None:
            if imgs.dim() == 6: # seq time mode
                B, T, N, C, H, W = imgs.size()
                imgs = imgs.view(B * T * N, C, H, W)
            else:
                assert  "imgs size error"

        backbone_feature = self.model.extract_feat(imgs)
        x_feature = backbone_feature[-1]
        sizeinfo = [B, T, N]
        task_out, show_topk_feature = self.model.task_heads[0](x_feature, sizeinfo, vis_feature = True)
        task_results_list = self.model.task_heads[0].get_decode(*task_out)
        feature_cam_lists = []
        for feature_output_index, feature_output in enumerate(task_results_list):
            max_index = np.argmax(feature_output.squeeze().cpu().data.numpy())
            pred_feature = feature_output[0][max_index]
            pred_feature.backward(retain_graph=True) # 调用回调函数，backward_hook
            gradient_feature = self.gradient[-2:].cpu().data.numpy()  # [B, C, H, W]            
            weight_feature = np.mean(gradient_feature, axis=(2, 3))  # [B, C]
            feature_value = self.feature[-2:].cpu().data.numpy()  # [B,C,H,W]
            cam_temp = feature_value * weight_feature[:, :, np.newaxis, np.newaxis]  # [B,C,H,W]
            cam_temp = np.sum(cam_temp, axis=1)  # [H,W]
            cam_temp = np.maximum(cam_temp, 0)  # ReLU
            # 数值归一化
            cam_temp -= np.min(cam_temp)
            cam_temp /= np.max(cam_temp)
            # resize to 224*224
            resized_cam = cv2.resize(cam_temp.transpose(1, 2, 0), (self.resize_size[0], self.resize_size[1]))
            cam = resized_cam.transpose(2, 0, 1)
            feature_cam_lists.append([cam, feature_output])
            self.model.zero_grad()
        show_topk_feature_bc = show_topk_feature[:, 0, :, :]
        show_topk_feature_other = show_topk_feature[:, 1, :, :]
        show_topk_feature_bc_resize = cv2.resize(show_topk_feature_bc.cpu().data.numpy().transpose(1, 2, 0), (self.resize_size[0], self.resize_size[1]))
        show_topk_feature_other_resize = cv2.resize(show_topk_feature_other.cpu().data.numpy().transpose(1, 2, 0), (self.resize_size[0], self.resize_size[1]))
        feature_cam_lists.append(show_topk_feature_bc_resize)
        feature_cam_lists.append(show_topk_feature_other_resize)        
        return feature_cam_lists
        
def norm_image(image):
    """
    标准化图像
    :param image: [H,W,C]
    :return:
    """
    image = image.copy()
    image -= np.max(np.min(image), 0)
    image /= np.max(image)
    image *= 255.
    return np.uint8(image)

def gen_cam(image , mask):
    """
    生成CAM图
    :param image: [H,W,C],原始图像
    :param mask: [H,W],范围0~1
    :return: tuple(cam,heatmap)
    """
    # mask转为heatmap
    image = image / 255.0
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255

    # 合并heatmap到原始图像
    cam = heatmap + np.float32(image)
    return norm_image(cam)

def gen_topk_img(vis_topk_feature, crop_region, img1, img2):
    front_vis_topk_feature = vis_topk_feature[0]
    front_vis_topk_feature -= np.min(front_vis_topk_feature) 
    front_vis_topk_feature /= np.max(front_vis_topk_feature)
    vis_topk_feature_front = cv2.applyColorMap(np.uint8(255 * front_vis_topk_feature), cv2.COLORMAP_JET)/255
    front_img = img1[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :].copy()/255
    cam_front= vis_topk_feature_front + np.float32(front_img)
    cam_front = norm_image(cam_front)

    fishfront_vis_topk_feature = vis_topk_feature[1]
    fishfront_vis_topk_feature -= np.min(fishfront_vis_topk_feature) 
    fishfront_vis_topk_feature /= np.max(fishfront_vis_topk_feature)
    vis_topk_feature_fishfront = cv2.applyColorMap(np.uint8(255 * fishfront_vis_topk_feature), cv2.COLORMAP_JET)/255
    fish_front_img = img2[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :].copy()/255
    cam_fishfront= vis_topk_feature_fishfront + np.float32(fish_front_img)
    cam_fishfront = norm_image(cam_fishfront)
    return cam_front, cam_fishfront
    
def vis_e2etlr_feature_map(img1, img2, results, crop_region): #  crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    H, W, C = img1.shape
    cam_img_lists = []
    for index, result in enumerate(results[:4]):
        img_front = np.ascontiguousarray((img1.copy()[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :]))
        img_fish_front = np.ascontiguousarray(img2.copy()[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :])
        ori_result_front = cv2.resize(np.ascontiguousarray(result[0][0]), (crop_region[0][3] - crop_region[0][2],  crop_region[0][1] - crop_region[0][0]))
        ori_result_fish_front = cv2.resize(np.ascontiguousarray(result[0][1]), (crop_region[1][3] - crop_region[1][2],  crop_region[1][1] - crop_region[1][0]))
        cam_front  = gen_cam(img_front, ori_result_front)
        cam_fish_front  = gen_cam(img_fish_front, ori_result_fish_front)
        cam_img_lists.append([cam_front, cam_fish_front])
    topk_feature_map_front_bc = cv2.resize(np.ascontiguousarray(results[4][:,:,0]), (crop_region[0][3] - crop_region[0][2],  crop_region[0][1] - crop_region[0][0]))
    topk_feature_map_fish_front_bc = cv2.resize(np.ascontiguousarray(results[4][:,:,1]), (crop_region[1][3] - crop_region[1][2],  crop_region[1][1] - crop_region[1][0]))

    topk_feature_map_front_other = cv2.resize(np.ascontiguousarray(results[5][:,:,0]), (crop_region[0][3] - crop_region[0][2],  crop_region[0][1] - crop_region[0][0]))
    topk_feature_map_fish_front_other = cv2.resize(np.ascontiguousarray(results[5][:,:,1]), (crop_region[1][3] - crop_region[1][2],  crop_region[1][1] - crop_region[1][0]))

    return cam_img_lists, [topk_feature_map_front_bc, topk_feature_map_fish_front_bc, topk_feature_map_front_other, topk_feature_map_fish_front_other]
    
def inference_frame(seqimgs, model, img_name, save_path, config_path, crop_region, resize_region, vis_type_names):
    results = inference_detector(model, seqimgs, img_name, config_path)
    # img_path = seqimgs['seqimgs'][-1]
    img_path = seqimgs['seqimgs'][0]
    label_info = seqimgs['seqlabels']
    img1 = cv2.imread(img_path[0])
    img2 = cv2.imread(img_path[1])

    feature_map_results, vis_topk_feature = vis_e2etlr_feature_map(img1, img2, results, crop_region)

    img_txt_infos = []
    save_diff_flag = True
    for feature_map_index, feature_map_result in enumerate(feature_map_results):
        front_img = img1.copy()
        fish_front_img = img2.copy()      
        front_img[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :] = feature_map_result[0]
        fish_front_img[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :] = feature_map_result[1]
        predict_scores = torch.max(results[feature_map_index][1])
        predict_scores_index = torch.argmax(results[feature_map_index][1])
        vis_type_name = vis_type_names[feature_map_index]
        type_name = type_names[feature_map_index]
        if feature_map_index ==0 :
            text_info = vis_type_name +'_score: '+ str(round(results[feature_map_index][1][0][0].item(),4)) + " , " + str(round(results[feature_map_index][1][0][1].item(),4))  + "  " + \
                        type_name[int(predict_scores_index)] + ', label_info: ' + type_name[label_info[feature_map_index]]
        else:
            text_info = vis_type_name+'_score: '+ str(round(results[feature_map_index][1][0][0].item(),4)) + " , " + str(round(results[feature_map_index][1][0][1].item(),4))  + "  " + \
                str(round(results[feature_map_index][1][0][2].item(),4)) + " , " +  type_name[int(predict_scores_index)] + ', label_info: ' + type_name[label_info[feature_map_index]]
        img_txt_infos.append([front_img, fish_front_img, text_info])
        if type_name[label_info[feature_map_index]] != 'ignore' and type_name[label_info[feature_map_index]] != type_name[int(predict_scores_index)]:
            save_diff_flag = True 
    
    if save_diff_flag == True:
        image_height, image_width, _ = img1.shape
        new_image_feature = np.zeros((2 * image_height, 4 * image_width, 3), dtype=np.uint8)
        img_txt_info = img_txt_infos[0]
        front_img = img_txt_info[0]
        fish_front_img = img_txt_info[1] 
        new_image_feature[0:image_height, 0:image_width, :] = front_img
        new_image_feature[0:image_height, image_width:image_width*2, :] = fish_front_img
        cv2.putText(new_image_feature, vis_type_names[0], (200,200), cv2.FONT_HERSHEY_SIMPLEX, 5,  (0, 0, 0), 5)

        img_txt_info = img_txt_infos[1]
        front_img = img_txt_info[0]
        fish_front_img = img_txt_info[1] 
        new_image_feature[0:image_height, image_width*2:image_width*3, :] = front_img
        new_image_feature[0:image_height, image_width*3:image_width*4, :] = fish_front_img
        cv2.putText(new_image_feature, vis_type_names[1], (200 + image_width*2,200), cv2.FONT_HERSHEY_SIMPLEX, 5,  (0, 0, 0), 5)

        img_txt_info = img_txt_infos[2]
        front_img = img_txt_info[0]
        fish_front_img = img_txt_info[1] 
        new_image_feature[image_height*1:image_height*2, 0:image_width, :] = front_img
        new_image_feature[image_height*1:image_height*2, image_width:image_width*2, :] = fish_front_img
        cv2.putText(new_image_feature, vis_type_names[2], (200, image_height+200), cv2.FONT_HERSHEY_SIMPLEX, 5,  (0, 0, 0), 5)
        
        img_txt_info = img_txt_infos[3]
        front_img = img_txt_info[0]
        fish_front_img = img_txt_info[1] 
        new_image_feature[image_height*1:image_height*2, image_width*2:image_width*3, :] = front_img
        new_image_feature[image_height*1:image_height*2, image_width*3:image_width*4, :] = fish_front_img
        cv2.putText(new_image_feature, vis_type_names[3], (image_width*2+200, image_height+200), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 0), 5)
        new_image_feature = cv2.resize(new_image_feature,(image_width*2, image_height))
        
        new_image_ori_bc = np.zeros((image_height, 2 * image_width, 3), dtype=np.uint8)
        new_image_ori_bc[0:image_height, 0:image_width, :] = img1.copy()
        new_image_ori_bc[0:image_height, image_width:image_width*2, :] = img2.copy()
        vis_topk_feature_front_bc, vis_topk_feature_fish_front_bc = gen_topk_img(vis_topk_feature[:2], crop_region, img1, img2)
        new_image_ori_bc[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :] = vis_topk_feature_front_bc
        new_image_ori_bc[crop_region[1][0]:crop_region[1][1], image_width + crop_region[1][2]:image_width + crop_region[1][3], :] = vis_topk_feature_fish_front_bc

        vis_topk_feature_front_other, vis_topk_feature_fish_front_other = gen_topk_img(vis_topk_feature[2:], crop_region, img1, img2)
        new_image_ori_other = np.zeros((image_height, 2 * image_width, 3), dtype=np.uint8)
        new_image_ori_other[0:image_height, 0:image_width, :] = img1.copy()
        new_image_ori_other[0:image_height, image_width:image_width*2, :] = img2.copy()
        new_image_ori_other[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :] = vis_topk_feature_front_other
        new_image_ori_other[crop_region[1][0]:crop_region[1][1], image_width + crop_region[1][2]:image_width + crop_region[1][3], :] = vis_topk_feature_fish_front_other
        
        ori_final_image = cv2.vconcat([new_image_ori_bc, new_image_ori_other])
        final_image = cv2.vconcat([new_image_feature, ori_final_image])
        cv2.putText(final_image, img_txt_infos[0][2], (500,4000), cv2.FONT_HERSHEY_SIMPLEX, 5,  (0, 0, 255), 5)
        cv2.putText(final_image, img_txt_infos[1][2], (500,4300), cv2.FONT_HERSHEY_SIMPLEX, 5,  (0, 255, 0), 5)
        cv2.putText(final_image, img_txt_infos[2][2], (500,4600), cv2.FONT_HERSHEY_SIMPLEX, 5,  (255, 0, 0), 10)
        cv2.putText(final_image, img_txt_infos[3][2], (500,4900), cv2.FONT_HERSHEY_SIMPLEX, 5,  (255, 255, 0), 10)
        resize_final_image = cv2.resize(final_image, (image_width,int(image_height*1.5)))
        cv2.imwrite(save_path, resize_final_image)
    
def interval_continuous_frame_extraction(json_infos, extract_frame_model):
    step_frame = extract_frame_model[1]
    sequence_lists = []
    for json_index, json_info in enumerate(json_infos):
        json_values = list(json_info.items())[0][1]
        seqlabels = json_info['label_info']
        same_sequence_num = len(json_values)
        start_index = 0
        same_sequncen_imgs = []
        while start_index < same_sequence_num:
            same_sequncen_imgs.append(json_values[start_index])
            if len(same_sequncen_imgs) == step_frame:
                sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
                same_sequncen_imgs = []
                sequence_lists.append(sequence_all_data)
            start_index += 1
        if len(same_sequncen_imgs) == step_frame:
            sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
            sequence_lists.append(sequence_all_data)
            
    return sequence_lists

def load_single_json_annotations(sequence_lists, data_root):
    data_infos = []
    for sequence_list in sequence_lists:
        image7173_paths = []
        seqimgsname = sequence_list['seqimgs'][0]['json_name']
        seqlabelnames = sequence_list['seqlabels']
        if seqlabelnames == "empty":
            seqlabel_loadscene = 1
            # seqlabel_light = [-1, -1, -1, -1]
            seqlabel_light = [-1, -1, -1]
        else:
            seqlabel_loadscene = 0
            # seqlabel_light = [self.turn_around_name2num[seqlabelnames[0]], self.left_name2num[seqlabelnames[1]],
            #     self.straight_name2num[seqlabelnames[2]], self.right_name2num[seqlabelnames[3]]]
            seqlabel_light = [turn_around_name2num[seqlabelnames[0]], left_name2num[seqlabelnames[1]], straight_name2num[seqlabelnames[2]]]
        
        for image_info in sequence_list['seqimgs']:
            json_name = image_info['json_name']
            image_71_name = image_info['image_71']
            image_73_name = image_info['image_73']
            image7173_paths.append([os.path.join(data_root, 'camera-71', image_71_name), os.path.join(data_root, 'camera-73', image_73_name)])
        # data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]]))
        data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2]]))

    return data_infos


def extract_frame_annotations(ann_file, extract_frame_model):
    with open(ann_file, 'r') as fjson:
        json_infos = json.load(fjson)
    sequence_lists = interval_continuous_frame_extraction(json_infos, extract_frame_model)
    return sequence_lists


def listfile(data_root, json_path,  model, save_path, config_path ,crop_region, resize_region, extract_frame_model, vis_type_names):
    with open(json_path, 'r') as json_file:
        json_infos = json.load(json_file)
    data_infos = []
    data_paths = json_infos['eval_mdoel']
    for data_path in data_paths:
        sequence_lists = extract_frame_annotations(os.path.join(data_root, data_path[0], data_path[1]), extract_frame_model)
        data_info = load_single_json_annotations(sequence_lists, os.path.join(data_root, data_path[0]))
        data_infos.extend(data_info)
    
    for data_index, data_info in enumerate(data_infos):
        if data_index % 20 != 0 :
            continue
        seqimg_pahts = data_info['seqimgs']
        seqimgsname = data_info['seqimgsname']
        seqlabels = data_info['seqlabels']
        save_name = (os.path.basename(seqimgsname)[:-5] + '.jpg')
        # if save_name != '1698464279.566118717.jpg' or save_name != '1689937570.873766899.jpg' or  save_name != '1698468783.864415884.jpg' or save_name != '1698469263.402951717.jpg':
        # if save_name != '1698464279.566118717.jpg':
        #     continue
        show_image_path = os.path.join(save_path, os.path.basename(seqimgsname)[:-5] + '.jpg')
        inference_frame(data_info, model, seqimgsname, show_image_path, config_path, crop_region, resize_region, vis_type_names)

if __name__ == "__main__":
    data_root = "/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/labeled_data_tlr/"
    json_path = data_root + 'model_data_distribution.json'
    config_path = "/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/e2e_tlr_two_sensorv12_04.py"
    checkpoint_path = "/nas_fsd3/wsy/code/Tlr_Sequence/train_model/2_query_expand_data_Focalloss/latest.pth"
    save_path = "/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result"
    save_folder_name = "2_query_expand_data_Focalloss"
    save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(save_path, exist_ok=True)
    # crop_region = [0,640,0,1920]
    crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    resize_region = [1920, 640]
    vis_type_names = ['broadcategory', 'turn_around', 'left', 'straight']
    extract_frame_model = ['interval_continuous_frame_extraction', 5]
    model = ModelNet(config_path, checkpoint_path, resize_region, device='cuda').eval()
    listfile(data_root, json_path, model, save_path, config_path ,crop_region, resize_region, extract_frame_model, vis_type_names)
