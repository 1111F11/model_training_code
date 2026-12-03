import argparse
import os
import cv2
import numpy as np
import mmcv
import json
import math
from tqdm import tqdm
import datetime
# from mmdet.apis import  inference_detector
# from mmdet.apis import init_detector, inference_detector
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
from e2e_tlr_map import *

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
        img_info['seqimgs'] = img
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
        outs = []
        task_out = self.model.task_heads[0](x_feature, sizeinfo)
        task_results_list = self.model.task_heads[0].get_decode(*task_out)
        st_feature_output, lf_feature_output = task_results_list[0], task_results_list[1]
        
        st_index = np.argmax(st_feature_output.squeeze().cpu().data.numpy())
        pred_st = st_feature_output[0][st_index]
        pred_st.backward(retain_graph=True) # 调用回调函数，backward_hook
        gradient_st = self.gradient[-2:].cpu().data.numpy()  # [C,H,W]
        weight_st = np.mean(gradient_st, axis=(2, 3))  # [C]
        feature_st = self.feature[-2:].cpu().data.numpy()  # [C,H,W]
        cam_st = feature_st * weight_st[:, :, np.newaxis, np.newaxis]  # [C,H,W]
        cam_st = np.sum(cam_st, axis=1)  # [H,W]
        cam_st = np.maximum(cam_st, 0)  # ReLU
        # 数值归一化
        cam_st -= np.min(cam_st)
        cam_st /= np.max(cam_st)
        # resize to 224*224
        resized_cam_st = cv2.resize(cam_st.transpose(1, 2, 0), (self.resize_size[0], self.resize_size[1]))
        cam_st = resized_cam_st.transpose(2, 0, 1)

        self.model.zero_grad()
        lf_index = np.argmax(lf_feature_output.squeeze().cpu().data.numpy())
        pred_lf = lf_feature_output[0][lf_index]
        pred_lf.backward() # 调用回调函数，backward_hook
        gradient_lf = self.gradient[-2:].cpu().data.numpy()  # [C,H,W]
        weight_lf = np.mean(gradient_lf, axis=(2, 3))  # [C]
        feature_lf = self.feature[-2:].cpu().data.numpy()  # [C,H,W]
        cam_lf = feature_lf * weight_lf[:, :, np.newaxis, np.newaxis]  # [C,H,W]
        cam_lf = np.sum(cam_lf, axis=1)  # [H,W]
        cam_lf = np.maximum(cam_lf, 0)  # ReLU
        # 数值归一化
        cam_lf -= np.min(cam_lf)
        cam_lf /= np.max(cam_lf)
        
        resized_cam_lf = cv2.resize(cam_lf.transpose(1, 2, 0), (self.resize_size[0], self.resize_size[1]))
        cam_lf = resized_cam_lf.transpose(2, 0, 1)        
        return [cam_st, cam_lf, st_feature_output, lf_feature_output]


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
    
def vis_e2etlr_feature_map(img1, img2, results, crop_region):
    H, W, C = img1.shape
    st_img_front = np.ascontiguousarray((img1.copy()[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :]))
    st_img_fish_front = np.ascontiguousarray(img2.copy()[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :])
    cam_st = results[0]
    cam_st_front = cv2.resize(np.ascontiguousarray(cam_st[0]), (crop_region[0][3] - crop_region[0][2],  crop_region[0][1] - crop_region[0][0]))
    cam_st_fish_front = cv2.resize(np.ascontiguousarray(cam_st[1]), (crop_region[1][3] - crop_region[1][2],  crop_region[1][1] - crop_region[1][0]))
    cam_st_front  = gen_cam(st_img_front, cam_st_front)
    cam_st_fish_front  = gen_cam(st_img_fish_front, cam_st_fish_front)
    
    
    lf_img_front = np.ascontiguousarray((img1.copy()[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :]))
    lf_img_fish_front = np.ascontiguousarray(img2.copy()[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :])
    cam_lf = results[1]
    cam_lf_front = cv2.resize(np.ascontiguousarray(cam_lf[0]), (crop_region[0][3] - crop_region[0][2],  crop_region[0][1] - crop_region[0][0]))
    cam_lf_fish_front = cv2.resize(np.ascontiguousarray(cam_lf[1]), (crop_region[1][3] - crop_region[1][2],  crop_region[1][1] - crop_region[1][0]))
    cam_lf_front  = gen_cam(lf_img_front, cam_lf_front)
    cam_lf_fish_front  = gen_cam(lf_img_fish_front, cam_lf_fish_front)
    
    return [cam_st_front, cam_st_fish_front, cam_lf_front, cam_lf_fish_front]
    

    
def inference_frame(seqimgs, model, img_name, save_path, config_path, crop_region, resize_region):
    results = inference_detector(model, seqimgs, img_name, config_path)
    img_path = seqimgs[-1]
    img1 = cv2.imread(img_path[0])
    img2 = cv2.imread(img_path[1])
    # show_img  = cv2.vconcat([img1, img2])
    feature_map_result = vis_e2etlr_feature_map(img1, img2, results, crop_region)
    st_front_img = img1.copy()
    st_fish_front_img = img2.copy()
    lf_front_img = img1.copy()
    lf_fish_front_img = img2.copy()

    st_front_img[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :] = feature_map_result[0]
    st_fish_front_img[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :] = feature_map_result[1]

    lf_front_img[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :] = feature_map_result[2]
    lf_fish_front_img[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :] = feature_map_result[3]
    st_predict = torch.max(results[2][0])
    st_predict_index = torch.argmax(results[2][0])

    text_info_st = 'st_score: '+ str(round(results[2][0][0].item(),4)) + " , " + str(round(results[2][0][1].item(),4))  + " , " + str(round(results[2][0][2].item(),4))  + "  " + \
                'st_predict: '+ str(round(st_predict.item(),4)) + "  "  + st_map[int(st_predict_index)]

    lf_predict = torch.max(results[3][0])
    lf_predict_index = torch.argmax(results[3][0])      
    text_info_lf = 'lf_score: '+ str(round(results[3][0][0].item(),4)) + " , " + str(round(results[3][0][1].item(),4))  + " , " + str(round(results[3][0][2].item(),4)) + " " + \
                'lf_predict: '+ str(round(lf_predict.item(),4)) + "  "  + lf_map[int(lf_predict_index)]
   
    scale_factor = 0.5  # 缩小因子，可以根据需要调整
    small_image1 = cv2.resize(st_front_img, None, fx=scale_factor, fy=scale_factor)
    small_image2 = cv2.resize(st_fish_front_img, None, fx=scale_factor, fy=scale_factor)
    small_image3 = cv2.resize(lf_front_img, None, fx=scale_factor, fy=scale_factor)
    small_image4 = cv2.resize(lf_fish_front_img, None, fx=scale_factor, fy=scale_factor)
    image_height, image_width, _ = small_image1.shape
 
    
    canvas = np.zeros((3 * image_height, 4 * image_width, 3), dtype=np.uint8)
    
    
    canvas[0:image_height, 0:image_width] = small_image1
    canvas[0:image_height, image_width:image_width*2] = small_image2
    canvas[0:image_height, image_width*2:image_width*3] = small_image3
    canvas[0:image_height, image_width*3:] = small_image4

    # 将下面两张图像放在下边
    canvas[image_height:image_height*3, 0:image_width*2] = img1
    canvas[image_height:image_height*3, image_width*2:] = img2


    # new_image = np.zeros((3 * image_height, 2 * image_width, 3), dtype=np.uint8)
    # new_image[0:image_height, 0:image_width, :] = st_front_img
    # new_image[0:image_height, image_width:2*image_width, :] = st_fish_front_img
    # new_image[image_height:2*image_height, 0:image_width, :] = lf_front_img
    # new_image[image_height:2*image_height, image_width:2*image_width, :] = lf_fish_front_img
    # new_image[image_height*2:3*image_height, 0:image_width, :] = img1
    # new_image[image_height*2:3*image_height, image_width:2*image_width, :] = img2

    
    cv2.putText(canvas, text_info_st, (1000,1000), cv2.FONT_HERSHEY_SIMPLEX, 5,  (0, 0, 255), 5)
    cv2.putText(canvas, text_info_lf, (1000,2000), cv2.FONT_HERSHEY_SIMPLEX, 5,  (0, 0, 255), 5)

    # new_image = cv2.resize(canvas, (image_width*2, int(image_height*3)))
    # 保存新图像
    cv2.imwrite(save_path +'.jpg', canvas)
    


    
def listfile(json_path, image_root,  model, save_path, config_path ,crop_region, resize_region):
    with open(json_path, 'r') as json_file:
        json_infos = json.load(json_file)
    num_len = len(json_infos)
    vis_step = 30
    for index in range(num_len-10):
        if index % vis_step == 0 and index != 0:
            continue
        sequnce_images = json_infos[index:index+10]
        seqimgs = []
        image_71_name = sequnce_images[-1][-1]
        for i in range(10):
            image_71_path = os.path.join(image_root, 'camera_venc_encoded_mbuf_71', sequnce_images[i][0])
            image_73_path = os.path.join(image_root, 'camera_venc_encoded_mbuf_73', sequnce_images[i][1])
            seqimgs.append([image_71_path, image_73_path])
        show_image_path = os.path.join(save_path, os.path.basename(image_71_name))
        cv_img = inference_frame(seqimgs, model, image_71_name, show_image_path, config_path, crop_region, resize_region)

if __name__ == "__main__":
    image_root =  "/nas_fsd/wsy_data/code/Tlr_Sequence/data/Hozon_Dataset/bag_data/EP40-0S-42_EP40_MDC_0430_0918_2023-09-22-05-33-11_5"
    json_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/data/Hozon_Dataset/bag_data/EP40-0S-42_EP40_MDC_0430_0918_2023-09-22-05-33-11_5/data.json"
    config_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/projects_2d/configs/Tlr/e2e_tlr_two_sensorv1.py"
    checkpoint_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/train_model/tlr_tca_two_sensor_1248_3840_empty_10.27/latest.pth"
    save_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/inference_result/05-33-11_5"
    save_folder_name = "e2e_tlr_base"
    save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(save_path, exist_ok=True)
    # crop_region = [0,640,0,1920]
    crop_region = [[0, 1248, 0, 3840], [0, 1248, 0, 3840]]
    resize_region = [960,320]
    model = ModelNet(config_path, checkpoint_path, resize_region, device='cuda').eval()
    listfile(json_path, image_root,  model, save_path, config_path ,crop_region, resize_region)
