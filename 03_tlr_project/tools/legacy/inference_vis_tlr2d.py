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


def inference_detector(model, imgs):
    """Inference image(s) with the detector.

    Args:
        model (nn.Module): The loaded detector.
        imgs (str/ndarray or list[str/ndarray] or tuple[str/ndarray]):
           Either image files or loaded images.

    Returns:
        If imgs is a list or tuple, the same length list type results
        will be returned, otherwise return the detection results directly.
    """

    if isinstance(imgs, (list, tuple)):
        is_batch = True
    else:
        imgs = [imgs]
        is_batch = False

    cfg = model.cfg
    device = next(model.parameters()).device  # model device

    if isinstance(imgs[0], np.ndarray):
        cfg = cfg.copy()
        # set loading pipeline type
        cfg.data.test['datasets'][0].pipeline[0].type = 'LoadImageFromWebcam'

    cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test['datasets'][0].pipeline)
    test_pipeline = Compose(cfg.data.test.pipeline)

    datas = []
    for img in imgs:
        # prepare data
        if isinstance(img, np.ndarray):
            # directly add img
            data = dict(img=img)
        else:
            # add information into dict
            data = dict(img_info=dict(filename=img), img_prefix=None)
        # build the data pipeline
        data = test_pipeline(data)
        datas.append(data)

    data = collate(datas, samples_per_gpu=len(imgs))
    # just get the actual data from DataContainer
    data['img_metas'] = [img_metas.data[0] for img_metas in data['img_metas']]
    data['imgs'] = [data['imgs'][0].data[0].unsqueeze(dim=0) for img in data['imgs']]
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        data = scatter(data, [device])[0]
    else:
        for m in model.modules():
            assert not isinstance(
                m, RoIPool
            ), 'CPU inference with RoIPool is not supported currently.'

    # forward the model
    with torch.no_grad():
        results = model(return_loss=False, rescale=True, crop_offset=True, **data)

    if not is_batch:
        return results[0]
    else:
        return results
    
color_map_tlr = {
    'tlr_point': (0, 255, 0),
    'tlr_bbox': (0, 0, 255),
    'tlr_text': (255, 255, 255),
    'tlr_position': (0, 0, 255),
}

Tlr_name = ['Red_Turn_right', 'Red_Straight', 'Red_Turn_left', 'Red_Circle', 'Red_Turn_around', 
    'Red_Allow_through', 'Red_Non_passage', 'Yellow_Turn_right',  'Yellow_Straight', 'Yellow_Turn_left', 'Yellow_Circle', 'Yellow_Turn_around', 
    'Yellow_Allow_through',  'Yellow_Non_passage', 'Green_Turn_right',  'Green_Straight', 'Green_Turn_left', 'Green_Circle', 'Green_Turn_around', 
    'Green_Allow_through',  'Green_Non_passage']

def get_timestr():
    cur_time = datetime.datetime.now()
    cur_time_str = '{}-{}-{}-{}-{}'.format(cur_time.year, 
        cur_time.month, cur_time.day, cur_time.hour, cur_time.minute)
    return cur_time_str

def inference_frame(cv_img, model, score_tlr_thr):
    def show_tlr_result(results):
        ojbect_num = 0
        for label in range(len(results)):
            for result in results[label]:
                bbox = result[:4]
                xmin, ymin, xmax, ymax = list(map(int, bbox))
                conf_score = result[4]
                if conf_score >score_tlr_thr:
                    color_score = result[5]
                    color_type = result[6]
                    shape_score = result[7]
                    shape_type = result[8]
                    cv2.rectangle(show_image, (xmin, ymin), (xmax, ymax), color_map_tlr['tlr_bbox'], thickness=3)
                    label_name = Tlr_name[label]
                    cv2.putText(show_image, str(ojbect_num), (xmin+10, ymax+10), cv2.FONT_HERSHEY_SIMPLEX, 1, color_map_tlr['tlr_position'], 3)
                    label_info = str(ojbect_num) + "Class_pred : " + label_name + " : "+ str(conf_score) + "color score : " + str(color_score) + "shape score : " + str(shape_score)        
                    (text_width, text_height), _ = cv2.getTextSize(label_info, cv2.FONT_HERSHEY_SIMPLEX, 1, 3)
                    show_min = ojbect_num * (text_height*2) + 5 + height
                    cv2.putText(show_image, label_info, (10, show_min+20),  cv2.FONT_HERSHEY_SIMPLEX, 1, color_map_tlr['tlr_text'], 3)
                    ojbect_num += 1

    results = inference_detector(model, cv_img)
    height, width, c = cv_img.shape
    show_image = np.zeros([height+400,width,c])
    show_image[:height,:width,:] = cv_img
    Tlr2d_result = results['tlr2d'][0]
    show_tlr_result(Tlr2d_result)
    return show_image

def listfile(data_root, json_path, model, save_path, config_path ,crop_region, resize_region, vis_type_names, Tlr2d_test_data_name):
    dataset_path = os.path.join(data_root, 'ImageSets', 'Main')
    images_path = os.path.join(data_root, 'JPEGImages')
    with open(json_path, 'r') as fjson:
        anno_json_infos = json.load(fjson)

    data_infos = []
    test_data_txt_path = os.path.join(dataset_path, Tlr2d_test_data_name)
    with open(test_data_txt_path, 'r') as file:
        test_data_infos = [line.strip() for line in file.readlines()]
    for test_data_info in  test_data_infos:
        ann_info = anno_json_infos[test_data_info + '.xml']
        res = np.array(ann_info['res'])
        res = res.reshape(len(res), 5)
        img_info = ann_info['img_info']
        height, width = img_info
        r = min(640 / height, 1920 / width)
        res[:, :4] *= r
        resized_info = (int(height * r), int(width * r))
        image_path = os.path.join(images_path, test_data_info + '.jpg')
        data_infos.append({"filename": image_path, "label_infos": [res, img_info, resized_info]})
    for data_info in data_infos:
        image_path = data_info['filename']
        image_file_name = os.path.basename(image_path)
        print(image_file_name)
        cv_img = cv2.imread(image_path)
        cv_img = inference_frame(cv_img, model, 0.45)
        cv2.imwrite(os.path.join(save_path, f"results_{image_file_name}.jpg"), cv_img)

if __name__ == "__main__":
    data_root = "/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/VOCdevkit/VOC2004/"
    json_path = data_root + 'anno_infos.json'
    config_path = "/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/e2e_tlr_two_sensorv_mutil_head_2d_tiny.py"
    checkpoint_path = "/nas_fsd3/wsy/code/Tlr_Sequence/train_model/tlr_2d_1.4_tiny/epoch_50.pth"
    save_path = "/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result"
    save_folder_name = "tlr2d_test"
    save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(save_path, exist_ok=True)
    crop_region =  [0, 640, 0, 1920]
    resize_region = [1440, 480]
    vis_type_names = ['broadcategory', 'turn_around', 'left', 'straight']
    model = init_detector(config_path, checkpoint=checkpoint_path, device='cuda:0')
    Tlr2d_test_data_name = 'test_e2e.txt'

    listfile(data_root, json_path, model, save_path, config_path, crop_region, resize_region, vis_type_names, \
             Tlr2d_test_data_name)
