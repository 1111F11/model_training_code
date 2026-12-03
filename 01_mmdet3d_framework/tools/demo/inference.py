import os
from copy import deepcopy
from operator import mod
from statistics import mode
import torch
from mmdet3d.structures.bbox_3d.utils import (get_box_type, limit_period,
                                              points_cam2img,
                                              rotation_3d_in_axis, xywhr2xyxyr)
import mmcv
from os import path as osp
# from mmegine.parallel import collate, scatter
from mmengine.dataset import Compose, pseudo_collate
import numpy as np

def to_numpy_float32(tensor):
    return tensor.detach().cpu().numpy().astype(np.float32) if tensor.requires_grad else tensor.cpu().numpy().astype(np.float32)


def dump(save_name, save_feature):
    np.save(save_name+'.npy', save_feature)
    save_feature.tofile(save_name+'.bin')
    
    

def inference_detector(model, img, data, save_log_path, save_log, model_type='bevod'):
    """Inference multiview images with detr detector.

    Args:
        model (nn.Module): The loaded detector.
        image (str): Image files.
        ann_file (str): Annotation files.

    Returns:
        tuple: Predicted results and data from pipeline.
    """
    if 'bev' in model_type:
        return inference_bev(model, img, data, save_log_path, save_log)
    elif 'mono3d' in model_type:
        pass
        # return inference_mono3d(model, img, lidar2img_rts, lidar2cam_rts, cam_intrinsics)
    else:
        assert "Not support"
        return None,None
  

def prepare_data( model, lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists):
    
    # build the data pipeline
    cfg = model.cfg
    box_type_3d, box_mode_3d = get_box_type(cfg.data.test.box_type_3d)
    data = dict(
        cam_intrinsic=cam_intrinsics,
        lidar2img=lidar2img_rts,
        lidar2cam=lidar2cam_rts,
        cam_dist=cam_dists,
        box_type_3d=box_type_3d,
        box_mode_3d=box_mode_3d,
        img_fields=[],
        bbox3d_fields=[],
        pts_mask_fields=[],
        pts_seg_fields=[],
        bbox_fields=[],
        mask_fields=[],
        seg_fields=[])
    return data

def prepare_data_nusc( model, lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists, can_bus):
    
    # build the data pipeline
    cfg = model.cfg
    box_type_3d, box_mode_3d = get_box_type(cfg.data.test.box_type_3d)
    data = dict(
        can_bus=can_bus,
        cam_intrinsic=cam_intrinsics,
        lidar2img=lidar2img_rts,
        lidar2cam=lidar2cam_rts,
        cam_dist=cam_dists,
        box_type_3d=box_type_3d,
        box_mode_3d=box_mode_3d,
        img_fields=[],
        bbox3d_fields=[],
        pts_mask_fields=[],
        pts_seg_fields=[],
        bbox_fields=[],
        mask_fields=[],
        seg_fields=[])
    return data


def prepare_data_onnx( model, lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists):
    
    # build the data pipeline
    cfg = model.cfg
    box_type_3d, box_mode_3d = get_box_type(cfg.data.test.box_type_3d)
    data = dict(
        cam_intrinsic=cam_intrinsics,
        lidar2img=lidar2img_rts,
        lidar2cam=lidar2cam_rts,
        #cam_dist=cam_dists,
        box_type_3d=box_type_3d,
        box_mode_3d=box_mode_3d,
        img_fields=[],
        bbox3d_fields=[],
        pts_mask_fields=[],
        pts_seg_fields=[],
        bbox_fields=[],
        mask_fields=[],
        seg_fields=[])
    return data


def get_onnx_input(model, img, data, save_log_path, save_log=False):
    cfg = model.cfg
    device = next(model.parameters()).device  # model device
    # data.update(img)
    data.update(img)
    test_pipeline = deepcopy(cfg.data.test.pipeline)
    test_pipeline = Compose(test_pipeline)
    data = test_pipeline(data)

    # data = collate([data], samples_per_gpu=1)
    data = pseudo_collate([data], samples_per_gpu=1)
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        # data = scatter(data, [device.index])[0]
        data = scatter(data, [device.index])[0]
    else:
        # this is a workaround to avoid the bug of MMDataParallel
        data['img_metas'] = data['img_metas'][0].data
        data['img'] = data['img'][0].data

    # forward the model
    if save_log:
        input_data = to_numpy_float32(data['img'][0])
        input_data_name = save_log_path + '/input_data'
        dump(input_data_name, input_data)
        input_lidar2img = to_numpy_float32(data['img_metas'][0][0]['lidar2img'])
        input_lidar2img_name = save_log_path +'/input_lidar2img'
        dump(input_lidar2img_name, input_lidar2img)
        
    # with torch.no_grad():
    #     model.eval()
    #     result = model(return_loss=False, rescale=True, **data)
    return data


def inference_bev(model, img, data, save_log_path, save_log=False):
    cfg = model.cfg
    device = next(model.parameters()).device  # model device
    # data.update(img)
    data.update(img)
    test_pipeline = deepcopy(cfg.data.test.pipeline)
    test_pipeline = Compose(test_pipeline)
    data = test_pipeline(data)

    # data = collate([data], samples_per_gpu=1)
    data = pseudo_collate([data], samples_per_gpu=1)
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        # data = scatter(data, [device.index])[0]
        data = scatter(data, [device.index])[0]
    else:
        # this is a workaround to avoid the bug of MMDataParallel
        data['img_metas'] = data['img_metas'][0].data
        data['img'] = data['img'][0].data
    if save_log:
        input_data = to_numpy_float32(data['img'][0])
        input_data_name = save_log_path + '/input_data'
        dump(input_data_name, input_data)
        input_lidar2img = to_numpy_float32(data['img_metas'][0][0]['lidar2img'])
        input_lidar2img_name = save_log_path +'/input_lidar2img'
        dump(input_lidar2img_name, input_lidar2img)
    # forward the model
    with torch.no_grad():
        model.eval()
        result = model(return_loss=False, rescale=True, **data)
    return result, data

def inference_bev_nusc(model, data, save_log=False):
    device = next(model.parameters()).device  # model device
    # data.update(img)
    # data = collate([data], samples_per_gpu=1)
    collate_data = pseudo_collate([data])
    # collate_data['inputs']['imgs'] = torch.stack(collate_data['inputs']['img'], 0)
    # forward the model
    with torch.no_grad():
        results = model.test_step(collate_data)

    return results, collate_data 

def inference_mono3d(model, img, lidar2img_rts, lidar2cam_rts, cam_intrinsics):
    """Inference multiview images with detr detector.

    Args:
        model (nn.Module): The loaded detector.
        image (str): Image files.
        ann_file (str): Annotation files.

    Returns:
        tuple: Predicted results and data from pipeline.
    """
    cfg = model.cfg
    device = next(model.parameters()).device  # model device
    # build the data pipeline
    test_pipeline = deepcopy(cfg.data.test.pipeline)
    test_pipeline = Compose(test_pipeline)
    box_type_3d, box_mode_3d = get_box_type(cfg.data.test.box_type_3d)
    data_list = []
    for intrinsic, image_name in zip(cam_intrinsics,img['filename']):
        img_dict= dict(
            cam_intrinsic=intrinsic,
            filename=image_name
        )
        data = dict(
            img_info=img_dict,
            box_type_3d=box_type_3d,
            img_prefix=None,
            seg_prefix=None,
            proposal_file=None,
            seg_fields=[])
        
        data_list.append(test_pipeline(data))

    # data = collate([data], samples_per_gpu=6)
    # data = collate(data_list, samples_per_gpu=6)
    data = pseudo_collate(data_list, samples_per_gpu=6)
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        # data = scatter(data, [device.index])[0]
        data = scatter(data, [device.index])[0]
    else:
        # this is a workaround to avoid the bug of MMDataParallel
        data['img_metas'] = data['img_metas'][0].data
        data['img'] = data['img'][0].data

    # forward the model
    with torch.no_grad():
        result = model(return_loss=False, rescale=True, **data)
    return result, data