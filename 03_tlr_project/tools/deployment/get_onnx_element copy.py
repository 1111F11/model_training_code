# Copyright (c) Hozon. All rights reserved.
import asyncio
from argparse import ArgumentParser

from mmdet.apis import (async_inference_detector, inference_detector,
                        init_detector, show_result_pyplot)
from mmcv import Config, DictAction
import os
import torch
import onnx
import os
import onnxruntime
from onnxsim import simplify
from os import path as osp
import torch.nn.functional as F
import numpy as np
from torchvision import transforms


def parse_args():
    parser = ArgumentParser()
    # parser.add_argument('img', help='Image file')
    parser.add_argument('--config', default='/root/wsy/dl-framework-2d/projects_2d/configs/element/yolo_base_element_hozon.py', help='Config file')
    parser.add_argument('--checkpoint', default='/bucket_vepfs/wsy_data/code/model_train_data/work_dirs/element#20230423422#Ctrbarrowall/epoch_40.pth',help='Checkpoint file')
    parser.add_argument('--out-file', default=None, help='Path to output file')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--palette',
        default='coco',
        choices=['coco', 'voc', 'citys', 'random'],
        help='Color palette used for visualization')
    parser.add_argument(
        '--score-thr', type=float, default=0.3, help='bbox score threshold')
    parser.add_argument(
        '--async-test',
        action='store_true',
        help='whether to set async options for async inference.')
    args = parser.parse_args()
    return args

def export_inference(model, input_feature, out_root):
    smoke_onnx_path = osp.join(out_root, "elementCTRBArrowAll40epoch.onnx")
    torch.onnx.export(
        model,
        input_feature,
        smoke_onnx_path,
        export_params=True,
        opset_version=11,
        input_names=["input"],
        #output_names = ["output1", "output2","output3", "output4","output5", "output6","output7", "output8","output9"],  ## yovlox
        output_names = ["Ctrb","Arrow"],  ## yovlox
        keep_initializers_as_inputs=True,
        do_constant_folding=True)
    print("pfe module export success: ", smoke_onnx_path)
    return smoke_onnx_path

def check_model(model_path):
    onnx_model = onnx.load(model_path)
    onnx.checker.check_model(onnx_model)


def main(args):
    # build the model from a config file and a checkpoint file
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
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
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

    model = init_detector(args.config, args.checkpoint, device=args.device)
    if hasattr(model, 'forward_dummy'):
        model.forward = model.forward_dummy
    device='cuda'
    model.eval()
    model = model.to(device)

    input_shape = (3, 512, 960)
    #input_shape = (img_shape[2], 1088, 1920)
    input_feature = torch.randn(1, *input_shape)   
    input_feature = input_feature.to(device)

    out_root =  "/root/wsy/dl-framework-2d/onnx_file"
    smoke_onnx_path = export_inference(model, input_feature, out_root)
    #check model
    check_model(smoke_onnx_path)
    onnx_model = onnx.load(smoke_onnx_path)
    model_simp, check = simplify(onnx_model)
    output_simplify_path = osp.join(out_root, "elementCTRBArrowAll40epoch.onnxsimplify.onnx")
    onnx.save(model_simp, output_simplify_path)
    assert check, "Simplified ONNX model could not be validated"

if __name__ == '__main__':
    args = parse_args()
    # if args.async_test:
    #     asyncio.run(async_main(args))
    # else:
    main(args)
