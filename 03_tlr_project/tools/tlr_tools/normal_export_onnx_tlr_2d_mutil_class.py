# Copyright (c) Hozon. All rights reserved.
from argparse import ArgumentParser
from mmdet.apis import init_detector
from mmcv import Config
import os
import torch
import onnx
import os
from onnxsim import simplify
from os import path as osp
import torch.nn.functional as F
import numpy as np

class ModelNet(torch.nn.Module):
    def __init__(self,config_file, checkpoint_file, device, cfg):
        super().__init__()
        self.device = device
        self.model = init_detector(config_file, checkpoint_file, device=device)
        self.cfg = cfg
                
    def forward(self, x):
        # backbone
        img_backbone_feats = self.model.backbone(x)
        # neck
        img_neck_feats = self.model.neck(img_backbone_feats)
        
        # tlr2d head
        tlr2d_task_out = self.model.task_heads[0](img_neck_feats)
        tlr2d_results =  self.model.task_heads[0].get_onnx_decode_bboxes(*tlr2d_task_out)

        Tlr_cls_scores, Tlr_cls_bboxes, Tlr_objectness, Tlr_shape, Tlr_color = tlr2d_results
        tlr_2d_result = torch.cat([Tlr_cls_scores, Tlr_cls_bboxes, Tlr_objectness.unsqueeze(-1), Tlr_shape, Tlr_color], dim=-1)

        outs = []
        outs.append(tlr_2d_result)
        return tlr_2d_result

def export_inference(model, input_feature, out_root, out_name, onnx_input_name, onnx_output_name):
    smoke_onnx_path = osp.join(out_root, out_name)
    torch.onnx.export(
        model,
        input_feature,
        smoke_onnx_path,
        export_params=True,
        opset_version=15,
        input_names=onnx_input_name,
        output_names=onnx_output_name,
        keep_initializers_as_inputs=True,
        do_constant_folding=True)

    print("pfe module export success: ", smoke_onnx_path)
    return smoke_onnx_path

def export_inference_mutil_batch(model, input_feature, out_root, out_name, onnx_input_name, onnx_output_name):
    smoke_onnx_path = osp.join(out_root, out_name)
    dynamic_axes = {
        onnx_input_name[0]: {0: 'batch_size'}
        # onnx_output_name[0]: {0: 'batch_size', 1: 'output_wh', 2: 'output_channel'}
    }
    print(onnx_input_name)
    print(onnx_output_name)
    # exit()
    torch.onnx.export(
        model,
        input_feature,
        smoke_onnx_path,
        export_params=True,
        opset_version=15,
        input_names=onnx_input_name,
        output_names=onnx_output_name,
        keep_initializers_as_inputs=True,
        do_constant_folding=True,
        dynamic_axes=dynamic_axes
    )
    print("pfe module export success: ", smoke_onnx_path)
    return smoke_onnx_path

def check_model(model_path):
    onnx_model = onnx.load(model_path)
    onnx.checker.check_model(onnx_model)

def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--config', default='/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/Hozon_tlr_mutilhead_2d_mutil_class_excavate.py', help='Config file')
    parser.add_argument('--checkpoint', default='/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/train_model/tlr2d_mutilclass_excavate_day/epoch_40.pth',help='Checkpoint file')
    # parser.add_argument('--input-shape', default=(2, 3, 480, 1440),help='Checkpoint file') # small
    parser.add_argument('--input-shape', default=(2, 3, 960, 2880),help='Checkpoint file') # large
    parser.add_argument('--out-file', default='/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr2d_mutilclass_excavate_day/', help='Path to output file')
    parser.add_argument('--out-name', default='tlr2d_mutil_class_excavate_day_960_2880.onnx', help='Path to output file')
    parser.add_argument('--onnx-input-name', default = ["image"], help='Path to output file')
    parser.add_argument('--onnx-output-name', default = ["tlr2d_output"], help='Path to output file')
    parser.add_argument('--device', default='cuda:0', help='Device used for inference')
    args = parser.parse_args()
    return args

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

    out_root =  args.out_file
    os.makedirs(out_root, exist_ok=True)
    out_name = args.out_name
    
    device='cuda'
    model = ModelNet(args.config, args.checkpoint, device=args.device, cfg=cfg).eval()
    model = model.to(device)

    input_shape = args.input_shape
    input_feature = torch.randn(input_shape)   
    input_feature = input_feature.to(device)

    onnx_input_name = args.onnx_input_name
    onnx_output_name = args.onnx_output_name
    # smoke_onnx_path = export_inference(model, input_feature, out_root, out_name, onnx_input_name, onnx_output_name)
    smoke_onnx_path = export_inference_mutil_batch(model, input_feature, out_root, out_name, onnx_input_name, onnx_output_name)
    
    #check model
    check_model(smoke_onnx_path)
    onnx_model = onnx.load(smoke_onnx_path)
    model_simp, check = simplify(onnx_model)
    output_simplify_path = osp.join(out_root, 'simplify' + out_name)
    onnx.save(model_simp, output_simplify_path)
    assert check, "Simplified ONNX model could not be validated"


if __name__ == '__main__':
    args = parse_args()
    main(args)
