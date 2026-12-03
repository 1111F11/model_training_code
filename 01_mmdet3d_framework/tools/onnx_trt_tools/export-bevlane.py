# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv

from mmdet3d.apis import inference_multi_modality_detector, init_model
from torch import nn
import torch
import onnx
from onnxsim import simplify
import tools.onnx_trt_tools.exptool as exptool
from pathlib import Path
def parse_args():
    parser = ArgumentParser()
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
    parser.add_argument('save_root', help='Checkpoint file')
    parser.add_argument(  
        '--device', default='cuda:0', help='Device used for inference')  #cuda:0
    parser.add_argument(
        '--cam-type',
        type=str,
        default='CAM_FRONT',
        help='choose camera type to inference')
    args = parser.parse_args()
    return args


class SubclassLaneHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassLaneHeadModule, self).__init__()
        self.model = model

    def forward(self, inputs):
        out = self.model.lane_head.export_onnx(inputs)
        all_scores = out['all_cls_scores']
        all_scores_shape = out['all_cls_scores_shape']
        all_scores_color = out['all_cls_scores_color']
        all_pts = out['all_pts_preds']
        return all_scores, all_scores_shape, all_scores_color, all_pts
    
class SubclassSegHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassSegHeadModule, self).__init__()
        self.model = model

    def forward(self, inputs):
        out = self.model.seg_head.predict(inputs, None)[0]
        pred_semantic_seg = out.pred_semantic_seg.data #(4,180,200)
        return pred_semantic_seg


def main(args):
    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)
    Path(args.save_root).mkdir(exist_ok=True, parents=True)
    lane_head_onnx_path = f"{args.save_root}/lane_head.onnx"
    seg_head_onnx_path = f"{args.save_root}/seg_head.onnx"
        
    # head_input =torch.randn(1, 512, 180, 200).cuda()
    fusion_x_size = 180
    fusion_y_size = 64
    bev_feat =torch.zeros(1, 128, fusion_y_size, fusion_x_size).cuda()
    metas = None
    head_lane = SubclassLaneHeadModule(model)
    torch.onnx.export(head_lane, bev_feat, lane_head_onnx_path, opset_version=11,
            # verbose=True,
            do_constant_folding=False,       
            input_names=["bev_feat"],
            output_names=["all_scores", "all_scores_shape", "all_scores_color", "all_pts"]
        )
    print(f"🚀 The export is completed. ONNX save as {lane_head_onnx_path} 🤗, Have a nice day~")

   

    onnx_orig = onnx.load(lane_head_onnx_path)
    onnx_simp, check = simplify(onnx_orig)
    assert check, "Simplified ONNX model could not be validated"
    onnx.save(onnx_simp, lane_head_onnx_path)
    print(f"🚀 The export is completed. ONNX save as {lane_head_onnx_path} 🤗, Have a nice day~")


    # head_seg = SubclassSegHeadModule(model)
    # torch.onnx.export(head_seg, head_input, seg_head_onnx_path, opset_version=11,
    #         # verbose=True,
    #         do_constant_folding=False,       
    #         input_names=["bev_input"],
    #         output_names=['segmentation'],
    #     )
    # print(f"🚀 The export is completed. ONNX save as {seg_head_onnx_path} 🤗, Have a nice day~")

    # bev_feat = bev_feat.detach().cpu().numpy()
    # bev_feat.tofile(f"{args.save_root}/img_input.bin")

if __name__ == '__main__':
    args = parse_args()
    main(args)
