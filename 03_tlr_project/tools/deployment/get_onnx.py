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
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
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



def gather_feat(feat, ind, mask=None):
    """Gather feature according to index.

    Args:
        feat (Tensor): Target feature map.
        ind (Tensor): Target coord index.
        mask (Tensor | None): Mask of feature map. Default: None.

    Returns:
        feat (Tensor): Gathered feature.
    """
    dim = feat.size(2)
    ind = ind.unsqueeze(2).repeat(1, 1, dim)
    feat = feat.gather(1, ind)
    if mask is not None:
        mask = mask.unsqueeze(2).expand_as(feat)
        feat = feat[mask]
        feat = feat.view(-1, dim)
    return feat


def transpose_and_gather_feat(feat, ind):
    """Transpose and gather feature according to index.

    Args:
        feat (Tensor): Target feature map.
        ind (Tensor): Target coord index.

    Returns:
        feat (Tensor): Transposed and gathered feature.
    """
    feat = feat.permute(0, 2, 3, 1).contiguous()
    feat = feat.view(feat.size(0), -1, feat.size(3))
    feat = gather_feat(feat, ind)
    return feat

def get_topk_from_heatmap(scores, k=20):
    """Get top k positions from heatmap.

    Args:
        scores (Tensor): Target heatmap with shape
            [batch, num_classes, height, width].
        k (int): Target number. Default: 20.

    Returns:
        tuple[torch.Tensor]: Scores, indexes, categories and coords of
            topk keypoint. Containing following Tensors:

        - topk_scores (Tensor): Max scores of each topk keypoint.
        - topk_inds (Tensor): Indexes of each topk keypoint.
        - topk_clses (Tensor): Categories of each topk keypoint.
        - topk_ys (Tensor): Y-coord of each topk keypoint.
        - topk_xs (Tensor): X-coord of each topk keypoint.
    """
    batch, _, height, width = scores.size()
    topk_scores, topk_inds = torch.topk(scores.view(batch, -1), k)
    topk_clses = topk_inds // (height * width)
    topk_inds = topk_inds % (height * width)
    topk_ys = topk_inds // width
    topk_xs = topk_inds % width
    topk_xs = topk_xs.int().float()
    return topk_scores, topk_inds, topk_clses, topk_ys, topk_xs

def get_local_maximum(heat, kernel=3):
    """Extract local maximum pixel with given kernel.

    Args:
        heat (Tensor): Target heatmap.
        kernel (int): Kernel size of max pooling. Default: 3.

    Returns:
        heat (Tensor): A heatmap where local maximum pixels maintain its
            own value and other positions are 0.
    """
    pad = (kernel - 1) // 2
    hmax = F.max_pool2d(heat, kernel, stride=1, padding=pad)
    keep = (hmax == heat).float()
    return heat * keep


def decode_heatmap(center_heatmap_pred,
                wh_pred,
                offset_pred,
                k=100,
                kernel=3):
    """Transform outputs into detections raw bbox prediction.

    Args:
        center_heatmap_pred (Tensor): center predict heatmap,
        shape (B, num_classes, H, W).
        wh_pred (Tensor): wh predict, shape (B, 2, H, W).
        offset_pred (Tensor): offset predict, shape (B, 2, H, W).
        img_shape (list[int]): image shape in [h, w] format.
        k (int): Get top k center keypoints from heatmap. Default 100.
        kernel (int): Max pooling kernel for extract local maximum pixels.
        Default 3.

    Returns:
        tuple[torch.Tensor]: Decoded output of CenterNetHead, containing
        the following Tensors:

        - batch_bboxes (Tensor): Coords of each box with shape (B, k, 5)
        - batch_topk_labels (Tensor): Categories of each box with \
            shape (B, k)
    """
    height, width = center_heatmap_pred.shape[2:]
    # inp_h, inp_w = img_shape

    center_heatmap_pred = get_local_maximum(
        center_heatmap_pred, kernel=kernel)

    return center_heatmap_pred
   #### 输出！！！
###topk_scores, topk_inds, topk_clses, topk_ys, topk_xs

    # *batch_dets, topk_ys, topk_xs = get_topk_from_heatmap(
    #     center_heatmap_pred, k=k)
    # batch_scores, batch_index, batch_topk_labels = batch_dets

    # wh = transpose_and_gather_feat(wh_pred, batch_index)
    # offset = transpose_and_gather_feat(offset_pred, batch_index)
    # topk_xs = topk_xs + offset[..., 0]
    # topk_ys = topk_ys + offset[..., 1]
    # tl_x = (topk_xs - wh[..., 0] / 2) * (inp_w / width)
    # tl_y = (topk_ys - wh[..., 1] / 2) * (inp_h / height)
    # br_x = (topk_xs + wh[..., 0] / 2) * (inp_w / width)
    # br_y = (topk_ys + wh[..., 1] / 2) * (inp_h / height)

    # batch_bboxes = torch.stack([tl_x, tl_y, br_x, br_y], dim=2)
    # batch_bboxes = torch.cat((batch_bboxes, batch_scores[..., None]),
    #                         dim=-1)
    # return batch_bboxes, batch_topk_labels


# def recover_to_org_img(det_bboxes):
#     """Transform outputs in preprocessed image to origin image for evaluation and visualize
#     Args:
#         det_bboxes: [N,5]
#     Return:
#         det_bboxes: [N,5]
#     """
#     bbox_offset =  np.array([0.0, 1136.0, 0.0, 1136.0], np.float32)
#     scale_factor = np.array([0.5, 0.5, 0.5, 0.5], np.float32)

#     offset = bbox_offset  #(1136,0),(offset_w, offset_h, offset_w, offset_h)
#     scale_factor = scale_factor #([w_scale, h_scale, w_scale, h_scale])
#     scale_factor = det_bboxes.new_tensor(scale_factor)
#     det_bboxes[...,:4] /= scale_factor
#     offset = det_bboxes.new_tensor(offset)
#     det_bboxes[...,:4] += offset
#     return det_bboxes


def _get_bboxes_single(
                    center_heatmap_pred,
                    wh_pred,
                    offset_pred,
                    img_meta,
                    rescale=False,
                    with_nms=True):
    """Transform outputs of a single image into bbox results.

    Args:
        center_heatmap_pred (Tensor): Center heatmap for current level with
            shape (1, num_classes, H, W).
        wh_pred (Tensor): WH heatmap for current level with shape
            (1, num_classes, H, W).
        offset_pred (Tensor): Offset for current level with shape
            (1, corner_offset_channels, H, W).
        img_meta (dict): Meta information of current image, e.g.,
            image size, scaling factor, etc.
        rescale (bool): If True, return boxes in original image space.
            Default: False.
        with_nms (bool): If True, do nms before return boxes.
            Default: True.

    Returns:
        tuple[Tensor, Tensor]: The first item is an (n, 5) tensor, where
            5 represent (tl_x, tl_y, br_x, br_y, score) and the score
            between 0 and 1. The shape of the second tensor in the tuple
            is (n,), and each element represents the class label of the
            corresponding box.
    """
    topk = 100
    local_maximum_kernel = 3
    # batch_input_shape = (960, 1280)
    #batch_input_shape = (1080, 1920)
    center_heatmap_pred = decode_heatmap(
        center_heatmap_pred,
        wh_pred,
        offset_pred,
        #batch_input_shape,
        k=topk,
        kernel=local_maximum_kernel)

    return center_heatmap_pred

# def _get_bboxes_single(
#                     center_heatmap_pred,
#                     wh_pred,
#                     offset_pred,
#                     img_meta,
#                     rescale=False,
#                     with_nms=True):
#     """Transform outputs of a single image into bbox results.

#     Args:
#         center_heatmap_pred (Tensor): Center heatmap for current level with
#             shape (1, num_classes, H, W).
#         wh_pred (Tensor): WH heatmap for current level with shape
#             (1, num_classes, H, W).
#         offset_pred (Tensor): Offset for current level with shape
#             (1, corner_offset_channels, H, W).
#         img_meta (dict): Meta information of current image, e.g.,
#             image size, scaling factor, etc.
#         rescale (bool): If True, return boxes in original image space.
#             Default: False.
#         with_nms (bool): If True, do nms before return boxes.
#             Default: True.

#     Returns:
#         tuple[Tensor, Tensor]: The first item is an (n, 5) tensor, where
#             5 represent (tl_x, tl_y, br_x, br_y, score) and the score
#             between 0 and 1. The shape of the second tensor in the tuple
#             is (n,), and each element represents the class label of the
#             corresponding box.
#     """
#     topk = 100
#     local_maximum_kernel = 3
#     batch_input_shape = (512, 1920)
#     batch_det_bboxes, batch_labels = decode_heatmap(
#         center_heatmap_pred,
#         wh_pred,
#         offset_pred,
#         batch_input_shape,
#         k=topk,
#         kernel=local_maximum_kernel)

#     det_bboxes = batch_det_bboxes.view([-1, 5]) #(N,5)
#     det_labels = batch_labels.view(-1)

#     # batch_border = det_bboxes.new_tensor(img_meta['border'])[...,
#     #                                                          [2, 0, 2, 0]]
#     # det_bboxes[..., :4] -= batch_border

#     # if rescale:
#     #     det_bboxes[..., :4] /= det_bboxes.new_tensor(
#     #         img_meta['scale_factor'])
#     det_bboxes = recover_to_org_img(det_bboxes)
#     # if with_nms:
#     #     det_bboxes, det_labels = _bboxes_nms(det_bboxes, det_labels,
#     #                                             self.test_cfg)
#     return det_bboxes, det_labels

def get_bboxes(center_heatmap_preds, wh_preds, offset_preds, img_metas=[1], rescale=True, with_nms=False):
        """Transform network output for a batch into bbox predictions.

        Args:
            center_heatmap_preds (list[Tensor]): Center predict heatmaps for
                all levels with shape (B, num_classes, H, W).
            wh_preds (list[Tensor]): WH predicts for all levels with
                shape (B, 2, H, W).
            offset_preds (list[Tensor]): Offset predicts for all levels
                with shape (B, 2, H, W).
            img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            rescale (bool): If True, return boxes in original image space.
                Default: True.
            with_nms (bool): If True, do nms before return boxes.
                Default: False.

        Returns:
            list[tuple[Tensor, Tensor]]: Each item in result_list is 2-tuple.
                The first item is an (n, 5) tensor, where 5 represent
                (tl_x, tl_y, br_x, br_y, score) and the score between 0 and 1.
                The shape of the second tensor in the tuple is (n,), and
                each element represents the class label of the corresponding
                box.
        """
        assert len(center_heatmap_preds) == len(wh_preds) == len(
            offset_preds) == 1
        result_list = []
        
        for img_id in range(len(img_metas)):
            result_list.append(
                _get_bboxes_single(
                    center_heatmap_preds[0][img_id:img_id + 1, ...],
                    wh_preds[0][img_id:img_id + 1, ...],
                    offset_preds[0][img_id:img_id + 1, ...],
                    img_metas[img_id],
                    rescale=rescale,
                    with_nms=with_nms))
        return result_list

smoke_torch_resize = transforms.Resize([544, 960],interpolation=transforms.InterpolationMode.NEAREST)    ### for mdc only support NEAREST

class ModelNet(torch.nn.Module):
    def __init__(self, pp_model):
        super(ModelNet, self).__init__()
        self.pp_model = pp_model
        # self.num_class = num_class
        # self.num_attrs = num_attrs 
        self.ModelNet = torch.nn.Sequential(self.pp_model.backbone, self.pp_model.neck, self.pp_model.bbox_head)
 
    def forward(self, image_input):
       #image_input = smoke_torch_resize(image_input)
       center_heatmap_preds, wh_preds, offset_preds = self.ModelNet(image_input)
       center_heatmap_pred_list = get_bboxes(center_heatmap_preds, wh_preds, offset_preds)

       result = center_heatmap_pred_list[0]
       #cls_scores[0] = get_local_maximum(cls_scores[0],3)
       return  result, wh_preds, offset_preds


def export_inference(model, input_feature, out_root):

    smoke_onnx_path = osp.join(out_root, "centernet.onnx")

    torch.onnx.export(
        model,
        input_feature,
        smoke_onnx_path,
        export_params=True,
        opset_version=11,
        input_names=["input"],
        #output_names = ["output1", "output2","output3", "output4","output5", "output6","output7", "output8","output9"],  ## yovlox
        output_names = ["center_heatmap_pred", "wh_preds", "offset_preds"],  ## yovlox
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

    # import modules from plguin/xx, registry will be updated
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

    #out_root = args.out_file

    model = init_detector(args.config, args.checkpoint, device=args.device)
    # test a single image
    # result = inference_detector(model, args.img)
    # # show the results
    # show_result_pyplot(
    #     model,
    #     args.img,
    #     result,
    #     palette=args.palette,
    #     score_thr=args.score_thr,
    #     out_file=args.out_file)

    device='cpu'
    model = ModelNet(model)
    model.eval()
    model = model.to(device)


#1280x960

    #input_shape = (3, 375, 1242)   
    #img_shape = img_metas[0][0]["pad_shape"]
    input_shape = (3, 600, 1200)
    #input_shape = (img_shape[2], 1088, 1920)
    input_feature = torch.randn(1, *input_shape)   
    input_feature = input_feature.to(device)

    #forward
    

    out_root =  "/home/lengjing/Documents/code/dl-framework-2d/visual_result"
    smoke_onnx_path = export_inference(model, input_feature, out_root)
    #check model
    check_model(smoke_onnx_path)
    onnx_model = onnx.load(smoke_onnx_path)
    model_simp, check = simplify(onnx_model)
    output_simplify_path = osp.join(out_root, "centernet_epoch_190_600_1200.onnxsimplify.onnx")
    onnx.save(model_simp, output_simplify_path)
    assert check, "Simplified ONNX model could not be validated"




if __name__ == '__main__':
    args = parse_args()
    # if args.async_test:
    #     asyncio.run(async_main(args))
    # else:
    main(args)
