# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv

from inference import inference_multi_modality_detector, init_model,pipeline_data_camera_onnx
from mmdet3d.registry import VISUALIZERS
from torch import nn
import torch
import onnx
from onnxsim import simplify
import numpy as np
from copy import deepcopy
from pathlib import Path
def parse_args():
    parser = ArgumentParser()
    parser.add_argument('pcd', help='Point cloud file')
    parser.add_argument('img', help='image file')
    parser.add_argument('ann', help='ann file')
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

def main(args):
    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)

    device='cuda:0'
    # device='cpu'
    model = model.to(device)

    # test a single image and point cloud sample
    data_pipeline, data = pipeline_data_camera_onnx(model, args.pcd, args.img,
                                                     args.ann, args.cam_type)
    batch_inputs = dict()
    batch_inputs['imgs']=data['inputs']['imgs']
    imgs=batch_inputs['imgs']
    batch_input_metas = [item.metainfo for item in data['data_samples']]
    model = model.eval()
    save_root = args.save_root
    Path(save_root).mkdir(exist_ok=True, parents=True)
    for i in range(imgs.shape[0]):
        save_name_lidar2img=save_root+"/lidar2img"+str(i)+".bin"
        save_name_cam2img=save_root+"/cam2img"+str(i)+".bin"
        save_name_camera2lidar=save_root+"/cam2lidar"+str(i)+".bin"
        save_name_img_aug_matrix=save_root+"/img_aug_matrix"+str(i)+".bin"
        #---------------------
        save_name_input=save_root+"/input_image_"+str(i)+".bin"
        save_name_camera_backbone_camera_feature=save_root+"/camera_backbone_camera_feature_"+str(i)+".bin"
        save_name_camera_backbone_depth_weights=save_root+"/camera_backbone_depth_weights_"+str(i)+".bin"
        save_name_vtransform_bev_feat_downsample=save_root+"/vtransform_bev_feat_downsample_"+str(i)+".bin"
        save_name_vtransform_bev_feat=save_root+"/vtransform_bev_feat_"+str(i)+".bin"
        
        save_name_center_head_heatmap=save_root+"/center_head_heatmap_"+str(i)+".bin"
        save_name_center_head_reg=save_root+"/center_head_reg_"+str(i)+".bin"
        save_name_center_head_height=save_root+"/center_head_height_"+str(i)+".bin"
        save_name_center_head_dim=save_root+"/center_head_dim_"+str(i)+".bin"
        save_name_center_head_rot=save_root+"/center_head_rot_"+str(i)+".bin"
        save_name_center_head_vel=save_root+"/center_head_vel_"+str(i)+".bin"

        save_name_lane_head_all_scores=save_root+"/lane_head_all_scores_"+str(i)+".bin"
        save_name_lane_head_all_scores2=save_root+"/lane_head_all_scores2_"+str(i)+".bin"
        save_name_lane_head_all_scores_shape=save_root+"/lane_head_all_scores_shape_"+str(i)+".bin"
        save_name_lane_head_all_scores_color=save_root+"/lane_head_all_scores_color_"+str(i)+".bin"
        save_name_lane_head_all_pts=save_root+"/lane_head_all_pts_"+str(i)+".bin"

        # batch_input_metas
        meta = batch_input_metas[i]
        lidar2image = meta['lidar2img']
        camera_intrinsics = meta['cam2img']
        camera2lidar=meta['cam2lidar']
        img_aug_matrix = np.asarray(meta.get('img_aug_matrix', np.eye(4)))
        # lidar_aug_matrix = meta.get('lidar_aug_matrix', np.eye(4))
        lidar2image.tofile(save_name_lidar2img)
        camera_intrinsics.tofile(save_name_cam2img)
        camera2lidar.tofile(save_name_camera2lidar)
        img_aug_matrix.tofile(save_name_img_aug_matrix)
        img=imgs[i].unsqueeze(dim=0)


        img.detach().cpu().numpy().tofile(save_name_input)
        x = model.img_backbone(imgs[i])
        x = model.img_neck(x)
        if not isinstance(x, torch.Tensor):
            x = x[0]

        BN, C, H, W = x.size()
        B = 1
        x_backbone = x.view(B, int(BN / B), C, H, W)
        x, camera_feature, camera_depth_weights  = model.view_transform.get_cam_feats_export(x_backbone)
        camera_feature.detach().cpu().numpy().tofile(save_name_camera_backbone_camera_feature)
        camera_depth_weights.detach().cpu().numpy().tofile(save_name_camera_backbone_depth_weights)

        bev_feat, bev_feat_downsample = model.extract_feat_export(dict(imgs=img), [batch_input_metas[i]])
        bev_feat[0].detach().cpu().numpy().tofile(save_name_vtransform_bev_feat)
        bev_feat_downsample.detach().cpu().numpy().tofile(save_name_vtransform_bev_feat_downsample)

        x_center_head = model.bbox_head(bev_feat)
        
        heatmap, reg, height, dim, rot, vel = get_boxes(x_center_head)
        heatmap.detach().cpu().numpy().tofile(save_name_center_head_heatmap)
        reg.detach().cpu().numpy().tofile(save_name_center_head_reg)
        height.detach().cpu().numpy().tofile(save_name_center_head_height)
        dim.detach().cpu().numpy().tofile(save_name_center_head_dim)
        rot.detach().cpu().numpy().tofile(save_name_center_head_rot)
        vel.detach().cpu().numpy().tofile(save_name_center_head_vel)

        
        x_lane_head = model.lane_head.export_onnx(bev_feat[0])
        x_lane_head_2 = model.lane_head(bev_feat,[batch_input_metas[i]])
        all_scores = x_lane_head['all_cls_scores']
        all_scores_2 = x_lane_head_2['all_cls_scores'][-1]
        all_scores_shape = x_lane_head['all_cls_scores_shape']
        all_scores_color = x_lane_head['all_cls_scores_color']
        all_pts = x_lane_head['all_pts_preds']

        all_scores_2.detach().cpu().numpy().tofile(save_name_lane_head_all_scores2)
        all_scores.detach().cpu().numpy().tofile(save_name_lane_head_all_scores)
        all_scores_shape.detach().cpu().numpy().tofile(save_name_lane_head_all_scores_shape)
        all_scores_color.detach().cpu().numpy().tofile(save_name_lane_head_all_scores_color)
        all_pts.detach().cpu().numpy().tofile(save_name_lane_head_all_pts)

        
def get_boxes(preds_dicts):
    reg = []
    height = []
    dim = []
    rot = []
    vel = []
    heatmap = []
    for task_id, preds_dict in enumerate(preds_dicts):
        heatmap.append(preds_dict[0]['heatmap'])
        reg.append(preds_dict[0]['reg'])
        height.append(preds_dict[0]['height'])
        dim.append(preds_dict[0]['dim'])
        rot.append(preds_dict[0]['rot'])

        if 'vel' in preds_dict[0]:
            vel.append(preds_dict[0]['vel'])

    heatmap = torch.cat(heatmap, dim=1)
    reg = torch.cat(reg, dim=1)
    height = torch.cat(height, dim=1)
    dim = torch.cat(dim, dim=1)
    rot = torch.cat(rot, dim=1)
    vel = torch.cat(vel, dim=1)

    return heatmap, reg, height, dim, rot, vel

    # img=imgs[0].unsqueeze(dim=0)
    # with torch.no_grad():
    #     # save_root = args.save_root
    #     camera_backbone_onnx = f"{save_root}/camera.backbone.onnx"
    #     torch.onnx.export(
    #         camera_model,
    #         (img),
    #         camera_backbone_onnx,
    #         input_names=["img"],
    #         output_names=["camera_feature"],
    #         opset_version=11,
    #         do_constant_folding=True,
    #     )

    #     onnx_orig = onnx.load(camera_backbone_onnx)
    #     onnx_simp, check = simplify(onnx_orig)
    #     assert check, "Simplified ONNX model could not be validated"
    #     onnx.save(onnx_simp, camera_backbone_onnx)
    #     print(f"🚀 The export is completed. ONNX save as {camera_backbone_onnx} 🤗, Have a nice day~")












if __name__ == '__main__':
    args = parse_args()
    main(args)
