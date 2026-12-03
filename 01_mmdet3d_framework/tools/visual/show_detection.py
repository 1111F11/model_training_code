# Copyright (c) OpenMMLab. All rights reserved.
from tkinter.messagebox import NO
import mmcv
import numpy as np
import cv2
# import re
import torch
from os import path as osp
from pathlib import Path
from mmdet3d.structures import (CameraInstance3DBoxes, DepthInstance3DBoxes,
                                LiDARInstance3DBoxes, Box3DMode)

# import matplotlib as mpl
# mpl.use('Agg')
from .show_utils import init_bev, draw_bev, draw_lidar_bbox3d_on_img, viz_model_prds,draw_camera_bbox3d_on_img,viz_model_prds_nobev
from tools.demo.inference import to_numpy_float32
def show_multi_modality_result(img,
                               gt_bboxes,
                               pred_bboxes,
                               proj_mat,
                               result_path,
                               filename,
                               box_mode='lidar',
                               img_metas=None,
                               show=False,
                               gt_bbox_color=(61, 102, 255),
                               pred_bbox_color=(241, 101, 72),
                               lidar2cam=None,
                               start_coord=(0,0),
                               pred_scores=None,
                               pred_labels=None,
                               class_bboxes_gt=None):
    """Convert multi-modality detection results into 2D results.

    Project the predicted 3D bbox to 2D image plane and visualize them.

    Args:
        img (np.ndarray): The numpy array of image in cv2 fashion.
        gt_bboxes (:obj:`BaseInstance3DBoxes`): Ground truth boxes.
        pred_bboxes (:obj:`BaseInstance3DBoxes`): Predicted boxes.
        proj_mat (numpy.array, shape=[4, 4]): The projection matrix
            according to the camera intrinsic parameters.
        out_dir (str): Path of output directory.
        filename (str): Filename of the current frame.
        box_mode (str, optional): Coordinate system the boxes are in.
            Should be one of 'depth', 'lidar' and 'camera'.
            Defaults to 'lidar'.
        img_metas (dict, optional): Used in projecting depth bbox.
            Defaults to None.
        show (bool, optional): Visualize the results online. Defaults to False.
        gt_bbox_color (str or tuple(int), optional): Color of bbox lines.
           The tuple of color should be in BGR order. Default: (255, 102, 61).
        pred_bbox_color (str or tuple(int), optional): Color of bbox lines.
           The tuple of color should be in BGR order. Default: (72, 101, 241).
    """
    if box_mode == 'lidar':
        draw_bbox = draw_lidar_bbox3d_on_img
    elif box_mode == 'camera':
        draw_bbox = draw_camera_bbox3d_on_img
    else:
        raise NotImplementedError(f'unsupported box mode {box_mode}')
    gt_img = []
    pred_img = []
       
    if(len(gt_bboxes)!= 0):
        gt_img = draw_bbox(
            gt_bboxes, img, proj_mat, img_metas, color=gt_bbox_color, thickness=2, lidar2cam=lidar2cam, start_coord=start_coord,
            pred_scores=np.ones_like(class_bboxes_gt), pred_labels=class_bboxes_gt, is_gt=True)
        img = gt_img
    # return img

    if pred_bboxes is not None:
        pred_img = draw_bbox(
            pred_bboxes, img, proj_mat, img_metas, color=pred_bbox_color, thickness=2, lidar2cam=lidar2cam,start_coord=start_coord,
            pred_scores=pred_scores, pred_labels=pred_labels, is_gt=False)
    return pred_img

def convert_tensor_to_np(img_tensor):
    '''
    img_tensor: (C,H,W) torch tensor
    return : (H,W,C)
    '''
    img = img_tensor.cpu().numpy().transpose(1,2,0)
    img_mean=[103.530, 116.280, 123.675]
    for i in range(3):
        img[:,:,i] = img[:,:,i] + img_mean[i]
    return img

def show_proj_det_result_meshlab(data,
                                 result,
                                 out_dir,
                                 score_thr=0.0,
                                 show=False,
                                 show_gt=False,
                                 voxel_size=None, 
                                 point_cloud_range=None,
                                 vis_bev=True):
    """Show result of projecting 3D bbox to 2D image by meshlab."""
    assert 'img' in data.keys(), 'image data is not provided for visualization'
    if isinstance(data['img_metas'][0], list):
        img_metas = data['img_metas'][0]
    else:
        img_metas = data['img_metas'][0].data
    if isinstance(img_metas[0], list):
        imglist_filename = img_metas[0][0]['filename']
        lidar2img_list = img_metas[0][0]['lidar2img']
        lidar2cam_list = img_metas[0][0]['lidar2cam']
    else:
        imglist_filename = img_metas[0]['filename']
        lidar2img_list = img_metas[0]['lidar2img']
        lidar2cam_list = img_metas[0]['lidar2cam']
    
    cams_bboxes_pred = []
    bev_bboxes_pred = []
    lidar_bboxes_gt = []
    lidar_bboxes_pred = []

    bev_size = [1000,1000]
    if vis_bev:
        scale = max(bev_size[0] / (point_cloud_range[3]-point_cloud_range[0]),bev_size[1] / (point_cloud_range[4]-point_cloud_range[1]))
        image_bev = init_bev(x_offset=500, y_offset = 500, scale=scale, bev_size=bev_size, dis_interval=10, thickness=2)  #  The radius difference between two adjacent white circles is 10 meters
    else:
        image_bev = np.zeros((bev_size[0], bev_size[1], 3), np.uint8)

    gt_color = (0, 255, 0) #green
    pred_color = (4, 239, 242) # yellow
    gt_dir_color = (0,255,255) # red
    pred_dir_color = (0,0,255) #blue

    if show_gt:
        lidar_bboxes_gt = data['gt_bboxes_3d'][0].data[0][0]
        class_bboxes_gt = data['gt_labels_3d'][0].data[0][0].numpy()
        bev_bboxes_gt =  lidar_bboxes_gt.bev
        draw_bev(image_bev, bev_bboxes_gt, gt_color, gt_dir_color ,class_bboxes_gt,point_cloud_range,scale)
    else:
        class_bboxes_gt = None
    for index, img_filename_lidar2img in enumerate(zip(imglist_filename, lidar2img_list, lidar2cam_list)):

        img_filename= img_filename_lidar2img[0]
        lidar2img = img_filename_lidar2img[1]
        lidar2cam = img_filename_lidar2img[2]
        file_name = osp.split(img_filename)[-1].split('.')[0]
        
        if Path(img_filename).stem.split('_')[0]=='23':
            start_coord = (959, 360) #(x,y)
        else:
            start_coord = (0,0)
        # read from file because img in data_dict has undergone pipeline transform
        # img = mmcv.imread(img_filename)
        # img = cv2.resize(img, (image_scale_x,image_scale_y))
        if isinstance(data['img'][0].data, list):
            img = data['img'][0].data[0][0][index]#(3,448,1600)
        elif isinstance(data['img'][0].data, torch.Tensor):
            img = data['img'][0].data[index]
        else:
            assert "No support"
        img = convert_tensor_to_np(img)

        if isinstance(result, list):
            result = result[0]
        if 'pts_bbox' in result.keys():
            result = result['pts_bbox']
        elif 'img_bbox' in result.keys():
            result = result['img_bbox']
        pred_bboxes = result['boxes_3d'].tensor.numpy()   # lidar
        pred_scores = result['scores_3d'].numpy()
        pred_labels = result['labels_3d'].numpy()
        # filter out low score bboxes for visualization
        if score_thr > 0:
            inds = pred_scores > score_thr
            pred_bboxes = pred_bboxes[inds]
            pred_scores = pred_scores[inds]
            pred_labels = pred_labels[inds]
         
        lidar_bboxes_pred = LiDARInstance3DBoxes(torch.tensor(pred_bboxes), box_dim=9, origin=(0.5, 0.5, 0))   
        cam_bboxes_pred = show_multi_modality_result(
                img,                            
                lidar_bboxes_gt,                        
                lidar_bboxes_pred,
                lidar2img,
                out_dir,
                file_name,
                box_mode='lidar',
                show=show,
                gt_bbox_color=gt_color,
                pred_bbox_color=pred_color,
                lidar2cam=lidar2cam,
                start_coord=start_coord,
                pred_scores=pred_scores,
                pred_labels=pred_labels,
                class_bboxes_gt=class_bboxes_gt)
        
        if cam_bboxes_pred is not None:
            cams_bboxes_pred.append(cam_bboxes_pred)
    result_file_name = imglist_filename[0].split('/')[-1].replace('__CAM_FRONT','').replace('.jpg','')

    if vis_bev:
        bev_bboxes_pred = lidar_bboxes_pred.bev   #in XYWHR format, in shape (N, 5)
        draw_bev(image_bev, bev_bboxes_pred, pred_color, pred_dir_color,None, point_cloud_range, scale)
        viz_model_prds(image_bev, cams_bboxes_pred, out_dir, result_file_name)    
    else:
        viz_model_prds_nobev(cams_bboxes_pred, out_dir, result_file_name)

def show_mono_det_result_meshlab(data,
                                 result,
                                 out_dir,
                                 score_thr=0.0,
                                 show=False,
                                 show_gt=False,
                                 voxel_size=None, 
                                 point_cloud_range=None):
    gt_color = (0, 255, 0) #green
    pred_color = (4, 239, 242) # yellow
    if isinstance(data['img_metas'][0], list):
        img_metas = data['img_metas'][0]
    else:
        img_metas = data['img_metas'][0].data
    
    img_filename = img_metas[0][0]['filename']

    file_name = osp.split(img_filename)[-1].split('.')[0]
    if Path(file_name).stem.split('_')[0]=='23':
        start_coord = (959, 360) #(x,y)
    else:
        start_coord = (0,0)
    # read from file because img in data_dict has undergone pipeline transform
    img = mmcv.imread(img_filename)

    if 'pts_bbox' in result[0].keys():
        result[0] = result[0]['pts_bbox']
    elif 'img_bbox' in result[0].keys():
        result[0] = result[0]['img_bbox']

    pred_bboxes = result[0]['boxes_3d'].tensor.numpy()
    pred_scores = result[0]['scores_3d'].numpy()
    pred_labels = result[0]['labels_3d'].numpy()

    if show_gt:
        gt_bboxes = data['gt_bboxes_3d'][0].data[0][0]
        class_bboxes_gt = data['gt_labels_3d'][0].data[0][0].numpy()
    else:
        gt_bboxes = None
        class_bboxes_gt = None
    # filter out low score bboxes for visualization
    if score_thr > 0:
        inds = pred_scores > score_thr
        pred_bboxes = pred_bboxes[inds]
        pred_scores = pred_scores[inds]
        pred_labels = pred_labels[inds]

    if 'cam2img' not in img_metas[0][0]:
        raise NotImplementedError(
            'camera intrinsic matrix is not provided')

    show_bboxes = CameraInstance3DBoxes(
        pred_bboxes, box_dim=pred_bboxes.shape[-1], origin=(0.5, 1.0, 0.5))
    

    cam_bboxes_pred = show_multi_modality_result(
            img,
            gt_bboxes,
            show_bboxes,
            img_metas[0][0]['cam2img'],
            out_dir,
            file_name,
            box_mode='camera',
            show=show,
            gt_bbox_color=gt_color,
            pred_bbox_color=pred_color,
            img_metas=data['img_metas'],
            start_coord=start_coord,
            pred_scores=pred_scores,
            pred_labels=pred_labels,
            class_bboxes_gt=class_bboxes_gt)
    result_filename = out_dir + '/' + file_name +'.jpg'
    cv2.imwrite(result_filename, cam_bboxes_pred)
    

def show_proj_det_result_meshlab2(data,
                                 result,
                                 visual_bev,
                                 dataset_type='hozon',
                                 img_norm_cfg=None,
                                 clean_img=False,
                                 lidar_path=None):
    lidar2cams = data['data_samples'][0].lidar2cam.astype(np.float32) #(6,4,4)
    cam_intrinsics = data['data_samples'][0].cam2img.astype(np.float32) #(6,4,4)
    imglist_filename = data['data_samples'][0].img_path
    cam_dists = [np.zeros(4,)] * len(cam_intrinsics)
    img_aug_matrix = np.array(data['data_samples'][0].img_aug_matrix).astype(np.float32)
    # lidar_path = []

    if visual_bev.draw_gt:
        if len(data['data_samples'][0].gt_instances_3d)==0:
            lidar_bboxes_gt = []
            class_bboxes_gt = []
            global_id = []
        else:
            lidar_bboxes_gt = data['data_samples'][0].gt_instances_3d.bboxes_3d
            class_bboxes_gt = data['data_samples'][0].gt_instances_3d.labels_3d
            global_id = list(range(len(data['data_samples'][0].gt_instances_3d)))
        gt_boxes, gt_category, gt_scores = visual_bev.get_gt_data(lidar_bboxes_gt, class_bboxes_gt)
    else:
        gt_boxes = []
        gt_category = []
        gt_scores = []
        global_id = []
    imgs = []
    # file_name = osp.split(imglist_filename[0])[-1].split('.')[0]
    # file_name = imglist_filename[0].rsplit('/',2)[-1]
    if dataset_type == 'hozon':
        # namelist = str(imglist_filename[0]).rsplit('/',4)[1:4]
        if imglist_filename[0] == 'null':
            file_name = 'lidar_' + str(data['data_samples'][0].sample_idx)
        else:
            namelist = str(imglist_filename[0]).split('/',3)[-1].rsplit('/',1)[0]
            file_name = namelist.replace('/', '-')
            
    elif dataset_type == 'nusc' or dataset_type == 'argo' or dataset_type == 'openlane':
        file_name = osp.split(imglist_filename[0])[-1].split('.')[0]
    for index in range(len(imglist_filename)):
        img = data['inputs']['img'][0]
        img = img[index].cpu().numpy().transpose(1,2,0)
        img = img[:,:,::-1]
        # for i in range(3):
        #     img[:,:,i] = img[:,:,i] * img_norm_cfg['std'][i]
        #     img[:,:,i] = img[:,:,i] + img_norm_cfg['mean'][i]
        # if img_norm_cfg['bgr_to_rgb']:
        #     img = img[:,:,::-1]
        # img = mmcv.imnormalize(img, img_metas[0]['img_norm_cfg']['mean'], img_metas[0]['img_norm_cfg']['std'],  img_metas[0]['img_norm_cfg']['to_rgb'])
        img = img.astype(np.uint8)
        
        # cv2.imwrite('test.jpg', img)
        # if imglist_filename[index] == 'null':
        #     img = np.zeros((1080,1920,3))
        # else:
        #     img = mmcv.imread(imglist_filename[index])
        if clean_img:
            img = np.zeros_like(img)
        imgs.append(img)
        


    if isinstance(result, list):
        result = result[0]
    if 'pts_bbox' in result.keys():
        result = result['pts_bbox']
    elif 'img_bbox' in result.keys():
        result = result['img_bbox']
    if visual_bev.draw_pred:
        pred_instance = result.pred_instances_3d.cpu()
        pred_boxes = pred_instance.bboxes_3d   # lidar
        pred_scores = pred_instance.scores_3d.numpy()
        pred_labels = pred_instance.labels_3d.numpy()
    else:
        pred_boxes = []
        pred_scores = []
        pred_labels = []
    
    show_img = visual_bev.run(file_name, imgs, pred_boxes, pred_labels, pred_scores, gt_boxes, gt_category, gt_scores,
    lidar2cams, cam_intrinsics, cam_dists,lidar_path, global_id, img_aug_matrix)
    return show_img,file_name

def show_proj_lane_result(data,
                        result,
                        visual_bev,
                        dataset_type='hozon',
                        img_norm_cfg=None,
                        clean_img=True):
    """Show result of projecting 3D bbox to 2D image by meshlab."""
    lidar2cams = data['data_samples'][0].lidar2cam.astype(np.float32) #(6,4,4)
    cam_intrinsics = data['data_samples'][0].cam2img.astype(np.float32) #(6,4,4)
    imglist_filename = data['data_samples'][0].img_path
    cam_dists = [np.zeros(4,)] * len(cam_intrinsics)
    img_aug_matrix = np.array(data['data_samples'][0].img_aug_matrix).astype(np.float32)
    
    # for i, (cam_intrinsic, img_aug) in enumerate(zip(cam_intrinsics, img_aug_matrix)):
    #     post_rots = img_aug_matrix[..., :3, :3][i]
    #     post_trans = img_aug_matrix[..., :3, 3][i]
    #     cam_intrinsic[:3,:3] = np.matmul(post_rots, cam_intrinsic[:3,:3]) + post_trans
    #     cam_intrinsics[i] = cam_intrinsic
    lidar_path = []
        
    if visual_bev.draw_gt:
        if len(data['data_samples'][0].gt_instances_lane) != 0:
            if dataset_type == 'nusc':
                class_bboxes_gt = data['data_samples'][0].gt_instances_lane.det_labels.cpu().numpy()
                gt_lanes = data['data_samples'][0].gt_instances_lane.bboxes.shift_fixed_num_sampled_points_v2.cpu().numpy()
                gt_lane_shape_category = []
                gt_lane_color_category = []
            elif dataset_type == 'hozon':
                gt_lanes = data['data_samples'][0].gt_instances_lane.lanes_3d.shift_fixed_num_sampled_points_v2.cpu().numpy()
                class_bboxes_gt = data['data_samples'][0].gt_instances_lane.lanes_type.cpu().numpy()
                gt_lane_color_category = data['data_samples'][0].gt_instances_lane.lanes_color.cpu().numpy()
                gt_lane_shape_category = data['data_samples'][0].gt_instances_lane.lanes_shape.cpu().numpy()
                gt_lane_split_category = data['data_samples'][0].gt_instances_lane.lanes_split.cpu().numpy()
            global_id = list(range(gt_lanes.shape[0]))
            gt_lanes, gt_category, gt_scores = visual_bev.get_gt_data_lane(gt_lanes, class_bboxes_gt)
        else:
            gt_lanes = []
            gt_category = []
            gt_scores = []
            global_id = []
            gt_lane_shape_category = []
            gt_lane_color_category = []
            gt_lane_split_category = []
    else:
        gt_lanes = []
        gt_category = []
        gt_scores = []
        global_id = []
        gt_lane_shape_category = []
        gt_lane_color_category = []
        gt_lane_split_category = []
    imgs = []
    if dataset_type == 'hozon':
        if imglist_filename[0] == 'null':
            file_name = 'lidar_' + str(data['data_samples'][0].sample_idx)
        else:
            namelist = str(imglist_filename[0]).split('/',3)[-1].rsplit('/',1)[0]
            file_name = namelist.replace('/', '-')
    elif dataset_type == 'nusc' or dataset_type == 'argo' or dataset_type == 'openlane':
        file_name = osp.split(imglist_filename[0])[-1].split('.')[0]
    for index in range(len(imglist_filename)):
        img = data['inputs']['img'][0]
        img = img[index].cpu().numpy().transpose(1,2,0)
        
        if img_norm_cfg != None:
            for i in range(3):
                img[:,:,i] = img[:,:,i] * img_norm_cfg['std'][i]
                img[:,:,i] = img[:,:,i] + img_norm_cfg['mean'][i]
            if img_norm_cfg['bgr_to_rgb']:
                img = img[:,:,::-1]
        # img = mmcv.imnormalize(img, img_metas[0]['img_norm_cfg']['mean'], img_metas[0]['img_norm_cfg']['std'],  img_metas[0]['img_norm_cfg']['to_rgb'])
        img = img.astype(np.uint8)
        
        # cv2.imwrite('test.jpg', img)
        # if imglist_filename[index] == 'null':
        #     img = np.zeros((1080,1920,3))
        # else:
        #     img = mmcv.imread(imglist_filename[index])
        if clean_img:
            img = np.zeros_like(img)
        imgs.append(img)

    if isinstance(result, list):
        result = result[0]
    if 'pts_bbox' in result.keys():
        result = result['pts_bbox']
    elif 'img_bbox' in result.keys():
        result = result['img_bbox']
    if visual_bev.draw_pred:
        pred_instance = result.pred_instances_lane.cpu()
        pred_lanes = pred_instance.pts_3d.numpy()   # lidar
        pred_scores = pred_instance.scores_3d.numpy()
        pred_labels = pred_instance.labels_3d.numpy()
        num_lanes= pred_lanes.shape[0]
        if dataset_type == 'hozon':
            pred_scores_lane_shape = pred_instance.scores_lane_shape
            pred_scores_lane_color = pred_instance.scores_lane_color
            pred_labels_lane_shape = pred_instance.labels_lane_shape
            pred_labels_lane_color = pred_instance.labels_lane_color
            
        else:
            pred_scores_lane_shape = np.zeros(num_lanes)
            pred_scores_lane_color = np.zeros(num_lanes)
            pred_labels_lane_shape = np.zeros(num_lanes)
            pred_labels_lane_color = np.zeros(num_lanes)
        pred_scores_lane_split = np.zeros(num_lanes)
        pred_labels_lane_split = np.zeros(num_lanes)
    else:
        pred_lanes = []
        pred_scores = []
        pred_labels = []
        pred_scores_lane_shape = []
        pred_labels_lane_shape = []
        pred_scores_lane_color = []
        pred_labels_lane_color = []
        pred_scores_lane_split = []
        pred_labels_lane_split = []
    # pts_bbox_scores_3d = pred_boxes
    # dump('/home/lengjing/Documents/code/dl_framework/data/log/pred_boxes', pred_boxes) 
    
    show_img = visual_bev.run(file_name, imgs, pred_lanes, pred_labels, pred_scores, 
                    pred_labels_lane_shape, pred_scores_lane_shape, pred_labels_lane_color, pred_scores_lane_color, 
                    pred_labels_lane_split, pred_scores_lane_split,
                    gt_lanes, gt_category, gt_scores,
                    gt_lane_shape_category, gt_scores,
                    gt_lane_color_category, gt_scores,
                    gt_lane_split_category, gt_scores,
                    lidar2cams, cam_intrinsics, cam_dists,lidar_path, global_id, 50, img_aug_matrix, 'lane')            
    return show_img, file_name

def show_proj_lane_result_v2(data,
                        result,
                        visual_bev,
                        dataset_type='hozon',
                        img_norm_cfg=None,
                        clean_img=True):
    """Show result of projecting 3D bbox to 2D image by meshlab."""
    lidar2cams = data['data_samples'][0].lidar2cam.astype(np.float32) #(6,4,4)
    cam_intrinsics = data['data_samples'][0].cam2img.astype(np.float32) #(6,4,4)
    imglist_filename = data['data_samples'][0].img_path
    cam_dists = [np.zeros(4,)] * len(cam_intrinsics)
    img_aug_matrix = np.array(data['data_samples'][0].img_aug_matrix).astype(np.float32)
    lidar_path = []
    gt_task_data = {
        'lane': data['data_samples'][0].gt_instances_lane,
        'arrow': data['data_samples'][0].gt_instances_lane_arrow,
        'splitpoint': data['data_samples'][0].gt_instances_lane_splitpoint
    }
    if isinstance(result, list):
        result = result[0]
    if 'pts_bbox' in result.keys():
        result = result['pts_bbox']
    elif 'img_bbox' in result.keys():
        result = result['img_bbox']
    pred_task_data = {
        'lane': result.pred_instances_lane,
        'arrow': result.pred_instances_lane_arrow,
        'splitpoint': result.pred_instances_lane_splitpoint
    }
    show_img_task = {}
    for task in pred_task_data.keys():
        gt_data = gt_task_data[task]
        pred_data = pred_task_data[task]
        if visual_bev.draw_gt:
            if len(gt_data) != 0:
                if dataset_type == 'nusc':
                    class_bboxes_gt = gt_data.det_labels.cpu().numpy()
                    gt_lanes = gt_data.bboxes.shift_fixed_num_sampled_points_v2.cpu().numpy()
                    gt_lane_shape_category = []
                    gt_lane_color_category = []
                elif dataset_type == 'hozon':
                    if task == 'lane':
                        gt_lanes = gt_data.lanes_3d.shift_fixed_num_sampled_points_v2.cpu().numpy()#(num_lane,19,20,3)
                    elif task == 'arrow':
                        gt_lanes = gt_data.lanes_3d.unsqueeze(1).cpu().numpy()#(num_lane,1,4,3)
                    elif task == 'splitpoint':
                        gt_lanes = gt_data.lanes_3d.unsqueeze(1).cpu().numpy()
                    class_bboxes_gt = gt_data.lanes_type.cpu().numpy()
                    gt_lane_color_category = gt_data.lanes_color.cpu().numpy()
                    gt_lane_shape_category = gt_data.lanes_shape.cpu().numpy()
                    gt_lane_split_category = gt_data.lanes_split.cpu().numpy()
                global_id = list(range(gt_lanes.shape[0]))
                gt_lanes, gt_category,gt_category_split, gt_scores = visual_bev.get_gt_data_lane(gt_lanes, class_bboxes_gt, gt_lane_split_category)
            else:
                gt_lanes = []
                gt_category = []
                gt_scores = []
                global_id = []
                gt_lane_shape_category = []
                gt_lane_color_category = []
                gt_lane_split_category = []
        else:
            gt_lanes = []
            gt_category = []
            gt_scores = []
            global_id = []
            gt_lane_shape_category = []
            gt_lane_color_category = []
            gt_lane_split_category = []
        imgs = []
        
        if dataset_type == 'hozon':
            if imglist_filename[0] == 'null':
                file_name = 'lidar_' + str(data['data_samples'][0].sample_idx)
            else:
                namelist = str(imglist_filename[0]).split('/',3)[-1].rsplit('/',1)[0]
                file_name = namelist.replace('/', '-')
        elif dataset_type == 'nusc' or dataset_type == 'argo' or dataset_type == 'openlane':
            file_name = osp.split(imglist_filename[0])[-1].split('.')[0]
        for index in range(len(imglist_filename)):
            img = data['inputs']['img'][0]
            img = img[index].cpu().numpy().transpose(1,2,0)
            img = img[:,:,::-1]
            # if img_norm_cfg != None:
            #     for i in range(3):
            #         img[:,:,i] = img[:,:,i] * img_norm_cfg['std'][i]
            #         img[:,:,i] = img[:,:,i] + img_norm_cfg['mean'][i]
            #     if img_norm_cfg['bgr_to_rgb']:
            #         img = img[:,:,::-1]
            # img = mmcv.imnormalize(img, img_metas[0]['img_norm_cfg']['mean'], img_metas[0]['img_norm_cfg']['std'],  img_metas[0]['img_norm_cfg']['to_rgb'])
            img = img.astype(np.uint8)
            
            # cv2.imwrite('test.jpg', img)
            # if imglist_filename[index] == 'null':
            #     img = np.zeros((1080,1920,3))
            # else:
            #     img = mmcv.imread(imglist_filename[index])
            if clean_img or task != 'lane':
                img = np.zeros_like(img)
            
            imgs.append(img)
            

        
        if visual_bev.draw_pred:
            pred_instance = pred_data.cpu()
            pred_lanes = pred_instance.pts_3d.numpy()   # lidar
            pred_scores = pred_instance.scores_3d.numpy()
            pred_labels = pred_instance.labels_3d.numpy()
            num_lanes= pred_lanes.shape[0]
            if dataset_type == 'hozon':
                pred_scores_lane_shape = pred_instance.scores_lane_shape
                pred_scores_lane_color = pred_instance.scores_lane_color
                pred_scores_lane_split = pred_instance.scores_lane_split
                pred_labels_lane_shape = pred_instance.labels_lane_shape
                pred_labels_lane_color = pred_instance.labels_lane_color
                pred_labels_lane_split = pred_instance.labels_lane_split
            else:
                pred_scores_lane_shape = np.zeros(num_lanes)
                pred_scores_lane_color = np.zeros(num_lanes)
                pred_scores_lane_split = np.zeros(num_lanes)
                pred_labels_lane_shape = np.zeros(num_lanes)
                pred_labels_lane_color = np.zeros(num_lanes)
                pred_labels_lane_split = np.zeros(num_lanes)
        else:
            pred_lanes = []
            pred_scores = []
            pred_labels = []
            pred_scores_lane_shape = []
            pred_labels_lane_shape = []
            pred_scores_lane_color = []
            pred_labels_lane_color = []
            pred_scores_lane_split = []
            pred_labels_lane_split = []
        # pts_bbox_scores_3d = pred_boxes
        # dump('/home/lengjing/Documents/code/dl_framework/data/log/pred_boxes', pred_boxes) 
        
        show_img = visual_bev.run(file_name, imgs, pred_lanes, pred_labels, pred_scores, 
                        pred_labels_lane_shape, pred_scores_lane_shape, pred_labels_lane_color, pred_scores_lane_color, 
                        pred_labels_lane_split, pred_scores_lane_split,
                        gt_lanes, gt_category, gt_scores,
                        gt_lane_shape_category, gt_scores,
                        gt_lane_color_category, gt_scores,
                        gt_lane_split_category, gt_scores,
                        lidar2cams, cam_intrinsics, cam_dists,lidar_path, global_id, 50, img_aug_matrix, task)
        show_img_task[task] = show_img
    show_img = np.zeros_like(show_img_task['lane'])
    for task, img in show_img_task.items():
        show_img += img
    return show_img, file_name

def show_proj_lane_result_v3(data,
                        result,
                        visual_bev,
                        dataset_type='hozon',
                        img_norm_cfg=None,
                        clean_img=True):
    """Show result of projecting 3D bbox to 2D image by meshlab."""
    lidar2cams = data['data_samples'][0].lidar2cam.astype(np.float32) #(6,4,4)
    cam_intrinsics = data['data_samples'][0].cam2img.astype(np.float32) #(6,4,4)
    imglist_filename = data['data_samples'][0].img_path
    cam_dists = [np.zeros(4,)] * len(cam_intrinsics)
    img_aug_matrix = np.array(data['data_samples'][0].img_aug_matrix).astype(np.float32)
    lidar_path = []
    gt_task_data = {
        'line': data['data_samples'][0].gt_instances_lane,
        'polygon': data['data_samples'][0].gt_instances_lane_polygon,
        'splitpoint': data['data_samples'][0].gt_instances_lane_splitpoint,
        # 'edge':data['data_samples'][0].gt_instances_lane_roadedge
    }
    if isinstance(result, list):
        result = result[0]
    if 'pts_bbox' in result.keys():
        result = result['pts_bbox']
    elif 'img_bbox' in result.keys():
        result = result['img_bbox']
    pred_task_data = {
        'line': result.pred_instances_lane,
        'polygon': result.pred_instances_lane_polygon,
        'splitpoint': result.pred_instances_lane_splitpoint,
        # 'edge': result.pred_instances_lane_roadedge
    }
    show_img_task = {}
    for task in pred_task_data.keys():
        gt_data = gt_task_data[task]
        pred_data = pred_task_data[task]
        if visual_bev.draw_gt:
            if len(gt_data) != 0:
                if dataset_type == 'nusc':
                    class_bboxes_gt = gt_data.det_labels.cpu().numpy()
                    gt_lanes = gt_data.bboxes.shift_fixed_num_sampled_points_line.cpu().numpy()
                    gt_lane_shape_category = []
                    gt_lane_color_category = []
                elif dataset_type == 'hozon':
                    if task == 'line' or task == 'edge':
                        gt_lanes = gt_data.lanes_3d.shift_fixed_num_sampled_points_v2.cpu().numpy()#(num_lane,19,20,3)
                    elif task == 'polygon':
                        gt_lanes = gt_data.lanes_3d.shift_fixed_num_sampled_points_polygon.cpu().numpy()#(num_lane,1,4,3)
                    elif task == 'splitpoint':
                        gt_lanes = gt_data.lanes_3d.unsqueeze(1).cpu().numpy()
                    gt_label = gt_data.lanes_label.cpu().numpy()
                    gt_attr = gt_data.lanes_attr
                global_id = list(range(gt_lanes.shape[0]))
                # gt_lanes, gt_category,gt_category_split, gt_scores = visual_bev.get_gt_data_lane(gt_lanes, class_bboxes_gt, gt_lane_split_category)
            else:
                gt_lanes = []
                gt_label = []
                gt_attr = []
                global_id = []
        else:
            gt_lanes = []
            gt_label = []
            gt_attr = []
            global_id = []
        imgs = []
        
        if dataset_type == 'hozon':
            if imglist_filename[0] == 'null':
                file_name = 'lidar_' + str(data['data_samples'][0].sample_idx)
            else:
                namelist = str(imglist_filename[0]).split('/',3)[-1].rsplit('/',1)[0]
                file_name = namelist.replace('/', '-')
        elif dataset_type == 'nusc' or dataset_type == 'argo' or dataset_type == 'openlane':
            file_name = osp.split(imglist_filename[0])[-1].split('.')[0]
        for index in range(len(imglist_filename)):
            img = data['inputs']['img'][0]
            img = img[index].cpu().numpy().transpose(1,2,0)
            img = img[:,:,::-1]
            # if img_norm_cfg != None:
            #     for i in range(3):
            #         img[:,:,i] = img[:,:,i] * img_norm_cfg['std'][i]
            #         img[:,:,i] = img[:,:,i] + img_norm_cfg['mean'][i]
            #     if img_norm_cfg['bgr_to_rgb']:
            #         img = img[:,:,::-1]
            # img = mmcv.imnormalize(img, img_metas[0]['img_norm_cfg']['mean'], img_metas[0]['img_norm_cfg']['std'],  img_metas[0]['img_norm_cfg']['to_rgb'])
            img = img.astype(np.uint8)
            
            # cv2.imwrite('test.jpg', img)
            # if imglist_filename[index] == 'null':
            #     img = np.zeros((1080,1920,3))
            # else:
            #     img = mmcv.imread(imglist_filename[index])
            if clean_img or task != 'line':
                img = np.zeros_like(img)
            
            imgs.append(img)
            

        
        if visual_bev.draw_pred:
            pred_instance = pred_data[0].cpu()
            pred_instance_attr = pred_data[1]
            pred_lanes = pred_instance.pts_3d.numpy()   # lidar
            pred_scores = pred_instance.scores_3d.numpy()
            pred_labels = pred_instance.labels_3d.numpy()
            num_lanes= pred_lanes.shape[0]
            if dataset_type == 'hozon':
                pred_attr = pred_instance_attr
            else:
                pred_attr = []
        else:
            pred_lanes = []
            pred_scores = []
            pred_labels = []
            pred_attr = []
        
        show_img = visual_bev.run(file_name, imgs, pred_lanes, pred_labels, pred_scores, 
                        pred_attr,
                        gt_lanes, gt_label, gt_attr,
                        lidar2cams, cam_intrinsics, cam_dists,lidar_path, global_id, 50, img_aug_matrix, task)
        show_img_task[task] = show_img
    show_img = np.zeros_like(show_img_task['line'])
    for task, img in show_img_task.items():
        show_img += img
    return show_img, file_name

def show_proj_seg_result(data,
                        result,
                        visual_bev,
                        dataset_type='hozon',
                        clean_img=False):
    """Show result of projecting 3D bbox to 2D image by meshlab."""
    lidar2cams = data['data_samples'][0].lidar2cam.astype(np.float32) #(6,4,4)
    cam_intrinsics = data['data_samples'][0].cam2img.astype(np.float32) #(6,4,4)
    imglist_filename = data['data_samples'][0].img_path
    cam_dists = [np.zeros(4,)] * len(cam_intrinsics)

    lidar_path = []
        
    if visual_bev.draw_gt:
        gt_segments = data['data_samples'][0].gt_semantic_seg.gt_sem_seg.data.cpu().numpy()
        gt_segments_shape = data['data_samples'][0].gt_semantic_seg_shape.gt_sem_seg.data.cpu().numpy()
        gt_segments_split = data['data_samples'][0].gt_semantic_seg_split.gt_sem_seg.data.cpu().numpy()
    else:
        gt_segments = None
    imgs = []
    if dataset_type == 'hozon':
        file_name = imglist_filename[0].rsplit('/',2)[1]
    elif dataset_type == 'nusc' or dataset_type == 'argo' or dataset_type == 'openlane':
        file_name = osp.split(imglist_filename[0])[-1].split('.')[0] + '_seg.jpg'
    for index in range(len(imglist_filename)):
        img = data['inputs']['img'][0]
        img = img[index].cpu().numpy().transpose(1,2,0)
        
        img = img.astype(np.uint8)
        if clean_img:
            img = np.zeros_like(img)
        # cv2.imwrite('test.jpg', img)
        imgs.append(img)
    if isinstance(result, list):
        result = result[0]
    if visual_bev.draw_pred:
        pred_instance = result.pred_instances_seg
        pred_segments = pred_instance.pred_semantic_seg.data.cpu().numpy()
        pred_segments_shape = pred_instance.pred_semantic_shape_seg.data.cpu().numpy()
        pred_segments_split = pred_instance.pred_semantic_split_seg.data.cpu().numpy()
    else:
        pred_segments = None
        pred_embeding = None
        pred_direction = None
        pred_segments_shape = None
        pred_segments_split = None

    output_format = 'raster'
    show_img = visual_bev.run_seg(output_format, pred_segments, gt_segments, task='senmantic')
    show_img_shape = visual_bev.run_seg(output_format, pred_segments_shape, gt_segments_shape, task='senmantic_shape')
    show_img_split = visual_bev.run_seg(output_format, pred_segments_split, gt_segments_split, task='senmantic_split')
    show_img = np.concatenate((show_img, show_img_shape, show_img_split), axis=0)  
    return show_img, file_name