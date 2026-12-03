import os
import cv2
import numpy as np
import json
import onnxruntime
from tqdm import tqdm
from tlr_map import *
from tlr_tools_utils import *
from argparse import ArgumentParser
import multiprocessing
import sys
import time
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../projects_2d/mmdet2d_plugin/core/evalution")))
from eval_e2etlrv3 import e2etlr_acc, e2etlr_precision_recall_f1
from eval_e2etlr2d_v1 import *
sys.path.pop()

def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

def trt_inference(e2etrt_model, images):
    for index, input_images in enumerate(images):
        output = e2etrt_model(input_images)
    return [output['tlr2d_output']]

def onnx_inference(sess, images):
    for index, input_images in enumerate(images):
        input_image_name = sess.get_inputs()[0].name
        output = sess.run(None, {input_image_name: input_images})
    return output

def inference(model, images, mode):
    if 'trt' in mode:
        outputs = trt_inference(model, images)
    else:
        outputs = onnx_inference(model, images)
    return outputs

def nms_plain(boxes, threshold):
    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,2]
    y2 = boxes[:,3]
    scores = boxes[:,4]
    order = scores.argsort()[::-1]
    areas = (x2-x1+1)*(y2-y1+1)
    keep = []
    while order.size>0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i],x1[order[1:]] )
        yy1 = np.maximum(y1[i],y1[order[1:]] )
        xx2 = np.minimum(x2[i],x2[order[1:]] )
        yy2 = np.minimum(y2[i],y2[order[1:]] )
        w = np.maximum(0, xx2-xx1)
        h = np.maximum(0,yy2-yy1)
        overlaps = w*h
        ious = overlaps/(areas[i] + areas[order[1:]] - overlaps)
        inds = np.where(ious<threshold)[0]
        order = order[inds+1]
    return keep

def run_tlr2d_decode(args, tlr2d_outputs, scales, offsets):
    results = []
    flatten_cls_scores = tlr2d_outputs[..., :4]
    flatten_bboxes = tlr2d_outputs[..., 4:8]
    flatten_objectness = tlr2d_outputs[..., 8]
    flatten_shape_preds = tlr2d_outputs[...,9:33 ]
    flatten_color_preds = tlr2d_outputs[...,33:45 ]

    for imd_id in range(offsets.shape[0]):
        scale = scales[imd_id]
        offset = offsets[imd_id]
        single_cls_scores = flatten_cls_scores[imd_id]
        single_bboxes = flatten_bboxes[imd_id]
        # single_score_factor = np.expand_dims(flatten_objectness[imd_id], axis=1)
        single_score_factor = flatten_objectness[imd_id]
        single_shape_preds = flatten_shape_preds[imd_id]
        single_color_preds = flatten_color_preds[imd_id]

        ### 获取正样本点 ###
        single_cls_scores_label = np.argmax(single_cls_scores, axis = -1)
        single_cls_scores_max = np.max(single_cls_scores, axis = -1)
        valid_mask = (single_score_factor * single_cls_scores_max) >= args.tlr2dshreshold

        ### 通过正样本点获取对应预测值 ###
        bboxes = single_bboxes[valid_mask]
        scores = single_cls_scores_max[valid_mask] * single_score_factor[valid_mask]
        labels = single_cls_scores_label[valid_mask]
        shapes = single_shape_preds[valid_mask]
        colors = single_color_preds[valid_mask]

        tl_x = (bboxes[..., 0] - bboxes[..., 2] / 2)/scale[0] + offset[0]
        tl_y = (bboxes[..., 1] - bboxes[..., 3] / 2)/scale[1] + offset[1]
        br_x = (bboxes[..., 0] + bboxes[..., 2] / 2)/scale[0] + offset[0]
        br_y = (bboxes[..., 1] + bboxes[..., 3] / 2)/scale[1] + offset[1]
        decode_bboxes_temp = np.stack([tl_x,tl_y,br_x,br_y],axis=-1)
        decode_bboxes_nms = np.stack([tl_x,tl_y,br_x,br_y,scores],axis=-1)
        keep = nms_plain(decode_bboxes_nms, args.tlr2dnmssocres)

        bboxes_save = decode_bboxes_temp[keep]
        labels_save = labels[keep]
        scores_save = scores[keep]
        shape_saves = shapes[keep]
        color_saves = colors[keep]
        
        shape_object_list = []
        for object_index, shape_save in enumerate(shape_saves):
            shape_list = []
            grouped_shapes = [shape_save[i:i+8] for i in range(0, len(shape_save), 8)]
            for index, shape_value in enumerate(grouped_shapes):
                shape_label = np.argmax(shape_value, axis = -1)
                shape_scores_max = np.max(shape_value, axis = -1)
                if shape_scores_max > args.tlr2dsubclassshreshold:
                    shape_list.append([shape_label, shape_scores_max])
                else:
                    shape_list.append([-1, shape_scores_max])
            shape_object_list.append(shape_list)

        color_object_list = []
        for object_index, color_save in enumerate(color_saves):
            color_list = []
            grouped_colors = [color_save[i:i+4] for i in range(0, len(color_save), 4)]
            for index, color_value in enumerate(grouped_colors):
                color_label = np.argmax(color_value, axis = -1)
                color_scores_max = np.max(color_value, axis = -1)
                if color_scores_max > args.tlr2dsubclassshreshold:
                    color_list.append([color_label, color_scores_max])
                else:
                    color_list.append([-1, color_scores_max])
            color_object_list.append(color_list)

        results.append([bboxes_save, labels_save, scores_save, shape_object_list, color_object_list])
    return results

def run_draw_tlr2d(tlr2d_decode_results, keep_image_lists):
    drawed_images = []
    for index, tlr2d_decode_result in enumerate(tlr2d_decode_results):
        ojbect_num = 0
        show_min = 1300
        image = keep_image_lists[index]
        pred_bboxes = tlr2d_decode_result[0]
        pred_labels = tlr2d_decode_result[1]
        pred_scores = tlr2d_decode_result[2]
        pred_shapes = tlr2d_decode_result[3]
        pred_colors = tlr2d_decode_result[4]
        
        for i in range(len(pred_bboxes)):
            bbox = pred_bboxes[i]
            label = pred_labels[i]
            score = pred_scores[i]
            shapes = pred_shapes[i]
            colors = pred_colors[i]
            
            shape_names = [[vis_tlr2d_subclass_shape_names[int(shape_label[0])], shape_label[1]] for shape_label in shapes]
            color_names = [[vis_tlr2d_subclass_color_names[int(color_label[0])], color_label[1]] for color_label in colors]

            shape_key_value_pairs_str = ", ".join([f"' {index}:{item[0]},{item[1]:.3f}" for index, item in enumerate(shape_names)])
            color_key_value_pairs_str = ", ".join([f"' {index}:{item[0]},{item[1]:.3f}" for index, item in enumerate(color_names)])

            label_name = vis_tlr2d_mutilclass_type_names[int(label)]
            x_min,y_min,x_max,y_max = map(int,bbox)
            ojbect_num += 1
            if label_name == "Vehicle":
                label_info =  str(ojbect_num) + " : "+ "class_pred : " + label_name + " : "+ str(score) + "   " + "shape_pred : " + shape_key_value_pairs_str + "   " + "color_pred : " + color_key_value_pairs_str
            else:
                label_info =  str(ojbect_num) + " : "+ "class_pred : " + label_name + " : "+ str(score)

            if i == 0:
                cv2.rectangle(image, (100, 1300), (3840, 2100), (0, 0, 0), cv2.FILLED)
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), demo_color_map_tlr['tlr_bbox'], thickness=1)
            cv2.putText(image, str(ojbect_num), (x_min+1, y_min+1), cv2.FONT_HERSHEY_SIMPLEX, 2, demo_color_map_tlr['tlr_bbox'], 3)
            cv2.putText(image, label_info, (100, show_min+70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            show_min += 70

        drawed_images.append(image)
    return drawed_images

def run_tlr_2d(args):
    ### build model inference ###
    if 'trt' in args.inference_mode:
        tlr_model = TrtExecutorTlr2dMutilClass(args.trt_path)
    else:
        providers =  ['CUDAExecutionProvider']
        tlr_model = onnxruntime.InferenceSession(args.onnx_path, providers=providers)

    ### prapre data ###
    def collate_fn(batch):  
        # 将 batch 中的每个样本分别提取出来
        process_images, ori_images, scales, offsets, Tlr2d_annotations, image_paths = zip(*batch)
        process_images = torch.stack(process_images, dim=0)
        ori_images = torch.stack(ori_images, dim=0)
        scales = torch.stack(scales, dim=0)
        offsets = torch.stack(offsets, dim=0)
        return process_images, ori_images, scales, offsets, list(Tlr2d_annotations), list(image_paths)
    
    ### load data json ###
    tlr2d_json_dataset = Tlr2dDatasetMutilClass(args, 2)
    tlr2d_data_loader = DataLoader(tlr2d_json_dataset, batch_size=2, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    
    ### inference model and vis images ###
    label_results = []
    eval_results = []
    for datas in tqdm(tlr2d_data_loader, total=len(tlr2d_data_loader)):
        imgs, ori_imgs, scales, offsets, ann_infos, image_paths = datas

        image_file_name_list = []
        for index, image_path in enumerate(image_paths):
            image_file_name_list.append(os.path.basename(image_path))

        imgs = imgs.numpy()
        ### onnx inference and output decode ###
        results = inference(tlr_model, [imgs], args.inference_mode)

        tlr2d_pred_result = results[0]
        tlr2d_decode_results = run_tlr2d_decode(args, tlr2d_pred_result, scales, offsets)

        if args.save_vis_image[1]:
            ori_imgs = ori_imgs.cpu().detach().numpy()
            draw_imges = run_draw_tlr2d(tlr2d_decode_results, ori_imgs)
            for index, image_path in enumerate(image_paths):
                image_file_name = os.path.basename(image_path)
                # print(image_file_name)
                if 'camera-71' in image_path:
                    crop_regions = args.crop_regions[0]
                else:
                    crop_regions = args.crop_regions[1]
                cv2.rectangle(draw_imges[index], (crop_regions[2], crop_regions[0]), (crop_regions[3], crop_regions[1]), demo_color_map_tlr['tlr_bbox'], thickness=3)
                cv2.imwrite(os.path.join(args.save_tlr2d_path, f"{image_file_name}"), draw_imges[index])

        ### convert tlr2d reformat ###
        for tlr2d_result in tlr2d_decode_results:
            tlr2d_bboxes = tlr2d_result[0]
            tlr2d_labeles = tlr2d_result[1]
            tlr2d_scores = tlr2d_result[2]
            tlr2d_shapes = tlr2d_result[3]
            tlr2d_shapes = np.array(tlr2d_shapes).reshape(-1,6)
            tlr2d_colores = tlr2d_result[4]
            tlr2d_colores = np.array(tlr2d_colores).reshape(-1,6)

            if tlr2d_bboxes.shape[0] == 0:
                eval_result = [np.zeros((0, 17), dtype=np.float32) for i in range(4)]
            else:
                tlr2d_det = np.concatenate((tlr2d_bboxes, tlr2d_scores[:, np.newaxis], tlr2d_shapes, tlr2d_colores), axis=1)
                eval_result = [tlr2d_det[tlr2d_labeles == i, :] for i in range(4)]
            eval_results.extend([eval_result])
        
        for ann_info in ann_infos:
            label_results.append(ann_info)
    
    savedStdout = sys.stdout  # 保存标准输出流
    json_save_path = os.path.join(args.save_path, args.inference_mode + '_tlr2d_evalution.json')
    f = open(json_save_path, "w")
    sys.stdout=f    
    mean_aps, map_eval_results = eval_map_e2etlr2d_v1(eval_results, label_results, scale_ranges=args.scale_ranges, iou_thr=args.iou_thr, dataset=vis_tlr2d_mutilclass_type_names, logger=None ,save_path=None)
    _ = eval_Tlr2d_Hozon_Attr(eval_results, label_results, map_eval_results, scale_ranges=args.scale_ranges, dataset=vis_tlr2d_mutilclass_type_names, logger=None ,save_path=None)
    sys.stdout = savedStdout  # 恢复标准输出流

def run(args):
    ### run e2etlr ###
    run_tlr_2d(args)

if __name__ == "__main__":
    ### make args ###
    args = parse_args()

    ### set input data info ###
    args.tlr2d_data_root = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/tlr2d_data'
    # args.tlr2d_data_json_name = 'val_tlr2d_balance_base_data_int8quant.json'
    args.tlr2d_data_json_name = 'val_tlr2d_balance_5.10.json'
    # args.tlr2d_data_json_name = 'val_tlr2d_balance_5.10_small.json' # model_data_distribution_small
    args.tlr2d_data_json_path = os.path.join(args.tlr2d_data_root, args.tlr2d_data_json_name)

    args.onnx_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr2d_mutilclass_5.15_v1/simplifytlr2d_mutil_class_480_1440.onnx'
    args.trt_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr2d_mutilclass_5.15_v1/simplifytlr2d_mutil_class_480_1440.trt'

    ### set data process info ###
    args.crop_regions = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    args.resize_region = [1440, 480]
    args.mean = np.array([134, 135, 141])
    args.std = np.array([51, 45, 52])
    args.scale_factor = [(args.resize_region[0] / (args.crop_regions[0][3] - args.crop_regions[0][2]),
                        args.resize_region[1] / (args.crop_regions[0][1] - args.crop_regions[0][0]), 
                        args.resize_region[0] / (args.crop_regions[0][3] - args.crop_regions[0][2]), 
                        args.resize_region[1] / (args.crop_regions[0][1] - args.crop_regions[0][0])),
                        (args.resize_region[0] / (args.crop_regions[1][3] - args.crop_regions[1][2]), 
                        args.resize_region[1] / (args.crop_regions[1][1] - args.crop_regions[1][0]),
                        args.resize_region[0] / (args.crop_regions[1][3] - args.crop_regions[1][2]), 
                        args.resize_region[1] / (args.crop_regions[1][1] - args.crop_regions[1][0]),
                        )] # 71(x,y,x,y),73(x,y,x,y)
    args.crop_offset = [[args.crop_regions[0][2], args.crop_regions[0][0], args.crop_regions[0][2], args.crop_regions[0][0]], 
            [args.crop_regions[1][2], args.crop_regions[1][0], args.crop_regions[1][2], args.crop_regions[1][0]]] # x1 y1 x1 y1

    ### set onnx model info ### 
    args.tlr2dshreshold = 0.45
    args.tlr2dnmssocres = 0.65
    args.tlr2dsubclassshreshold = 0.45
    args.iou_thr = 0.7 # eval iou
    args.scale_ranges = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1240), (0, 1240)]
    args.num_workers = 10
    args.step_num = 1
    args.device = 'cuda'

    ### set output info ###
    args.inference_mode = 'trt_mode'
    # args.inference_mode = 'onnx_mode'
    if 'trt' in args.inference_mode:
        args.model_base_name = os.path.basename(args.trt_path).split('.')[0]
    else:
        args.model_base_name = os.path.basename(args.onnx_path).split('.')[0]

    args.save_root_path = "/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/evalution_file/"
    args.save_path = os.path.join(args.save_root_path, 'tlr2d_mutilclass_5.15_v1_test_' + args.inference_mode + '_' + args.model_base_name)
    os.makedirs(args.save_path, exist_ok=True)

    args.save_vis_image = [False, False] # e2e tlr2d
    args.save_tlr2d_path = os.path.join(args.save_path, 'tlr2d_vis_results')

    if args.save_vis_image[1]:
        os.makedirs(args.save_tlr2d_path, exist_ok=True)

    ### run  process ###
    run(args)


