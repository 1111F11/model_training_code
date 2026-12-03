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
from eval_e2etlrv5 import e2etlr_acc, e2etlr_precision_recall_f1
from eval_e2etlr2d_v1 import *
sys.path.pop()

def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

def trt_inference(e2etrt_model, query, pre_query, images):
    for index, input_images in enumerate(images):
        output = e2etrt_model(input_images, pre_query, query)
        pre_query = output['e2etlr_hidden_output']
    return [output['tlr2d_output'], output['e2etlr_output'], output['e2etlr_hidden_output']]

def onnx_inference(sess, query, pre_query, images):
    for index, input_images in enumerate(images):
        input_image_name = sess.get_inputs()[0].name
        input_pre_query_name = sess.get_inputs()[1].name
        input_query_name = sess.get_inputs()[2].name
        output  = sess.run(None, {input_image_name: input_images, input_pre_query_name: pre_query, input_query_name: query})
        pre_query = output[-1]
    return output  # 0:tlr2d, 1: e2etlr, 2:pre_query

def inference(model, query, pre_query, images, mode):
    if 'trt' in mode:
        outputs = trt_inference(model, query, pre_query, images)
    else:
        outputs = onnx_inference(model, query, pre_query, images)
    return outputs

def e2e_decode(outputs, args, seqlabels, result, vim_images, seqimgsname):
    e2e_outputs = outputs[1]
    broadcategory_output = e2e_outputs[0][:2] # unempty, empty
    turn_around_output = e2e_outputs[0][2:6] # green, yellow, red, ta_empty(无掉头灯) 
    left_output = e2e_outputs[0][6:10] # green, yellow, red, lf_empty(无左转灯)
    straight_output = e2e_outputs[0][10:14] # green, yellow, red, st_empty(无直行灯)
    right_output = e2e_outputs[0][14:19] # green, yellow, red, ri_inside_empty(路口无右转灯), ri_inside_empty(非路口无右转灯)

    bc_pred_labels = np.argmax(broadcategory_output, axis = -1)
    ta_pred_labels = np.argmax(turn_around_output, axis = -1)
    lf_pred_labels = np.argmax(left_output, axis = -1)
    st_pred_labels = np.argmax(straight_output, axis = -1)
    ri_pred_labels = np.argmax(right_output, axis = -1)

    bc_pred_name = broadcategory_num2name[bc_pred_labels.item()]
    ta_pred_name = turn_around_num2name[ta_pred_labels.item()]
    lf_pred_name = left_num2name[lf_pred_labels.item()]
    st_pred_name = straight_num2name[st_pred_labels.item()]
    ri_pred_name = right_num2name[ri_pred_labels.item()]

    right_score = np.max(right_output, axis = -1)
    if right_score < args.e2etlrshreshold:
        ri_pred_name = 'ri_inside_empty'

    straight_score = np.max(straight_output, axis = -1)
    if straight_score < args.e2etlrshreshold:
        st_pred_name = 'st_empty'

    left_score = np.max(left_output, axis = -1)
    if left_score < args.e2etlrshreshold:
        lf_pred_name = 'lf_empty'
    
    turn_around_score = np.max(turn_around_output, axis = -1)
    if turn_around_score < args.e2etlrshreshold:
        ta_pred_name = 'ta_empty'

    bc_label = broadcategory_num2name[int(seqlabels[0])]
    ta_label = turn_around_num2name[int(seqlabels[1])]
    lf_label = left_num2name[int(seqlabels[2])]
    st_label = straight_num2name[int(seqlabels[3])]
    ri_label = right_num2name[int(seqlabels[4])]

    result['broadcategory_info'] = dict()
    result['broadcategory_info']['broadcategory_pred_name'] = bc_pred_name
    result['broadcategory_info']['broadcategory_label'] = bc_label
    result['turn_around_info'] = dict()
    result['turn_around_info']['turn_around_pred_name'] = ta_pred_name
    result['turn_around_info']['turn_around_label'] = ta_label
    result['left_info'] = dict()
    result['left_info']['left_pred_name'] = lf_pred_name
    result['left_info']['left_label'] =  lf_label
    result['straight_info'] = dict()
    result['straight_info']['straight_pred_name'] = st_pred_name
    result['straight_info']['straight_label'] = st_label
    result['right_info'] = dict()
    result['right_info']['right_pred_name'] = ri_pred_name
    result['right_info']['right_label'] = ri_label

    if args.save_vis_image[0]:
        front_img = vim_images[0]
        fishfront_img = vim_images[1]

        front_crop_regions = args.crop_regions[0]
        cv2.rectangle(front_img, (front_crop_regions[2], front_crop_regions[0]), (front_crop_regions[3], front_crop_regions[1]), demo_color_map_tlr['tlr_bbox'], thickness=3)
        fishfront_crop_regions = args.crop_regions[1]
        cv2.rectangle(fishfront_img, (fishfront_crop_regions[2], fishfront_crop_regions[0]), (fishfront_crop_regions[3], fishfront_crop_regions[1]), demo_color_map_tlr['tlr_bbox'], thickness=3)

        save_image = cv2.hconcat([front_img, fishfront_img])

        img_txt_infos = []
        text_info = 'Have or not light: '+ str("{:.4f}".format(broadcategory_output[0].item())) + " , " +  str("{:.4f}".format(broadcategory_output[1].item()))   + "  " + \
                    bc_pred_name + " , label " +bc_label
        img_txt_infos.append(text_info)
        text_info = 'turn around: '+ str("{:.4f}".format(turn_around_output[0].item())) + " , " +  str("{:.4f}".format(turn_around_output[1].item()))   + "  " + \
                        str("{:.4f}".format(turn_around_output[2].item())) + " , " +  str("{:.4f}".format(turn_around_output[3].item())) + " , " + ta_pred_name + " , label " + ta_label
        img_txt_infos.append(text_info)
        text_info = 'left: '+ str("{:.4f}".format(left_output[0].item())) + " , " +  str("{:.4f}".format(left_output[1].item()))   + "  " + \
                        str("{:.4f}".format(left_output[2].item())) + " , " + str("{:.4f}".format(left_output[3].item())) + " , " + lf_pred_name + " , label " + lf_label
        img_txt_infos.append(text_info)
        text_info = 'straight: '+ str("{:.4f}".format(straight_output[0].item())) + " , " +  str("{:.4f}".format(straight_output[1].item()))   + "  " + \
                        str("{:.4f}".format(straight_output[2].item())) + " , " + str("{:.4f}".format(straight_output[3].item())) + " , " + st_pred_name + " , label " + st_label
        img_txt_infos.append(text_info)
        text_info = 'right: '+ str("{:.4f}".format(right_output[0].item())) + " , " +  str("{:.4f}".format(right_output[1].item()))   + "  " + \
                        str("{:.4f}".format(right_output[2].item())) + " , " +  str("{:.4f}".format(right_output[3].item())) + " , " + \
                        str("{:.4f}".format(right_output[4].item())) + " , " + ri_pred_name + " , label " + ri_label
        img_txt_infos.append(text_info)

        cv2.putText(save_image, img_txt_infos[0], (200,1800), cv2.FONT_HERSHEY_SIMPLEX, 2,  (0, 0, 255), 2)
        cv2.putText(save_image, img_txt_infos[1], (200,2000), cv2.FONT_HERSHEY_SIMPLEX, 2,  (0, 255, 0), 2)
        cv2.putText(save_image, img_txt_infos[2], (4000,1600), cv2.FONT_HERSHEY_SIMPLEX, 2,  (255, 0, 0), 2)
        cv2.putText(save_image, img_txt_infos[3], (4000,1800), cv2.FONT_HERSHEY_SIMPLEX, 2,  (255, 255, 0), 2)
        cv2.putText(save_image, img_txt_infos[4], (4000,2000), cv2.FONT_HERSHEY_SIMPLEX, 2,  (255, 255, 0), 2)
        image_save_path = os.path.join(args.save_e2e_img_path, seqimgsname[0])
        cv2.imwrite(image_save_path, save_image)     

    return result

def save_json_batch(result_jsons, save_path, batch_size=10):
    # 确保目标目录存在
    os.makedirs(save_path, exist_ok=True)

    # 计算需要创建的文件数量
    num_batches = (len(result_jsons) + batch_size - 1) // batch_size
    
    for i in range(num_batches):
        # 确定每个批次的起始和结束索引
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(result_jsons))
        
        # 获取当前批次的数据
        batch_data = result_jsons[start_idx:end_idx]
        
        # 定义当前批次文件的文件名
        batch_file_path = os.path.join(save_path, f'batch_{i + 1}_e2e_json_result.json')
        
        # 将当前批次的数据保存到JSON文件中
        with open(batch_file_path, 'w') as json_file:
            json.dump(batch_data, json_file, indent=4)

def run_tlr_e2e(args):
    ### build model inference ###
    if 'trt' in args.inference_mode:
        tlr_model = TRTExecutorv1(args.trt_path)
    else:
        providers =  ['CUDAExecutionProvider']
        tlr_model = onnxruntime.InferenceSession(args.onnx_path, providers=providers)

    ### build e2etlr data ###
    def collate_fn(batch):  
        # 将 batch 中的每个样本分别提取出来
        keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname, label_range, label_path, sence_info = zip(*batch)
        model_input = np.concatenate(keep_model_input_lists)
        image_input = np.concatenate(keep_image_lists)[0]

        return model_input, image_input, seqlabels, seqimgsname, label_range, label_path, sence_info

    e2etlrdataset = E2etlrDatasetv2(args)
    e2etlr_data_loader = DataLoader(e2etlrdataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    query_weight = np.fromfile(args.query_weight_path, dtype=np.float32).reshape(1,2,256)
    pre_query = query_weight.copy()
    pre_seconds = False
    
    result_jsons = []
    continuous_results = []
    current_index = 1
    for index, data_info in tqdm(enumerate(e2etlr_data_loader), total=len(e2etlr_data_loader)):
        keep_model_inputs, keep_image_lists, seqlabels, seqimgsname, label_range, label_path, sence_info = data_info

        label_range = np.array(label_range[0])
        continuous_flag = sence_info[0]['continuous_flag']
        
        if not continuous_flag:
            pre_query = query_weight.copy()
            current_index = 1
            if len(continuous_results) != 0:
                result_jsons.append(continuous_results)
            continuous_results = []
            temp_result = None

        ### trt model inferenc ###
        outputs = inference(tlr_model, query_weight.copy(), pre_query, keep_model_inputs, args.inference_mode)

        ### e2etlr decode ###
        result = dict()
        result['label_path'] = label_path[0]
        result['label_range'] = label_range.tolist()
        result['sence_info'] = sence_info
        result['temporal_frame_index'] = None
        if current_index == args.start_query_num:
            pre_query = outputs[-1]
            temp_result = e2e_decode(outputs, args, seqlabels[0], result, keep_image_lists, seqimgsname)
            temp_result['temporal_frame_index'] = 'start_frame'
            continuous_results.append(temp_result) 
        elif (current_index - args.start_query_num) % args.interval_query_num == 0:
            pre_query = outputs[-1]
            temp_result = e2e_decode(outputs, args, seqlabels[0], result, keep_image_lists, seqimgsname)
            temp_result['temporal_frame_index'] = 'interval_frame'
            continuous_results.append(temp_result)
        elif current_index % args.reset_query_num == 0:
            pre_query = query_weight.copy()
            temp_new_result = temp_result.copy()
            temp_new_result['label_path'] = result['label_path']
            temp_new_result['label_range'] = result['label_range']
            temp_new_result['sence_info'] = result['sence_info']
            temp_new_result['temporal_frame_index'] = 'reset_frame'
            continuous_results.append(temp_new_result)
            current_index = 0
            temp_result = None
        else:
            pre_query = outputs[-1]
            ### 初始的帧 ###
            if not temp_result:
                result['temporal_frame_index'] = None
                continuous_results.append(result.copy())
            else:
                ### 跳跃帧 ###
                temp_new_result = temp_result.copy()
                temp_new_result['label_path'] = result['label_path']
                temp_new_result['label_range'] = result['label_range']
                temp_new_result['sence_info'] = result['sence_info']
                temp_new_result['temporal_frame_index'] = 'repeat_frame'
                continuous_results.append(temp_new_result)
        current_index += 1

    result_jsons.append(continuous_results)
    if args.save_e2e_json:
        save_json_batch(result_jsons, args.save_e2e_json_path, 10)

        eval_jsons = []
        for result_json in result_jsons:
            eval_jsons.extend(result_json)

        savedStdout = sys.stdout  #保存标准输出流
        json_save_path = os.path.join(args.save_path, args.inference_mode + '_e2etlr_evalution.json')
        f = open(json_save_path, "a+")
        sys.stdout=f
        e2etlr_acc(eval_jsons, args)
        e2etlr_precision_recall_f1(eval_jsons, args)
        sys.stdout = savedStdout  #恢复标准输出流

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
    flatten_cls_scores = tlr2d_outputs[..., :4] # ['Vehicle', 'Non_vehicle', 'Pedestrian', 'Unknown']
    flatten_bboxes = tlr2d_outputs[..., 4:8] # bbox
    flatten_objectness = tlr2d_outputs[..., 8] # objectness
    # shape ['Turn_right', 'Straight', 'Turn_left', 'Circle', 'Turn_around', 'Allow_through', 'Non_passage', "empty"] * 3
    flatten_shape_preds = tlr2d_outputs[...,9:33]  
    flatten_color_preds = tlr2d_outputs[...,33:45] # color ['Red', 'Yellow', 'Green', 'empty'] * 3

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
                    shape_list.append([-1, shape_scores_max]) # 小于阈值的认为是-1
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
                    color_list.append([-1, color_scores_max])  # 小于阈值的认为是-1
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
        tlr_model = TRTExecutorv1(args.trt_path)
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
    query_weight = np.fromfile(args.query_weight_path, dtype=np.float32).reshape(1,2,256)
    pre_query = query_weight.copy()

    ### inference model and vis images ###
    label_results = []
    eval_results = []
    for datas in tqdm(tlr2d_data_loader, total=len(tlr2d_data_loader)):
        imgs, ori_imgs, scales, offsets, ann_infos, image_paths = datas
        # if os.path.basename(image_path) != '1704121176.540000000.jpg':
        #     continue

        image_file_name_list = []
        for index, image_path in enumerate(image_paths):
            image_file_name_list.append(os.path.basename(image_path))
        imgs = imgs.numpy()

        ### onnx inference and output decode ###
        outputs = inference(tlr_model, query_weight.copy(), pre_query, [imgs], args.inference_mode)

        tlr2d_pred_result = outputs[0]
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
                cv2.imwrite(os.path.join(args.save_tlr2d_img_path, f"{image_file_name}"), draw_imges[index])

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

    if args.save_tlr2d_json:
        savedStdout = sys.stdout  # 保存标准输出流
        json_save_path = os.path.join(args.save_path, args.inference_mode + '_tlr2d_evalution.json')
        f = open(json_save_path, "w")
        sys.stdout=f    
        mean_aps, map_eval_results = eval_map_e2etlr2d_v1(eval_results, label_results, scale_ranges=args.scale_ranges, iou_thr=args.iou_thr, dataset=vis_tlr2d_mutilclass_type_names, logger=None ,save_path=None)
        _ = eval_Tlr2d_Hozon_Attr(eval_results, label_results, map_eval_results, scale_ranges=args.scale_ranges, dataset=vis_tlr2d_mutilclass_type_names, logger=None ,save_path=None)
        sys.stdout = savedStdout  # 恢复标准输出流

def run(args):
    ### run e2etlr ###
    run_tlr_e2e(args)
    run_tlr_2d(args)

if __name__ == "__main__":
    ### make args ###
    args = parse_args()

    ### set input data info ###
    args.e2e_data_root = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/data/Hozon_Dataset'
    # args.e2e_data_json_name = 'label_data_tlr_orin/eval_test.json'
    # args.e2e_data_json_name = 'label_data_tlr_orin/special_right_combine_9.4_mdc&orin&case&special_5.23.json'
    # args.e2e_data_json_name = 'label_data_tlr_orin/special_right_combine_mdc&orin&case&special_5.23.json'
    # args.e2e_data_json_name = 'label_data_tlr_orin_night/0523_0524_0527_0528_night.json'
    # args.e2e_data_json_name = 'label_data_tlr_orin_night/0531_0605_0607_0612_0613_0614_0617_0618_0619_0621_0624_0625_0626_0627_0628_0701_0702_0704_night.json'
    args.e2e_data_json_name = 'label_data_tlr_orin/combine_9.4_mdc&orin&case&special_5.23.json'

    # args.e2e_data_json_format = 'simple_json_format'
    args.e2e_data_json_format = 'complex_json_format'
    # args.e2e_data_json_name = 'label_data_tlr_orin/speical_data_json/special_ignore_combine_mdc&orin&case&special_5.23_eval.json'
    # args.e2e_data_json_name = 'label_data_tlr_orin/speical_data_json/special_ignore_combine_mdc&orin&case&special_5.23_eval.json'
    args.e2e_data_json_path = os.path.join(args.e2e_data_root, args.e2e_data_json_name)

    args.tlr2d_data_root = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/data/Hozon_Dataset/tlr2d_data'
    # args.tlr2d_data_json_name = 'val_tlr2d_balance_base_data_int8quant.json'
    # args.tlr2d_data_json_name = 'val_tlr2d_0506special_add_0507_0429.json'
    args.tlr2d_data_json_name = 'val_tlr2d_0429_0508_add_0514_0525_night.json'
    # args.tlr2d_data_json_name = 'val_tlr2d_balance_5.10_small.json'
    args.tlr2d_data_json_path = os.path.join(args.tlr2d_data_root, args.tlr2d_data_json_name)

    args.onnx_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_7.12/simplifytlrsequence.onnx'
    # args.trt_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/model_inference_result/tlr_sequence_base_remove_layernormal_location/simplifytlrsequence.trt'
    args.trt_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_7.12/simplifytlrsequence.trt'
    args.query_weight_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_7.12/query.bin'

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
    args.extract_frame_model = ['interval_continuous_frame_extraction', 1, True] 
    args.distance_ranges = np.array([(-2,0),(0,60),(60,80),(80,120),(120,140),(140,160),(160,250),(250,1998)])

    ### set onnx model info ### 
    args.tlr2dshreshold = 0.45
    args.tlr2dnmssocres = 0.65
    args.tlr2dsubclassshreshold = 0.45
    args.e2etlrshreshold = 0.45
    args.iou_thr = 0.7
    args.scale_ranges = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1240), (0, 1240)]
    args.num_workers = 20
    args.step_num = 1
    args.reset_query_num = 12 # 第10帧重置
    args.start_query_num = 3 # 第3帧开始输出
    args.interval_query_num = 1 # 间隔3帧输出

    ### set output info ###
    # args.inference_mode = 'trt_mode'
    args.inference_mode = 'onnx_mode'
    if 'trt' in args.inference_mode:
        args.model_base_name = os.path.basename(args.trt_path).split('.')[0]
    else:
        args.model_base_name = os.path.basename(args.onnx_path).split('.')[0]

    args.save_root_path = "/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/model_inference_result/evalution_file/"
    args.save_path = os.path.join(args.save_root_path, 'tlr_sequence_e2emutilclass_7.12_night' + args.inference_mode + '_' + args.model_base_name)
    os.makedirs(args.save_path, exist_ok=True)

    args.save_output_name = ['tlr2d_output', 'e2etlr_output', 'e2etlr_hidden_output']    
    args.save_vis_image = [False, False] # e2e tlr2d

    args.save_tlr2d_json = True # tlr2d json
    args.save_tlr2d_img_path = os.path.join(args.save_path, 'tlr2d_vis_img_results')
    if args.save_vis_image[1]:
        os.makedirs(args.save_tlr2d_img_path, exist_ok=True)

    args.save_e2e_json = True # e2e json
    args.save_e2e_json_path = os.path.join(args.save_path, 'e2e_json_results')
    args.save_e2e_img_path = os.path.join(args.save_path, 'e2e_vis_img_results')
    if args.save_vis_image[0]:
        os.makedirs(args.save_e2e_img_path, exist_ok=True)
    if args.save_e2e_json:
        os.makedirs(args.save_e2e_json_path, exist_ok=True)

    ### run  process ###
    run(args)


