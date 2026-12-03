import os
import cv2
import numpy as np
import json
import onnxruntime
from tqdm import tqdm
from tlr_map import *
from tlr_tools_utils import *
from argparse import ArgumentParser
import sys
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../projects_2d/mmdet2d_plugin/core/evalution")))
from eval_e2etlrv1 import e2etlr_acc, e2etlr_precision_recall_f1
from eval_e2etlr2d import *
sys.path.pop()

def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

def dump(feature, save_name):
    np.save(save_name+'.npy', feature)
    np.save(save_name+'.npy', feature)
    feature.tofile(save_name+'.bin')

def dumps(pre_query, query, input_images, e2etlr_hidden_output, e2etlr_output, temporal_output, cross_output, cross_mlp_output, args, save_bin_name, index):
    save_path_pre_query = os.path.join(args.save_path, save_bin_name + 'pre_query_' + index)
    save_path_query = os.path.join(args.save_path, save_bin_name + 'query_' + index)
    save_path_input_images = os.path.join(args.save_path, save_bin_name + 'input_images_' + index )
    save_path_hidden_output = os.path.join(args.save_path, save_bin_name + 'hidden_output_' + index)
    save_path_e2etlr_output = os.path.join(args.save_path, save_bin_name + 'e2etlr_output_' + index)

    save_path_temporal_output = os.path.join(args.save_path, save_bin_name + 'temporal_output_' + index )
    save_path_cross_output = os.path.join(args.save_path, save_bin_name + 'cross_output_' + index)
    save_path_cross_mlp_output = os.path.join(args.save_path, save_bin_name + 'cross_mlp_output_' + index)

    dump(pre_query, save_path_pre_query)
    dump(query, save_path_query)
    dump(input_images, save_path_input_images)
    dump(e2etlr_hidden_output, save_path_hidden_output)
    dump(e2etlr_output, save_path_e2etlr_output)

    dump(temporal_output, save_path_temporal_output)
    dump(cross_output, save_path_cross_output)
    dump(cross_mlp_output, save_path_cross_mlp_output)


def trt_inference(e2etrt_model, query, images, args, save_bin_name):
    pre_query = None
    for index, input_images in enumerate(images):
        if index == 0:
            pre_query = query.copy()
            output = e2etrt_model(input_images, pre_query, query)
            dumps(pre_query, query, input_images, output['e2etlr_hidden_output'], output['e2etlr_output'], output['temporal_output'], output['cross_output'], output['cross_mlp_output'], args, save_bin_name, str(index))
            pre_query = output['e2etlr_hidden_output']
        else:
            output = e2etrt_model(input_images, pre_query, query)
            dumps(pre_query, query, input_images, output['e2etlr_hidden_output'], output['e2etlr_output'], output['temporal_output'], output['cross_output'], output['cross_mlp_output'],args, save_bin_name, str(index))
            pre_query = output['e2etlr_hidden_output']
    return [output['tlr2d_output'], output['e2etlr_output'], output['e2etlr_hidden_output']]

def onnx_inference(sess, query, images, args, save_bin_name):
    pre_query = None
    for index, input_images in enumerate(images):
        if index == 0:
            pre_query = query
            input_image_name = sess.get_inputs()[0].name
            input_pre_query_name = sess.get_inputs()[1].name
            input_query_name = sess.get_inputs()[2].name
            output  = sess.run(None, {input_image_name: input_images, input_pre_query_name: pre_query, input_query_name: query})
            dumps(pre_query, query, input_images, output[2], output[1], output[3], output[4], output[5], args, save_bin_name, str(index))
            pre_query = output[2]
        else:
            input_image_name = sess.get_inputs()[0].name
            input_pre_query_name = sess.get_inputs()[1].name
            input_query_name = sess.get_inputs()[2].name
            output  = sess.run(None, {input_image_name: input_images, input_pre_query_name: pre_query, input_query_name: query})
            dumps(pre_query, query, input_images, output[2], output[1], output[3], output[4], output[5], args, save_bin_name, str(index))
            pre_query = output[2]
    return output  # 0:tlr2d, 1: e2etlr, 2:pre_query

def inference(model, query, images, args, save_bin_name):
    if 'trt' in args.inference_mode:
        outputs = trt_inference(model, query, images, args, save_bin_name)
    else:
        outputs = onnx_inference(model, query, images, args, save_bin_name)
    return outputs

def run_tlr_e2e(args):
    ### build model inference ###
    if 'trt' in args.inference_mode:
        tlr_model = TRTExecutorv1(args.trt_path)
    else:
        providers =  ['CUDAExecutionProvider']
        tlr_model = onnxruntime.InferenceSession(args.onnx_path, providers=providers)

    ### build e2etlr data ###
    e2etlrdataset = E2etlrDataset(args)
    e2etlr_data_loader = DataLoader(e2etlrdataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    query_weight = np.fromfile(args.query_weight_path, dtype=np.float32).reshape(1,2,256)
    
    result_jsons = []
    for index, data_info in tqdm(enumerate(e2etlr_data_loader), total=len(e2etlr_data_loader)):
        if index % args.step_num !=0:
            continue

        result = dict()
        keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname = data_info
        keep_model_inputs = torch.cat(keep_model_input_lists, dim=0)
        keep_model_inputs = keep_model_inputs.numpy()
  
        ### trt model inferenc ###
        outputs = inference(tlr_model, query_weight.copy(), keep_model_inputs, args, seqimgsname[0])

        ### e2etlr decode ###
        e2e_outputs = outputs[1]
        broadcategory_output = e2e_outputs[0][:2]
        turn_around_output = e2e_outputs[0][2:5]
        left_output = e2e_outputs[0][5:8]
        straight_output = e2e_outputs[0][8:11]
        right_output = e2e_outputs[0][11:]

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
        if right_score < args.e2etlrrightshreshold:
            ri_pred_name = 'ignore'

        bc_label = broadcategory_num2name[int(seqlabels[0])]
        ta_label = turn_around_num2name[int(seqlabels[1])]
        lf_label = left_num2name[int(seqlabels[2])]
        st_label = straight_num2name[int(seqlabels[3])]
        ri_label = right_num2name[int(seqlabels[4])]

        result['seqimgsname'] = seqimgsname[0]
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
        result_jsons.append(result)

    savedStdout = sys.stdout  #保存标准输出流
    eval_json_save_path = os.path.join(args.save_path, args.inference_mode + '_e2etlr_evalution.json')
    f = open(eval_json_save_path, "w")
    sys.stdout=f
    e2etlr_acc(result_jsons)
    e2etlr_precision_recall_f1(result_jsons)
    sys.stdout = savedStdout  #恢复标准输出流
    
    compare_json_save_path = os.path.join(args.save_path, args.inference_mode + '_e2etlr_compare.json')
    with open(compare_json_save_path, 'a+') as f:
        json.dump(result_jsons, f, indent=4)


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

def run_tlr2d_decode(tlr2d_outputs, scales, offsets):
    results = []
    for imd_id in range(tlr2d_outputs.shape[0]):
        scale = scales[imd_id]
        offset = offsets[imd_id]
        tlr2d_output = tlr2d_outputs[imd_id]
        Tlr_cls_preds = tlr2d_output[:,:21]
        Tlr_bbox_preds = tlr2d_output[:,21:25]
        Tlr_object_preds = tlr2d_output[:,25]
        Tlr_shape_preds = tlr2d_output[:,26:33]
        Tlr_color_preds = tlr2d_output[:,33:]
        shape_labels = np.argmax(Tlr_shape_preds, axis = -1)
        shape_max_scores = np.max(Tlr_shape_preds, axis = -1)
        color_labels = np.argmax(Tlr_color_preds, axis = -1)
        color_max_scores = np.max(Tlr_color_preds, axis = -1)
        valid_mask = (Tlr_object_preds * shape_max_scores * color_max_scores) >= args.tlr2dshreshold
        Tlr_valid_bboxes = Tlr_bbox_preds[valid_mask]
        Tlr_valid_shape = shape_labels[valid_mask]
        Tlr_valid_shape_scores = shape_max_scores[valid_mask]
        Tlr_valid_color = color_labels[valid_mask]
        Tlr_valid_color_scores = color_max_scores[valid_mask]
        single_labels = Tlr_valid_shape + Tlr_valid_color * 7
        single_scores =  (Tlr_object_preds * shape_max_scores * color_max_scores)[valid_mask]
        tl_x = (Tlr_valid_bboxes[..., 0] - Tlr_valid_bboxes[..., 2] / 2)/scale[0] + offset[0]
        tl_y = (Tlr_valid_bboxes[..., 1] - Tlr_valid_bboxes[..., 3] / 2)/scale[1] + offset[1]
        br_x = (Tlr_valid_bboxes[..., 0] + Tlr_valid_bboxes[..., 2] / 2)/scale[0] + offset[0]
        br_y = (Tlr_valid_bboxes[..., 1] + Tlr_valid_bboxes[..., 3] / 2)/scale[1] + offset[1]
        decode_bboxes_save = np.stack([tl_x,tl_y,br_x,br_y],axis=-1)
        decode_bboxes = np.stack([tl_x,tl_y,br_x,br_y,single_scores],axis=-1)
        keep = nms_plain(decode_bboxes, args.tlr2dnmssocres)
        bboxes_save = decode_bboxes_save[keep]
        labels_save = single_labels[keep]
        scores_save = single_scores[keep]
        results.append([bboxes_save, labels_save, scores_save])
    return results

def run_draw_tlr2d(tlr2d_decode_results, keep_image_lists):
    drawed_images = []
    for index, tlr2d_decode_result in enumerate(tlr2d_decode_results):
        image = keep_image_lists[index]
        bboxes = tlr2d_decode_result[0]
        labels = tlr2d_decode_result[1]
        for i in range(len(bboxes)):
            single_bbox = bboxes[i]
            single_label = labels[i]        
            label_name = demo_vis_tlr2d_type_names[int(single_label)]
            x_min,y_min,x_max,y_max = map(int,single_bbox)          
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), demo_color_map_tlr['tlr_bbox'], thickness=3)
            cv2.putText(image, label_name, (x_max+30, y_max+30), cv2.FONT_HERSHEY_SIMPLEX, 1, demo_color_map_tlr['tlr_text'], 3)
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
    tlr2ddataset = Tlr2dDataset(args)
    tlr2d_data_loader = DataLoader(tlr2ddataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    query_weight = np.fromfile(args.query_weight_path, dtype=np.float32).reshape(1, 2, 256)

    ### model inference ###
    label_results = []
    eval_results = [] 
    for index, data_info in tqdm(enumerate(tlr2d_data_loader), total=len(tlr2d_data_loader)):
        imgs, ori_images, scales, offsets, Tlr2d_annotations, image_paths = data_info
        if index % args.step_num != 0:
            continue
        
        ### conver tensor to numpy ###
        imgs = imgs.squeeze(dim=0).numpy()
        ori_images = torch.cat(ori_images, dim=0).numpy()
        scales = [torch.stack(scales[0]).numpy().squeeze(),torch.stack(scales[1]).numpy().squeeze()]
        offsets = [torch.stack(offsets[0]).numpy().squeeze(),torch.stack(offsets[1]).numpy().squeeze()]
        for Tlr2d_annotation in Tlr2d_annotations:
            bboxes = np.squeeze(Tlr2d_annotation['bboxes'].numpy(), axis=0)
            labels = np.squeeze(Tlr2d_annotation['labels'].numpy(), axis=0)
            label_results.append({'bboxes': bboxes, 'labels': labels})

        ### onnx inference and output decode ###
        outputs = inference(tlr_model, query_weight.copy(), [imgs], args.inference_mode)
        tlr2d_results = run_tlr2d_decode(outputs[0], scales, offsets)

        ### draw image ###
        if args.save_vis_image[1]:
            draw_images = run_draw_tlr2d(tlr2d_results, ori_images)
            final_image = cv2.hconcat([draw_images[0], draw_images[1]])
            save_image_path = os.path.join(args.save_tlr2d_path, os.path.basename(image_paths[0]))
            cv2.imwrite(save_image_path, final_image)

        ### convert tlr2d result reformat ###
        for tlr2d_result in tlr2d_results:
            tlr2d_bbox = tlr2d_result[0]
            tlr2d_score = tlr2d_result[1]
            tlr2d_label = tlr2d_result[1]
            if tlr2d_bbox.shape[0] == 0:
                eval_result = [np.zeros((0, 5), dtype=np.float32) for i in range(21)]
            else:
                tlr2d_det = np.concatenate((tlr2d_bbox, tlr2d_score[:, np.newaxis]), axis=1)
                eval_result = [tlr2d_det[tlr2d_label == i, :] for i in range(21)]
            eval_results.extend([eval_result])
    
    savedStdout = sys.stdout  #保存标准输出流
    json_save_path = os.path.join(args.save_path, args.inference_mode + '_tlr2d_evalution.json')
    f = open(json_save_path, "w")
    sys.stdout=f
    mean_aps, map_eval_results = eval_map_e2etlr2d(eval_results, label_results, scale_ranges=args.scale_ranges, iou_thr=args.iou_thr, dataset=demo_vis_tlr2d_type_names, logger=None ,save_path=None)
    sys.stdout = savedStdout  #恢复标准输出流

def run(args):
    ### run e2etlr ###
    run_tlr_e2e(args)
    # run_tlr_2d(args)

if __name__ == "__main__":
    ### make args ###
    args = parse_args()

    ### set input data info ###
    args.e2e_data_root = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/'
    args.e2e_data_json_name = 'label_data_tlr_orin/combine_mdc&orin_int8quant.json' 
    # args.e2e_data_json_name = 'label_data_tlr_orin/combine_mdc&orin_2.23.json'
    # args.e2e_data_json_name = 'label_data_tlr_orin/model_data_distribution_small.json' # model_data_distribution_small
    args.e2e_data_json_path = os.path.join(args.e2e_data_root, args.e2e_data_json_name)

    args.tlr2d_data_root = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/tlr2d_data'
    args.tlr2d_data_json_name = 'val_tlr2d_balance_base_data_int8quant.json'
    # args.tlr2d_data_json_name = 'val_tlr2d_balance_base_data.json'
    # args.tlr2d_data_json_name = 'train_tlr2d_balance_base_data_samll.json' # model_data_distribution_small
    args.tlr2d_data_json_path = os.path.join(args.tlr2d_data_root, args.tlr2d_data_json_name)

    args.onnx_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/mutil_output_v1/simplifytlrsequence_havesoftmax.onnx'
    # args.trt_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_mutilhead_sequence_1.6/simplifytlrsequencefp32notf32.trt'
    args.trt_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/mutil_output_v1_15/simplifytlrsequence_havesoftmax.trt'

    args.query_weight_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_mutilhead_sequence_1.6/query.bin'

    ### set data process info ###
    args.crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    args.resize_region = [1440, 480]
    args.mean = np.array([134, 135, 141])
    args.std = np.array([51, 45, 52])
    args.scale_factor = [(args.resize_region[0] / (args.crop_region[0][3] - args.crop_region[0][2]),
                        args.resize_region[1] / (args.crop_region[0][1] - args.crop_region[0][0]), 
                        args.resize_region[0] / (args.crop_region[0][3] - args.crop_region[0][2]), 
                        args.resize_region[1] / (args.crop_region[0][1] - args.crop_region[0][0])),
                        (args.resize_region[0] / (args.crop_region[1][3] - args.crop_region[1][2]), 
                        args.resize_region[1] / (args.crop_region[1][1] - args.crop_region[1][0]),
                        args.resize_region[0] / (args.crop_region[1][3] - args.crop_region[1][2]), 
                        args.resize_region[1] / (args.crop_region[1][1] - args.crop_region[1][0]),
                        )] # 71(x,y,x,y),73(x,y,x,y)
    args.crop_offset = [[args.crop_region[0][2], args.crop_region[0][0], args.crop_region[0][2], args.crop_region[0][0]], 
            [args.crop_region[1][2], args.crop_region[1][0], args.crop_region[1][2], args.crop_region[1][0]]] # x1 y1 x1 y1
    args.extract_frame_model = ['interval_continuous_frame_extraction', 5, True] 

    ### set onnx model info ### 
    args.tlr2dshreshold = 0.45
    args.tlr2dnmssocres = 0.65
    args.e2etlrrightshreshold = 0.85
    args.iou_thr = 0.7
    args.scale_ranges = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1240), (0, 1240)]
    args.num_workers = 20
    args.step_num = 50

    ### set output info ###
    # args.inference_mode = 'trt_mode'
    args.inference_mode = 'onnx_mode'
    if 'trt' in args.inference_mode:
        args.model_base_name = os.path.basename(args.trt_path).split('.')[0]
    else:
        args.model_base_name = os.path.basename(args.onnx_path).split('.')[0]

    args.save_root_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/"
    args.save_path = os.path.join(args.save_root_path, 'mutil_output_v1_15' + args.inference_mode + '_' + args.model_base_name)
    os.makedirs(args.save_path, exist_ok=True)

    args.save_output_name = ['tlr2d_output', 'e2etlr_output', 'e2etlr_hidden_output']    
    args.save_vis_image = [False, False] # e2e tlr2d
    args.save_tlr2d_path = os.path.join(args.save_path, 'tlr2d_vis_results')
    if args.save_vis_image[1]:
        os.makedirs(args.save_tlr2d_path, exist_ok=True)

    ### run  process ###
    run(args)
