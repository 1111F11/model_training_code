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
from eval_e2etlrv1 import e2etlr_acc, e2etlr_precision_recall_f1
from eval_e2etlr2d import *
sys.path.pop()

def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

def trt_inference(e2etrt_model, query, pre_query, images):
    for index, input_images in enumerate(images):
        output = e2etrt_model(input_images, pre_query, query)
    return [output['tlr2d_output'], output['e2etlr_output'], output['e2etlr_hidden_output']]

def onnx_inference(sess, query, pre_query, images):
    for index, input_images in enumerate(images):
        input_image_name = sess.get_inputs()[0].name
        input_pre_query_name = sess.get_inputs()[1].name
        input_query_name = sess.get_inputs()[2].name
        output  = sess.run(None, {input_image_name: input_images, input_pre_query_name: pre_query, input_query_name: query})
    return output  # 0:tlr2d, 1: e2etlr, 2:pre_query

def inference(model, query, pre_query, images, mode):
    if 'trt' in mode:
        outputs = trt_inference(model, query, pre_query, images)
    else:
        outputs = onnx_inference(model, query, pre_query, images)
    return outputs

def e2e_decode(outputs, args, result, vim_images, seqimgsname):
    e2e_outputs = outputs[1]
    broadcategory_output = e2e_outputs[0][:2]
    turn_around_output = e2e_outputs[0][2:6]
    left_output = e2e_outputs[0][6:10]
    straight_output = e2e_outputs[0][10:14]
    right_output = e2e_outputs[0][14:19]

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
        ri_pred_name = 'ri_inside_empty'

 
    result['broadcategory_info'] = dict()
    result['broadcategory_info']['broadcategory_pred_name'] = bc_pred_name
    result['turn_around_info'] = dict()
    result['turn_around_info']['turn_around_pred_name'] = ta_pred_name
    result['left_info'] = dict()
    result['left_info']['left_pred_name'] = lf_pred_name
    result['straight_info'] = dict()
    result['straight_info']['straight_pred_name'] = st_pred_name
    result['right_info'] = dict()
    result['right_info']['right_pred_name'] = ri_pred_name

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
                    bc_pred_name 
        img_txt_infos.append(text_info)
        text_info = 'turn around: '+ str("{:.4f}".format(turn_around_output[0].item())) + " , " +  str("{:.4f}".format(turn_around_output[1].item()))   + "  " + \
                        str("{:.4f}".format(turn_around_output[2].item())) + " , " +  str("{:.4f}".format(turn_around_output[3].item())) + " , " + ta_pred_name 
        img_txt_infos.append(text_info)
        text_info = 'left: '+ str("{:.4f}".format(left_output[0].item())) + " , " +  str("{:.4f}".format(left_output[1].item()))   + "  " + \
                        str("{:.4f}".format(left_output[2].item())) + " , " + str("{:.4f}".format(left_output[3].item())) + " , " + lf_pred_name
        img_txt_infos.append(text_info)
        text_info = 'straight: '+ str("{:.4f}".format(straight_output[0].item())) + " , " +  str("{:.4f}".format(straight_output[1].item()))   + "  " + \
                        str("{:.4f}".format(straight_output[2].item())) + " , " + str("{:.4f}".format(straight_output[3].item())) + " , " + st_pred_name
        img_txt_infos.append(text_info)
        text_info = 'right: '+ str("{:.4f}".format(right_output[0].item())) + " , " +  str("{:.4f}".format(right_output[1].item()))   + "  " + \
                        str("{:.4f}".format(right_output[2].item())) + " , " +  str("{:.4f}".format(right_output[3].item())) + " , " + \
                        str("{:.4f}".format(right_output[4].item())) + " , " + ri_pred_name
        img_txt_infos.append(text_info)

        cv2.putText(save_image, img_txt_infos[0], (200,1800), cv2.FONT_HERSHEY_SIMPLEX, 2,  (0, 0, 255), 2)
        cv2.putText(save_image, img_txt_infos[1], (200,2000), cv2.FONT_HERSHEY_SIMPLEX, 2,  (0, 255, 0), 2)
        cv2.putText(save_image, img_txt_infos[2], (4000,1600), cv2.FONT_HERSHEY_SIMPLEX, 2,  (255, 0, 0), 2)
        cv2.putText(save_image, img_txt_infos[3], (4000,1800), cv2.FONT_HERSHEY_SIMPLEX, 2,  (255, 255, 0), 2)
        cv2.putText(save_image, img_txt_infos[4], (4000,2000), cv2.FONT_HERSHEY_SIMPLEX, 2,  (255, 255, 0), 2)
        image_save_path = os.path.join(args.save_e2e_img_path, seqimgsname[0])
        cv2.imwrite(image_save_path, save_image)

    return result

def run_tlr_e2e(args):
    ### build model inference ###
    if 'trt' in args.inference_mode:
        tlr_model = TRTExecutorv1(args.trt_path)
    else:
        providers =  ['CUDAExecutionProvider']
        tlr_model = onnxruntime.InferenceSession(args.onnx_path, providers=providers)

    ### build e2etlr data ###
    e2etlrdataset = E2etlrBadcaseDataset(args)
    e2etlr_data_loader = DataLoader(e2etlrdataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    query_weight = np.fromfile(args.query_weight_path, dtype=np.float32).reshape(1,2,256)
    pre_query = query_weight.copy()

    continuous_results = []
    current_index = 1
    temp_result = None
    for index, data_info in tqdm(enumerate(e2etlr_data_loader), total=len(e2etlr_data_loader)):
        ### data convert ###
        keep_model_input_lists, keep_image_lists, _, seqimgsname = data_info
        keep_model_inputs = torch.cat(keep_model_input_lists, dim=0)
        keep_model_inputs = keep_model_inputs.numpy()

        keep_image_lists = torch.cat(keep_image_lists[0], dim=0)
        keep_image_lists = keep_image_lists.numpy()

         ### trt model inferenc ###
        outputs = inference(tlr_model, query_weight.copy(), pre_query, keep_model_inputs, args.inference_mode)

        ### e2etlr decode ###
        result = dict()
        result['temporal_frame_index'] = None
        if current_index == args.start_query_num:
            pre_query = outputs[-1]
            temp_result = e2e_decode(outputs, args, result, keep_image_lists, seqimgsname)
            temp_result['temporal_frame_index'] = 'start_frame'
            continuous_results.append(temp_result) 
        elif (current_index - args.start_query_num) % args.interval_query_num == 0:
            pre_query = outputs[-1]
            temp_result = e2e_decode(outputs, args, result, keep_image_lists, seqimgsname)
            temp_result['temporal_frame_index'] = 'interval_frame'
            continuous_results.append(temp_result) 
        elif current_index % args.reset_query_num == 0:
            pre_query = query_weight.copy()
            temp_new_result = temp_result.copy()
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
                temp_new_result['temporal_frame_index'] = 'repeat_frame'
                continuous_results.append(temp_new_result)
        current_index += 1



def run(args):
    ### run e2etlr ###
    run_tlr_e2e(args)

if __name__ == "__main__":
    ### make args ###
    args = parse_args()

    ### set input data info ###
    case_bag_name = 'EP41-ORIN-EP4115-00G_FULL_MCAP_02.25.22_20240605-071835_14.mcap'
    args.e2e_data_root = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/badcase/badcase_label/badcase_test/tlr1/' + case_bag_name
    args.e2e_data_json_name = 'match_result.json'
    args.e2e_data_json_path = os.path.join(args.e2e_data_root, args.e2e_data_json_name)

    args.onnx_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_6.4_39eoch/simplifytlrsequence.onnx'
    args.trt_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_6.4_39eoch/simplifytlrsequence.trt'
    args.query_weight_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_6.4_39eoch/query.bin'

    ### set data process info ### kexian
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

    ### set onnx model info ###
    args.tlr2dshreshold = 0.45
    args.tlr2dnmssocres = 0.65
    args.tlr2dsubclassshreshold = 0.45
    args.e2etlrrightshreshold = 0.45
    args.iou_thr = 0.7
    args.scale_ranges = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1240), (0, 1240)]
    args.num_workers = 30
    args.step_num = 1
    args.reset_query_num = 10 # 第10帧重置
    args.start_query_num = 3 # 第3帧开始输出
    args.interval_query_num = 3 # 间隔3帧输出

    ### set output info ###
    
    # args.inference_mode = 'trt_mode'
    args.inference_mode = 'onnx_mode'
    if 'trt' in args.inference_mode:
        args.model_base_name = os.path.basename(args.trt_path).split('.')[0]
    else:
        args.model_base_name = os.path.basename(args.onnx_path).split('.')[0]

    args.save_root_path = "/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/badcase/history/night_4"
    args.save_path = os.path.join(args.save_root_path, case_bag_name + args.inference_mode + args.model_base_name)
    os.makedirs(args.save_path, exist_ok=True)

    args.save_output_name = ['tlr2d_output', 'e2etlr_output', 'e2etlr_hidden_output']    
    args.save_vis_image = [True, True] # e2e tlr2d
    args.save_tlr2d_img_path = os.path.join(args.save_path, 'tlr2d_vis_img_results')
    if args.save_vis_image[1]:
        os.makedirs(args.save_tlr2d_img_path, exist_ok=True)

    args.save_e2e_img_path = os.path.join(args.save_path, 'e2e_vis_img_results')
    if args.save_vis_image[0]:
        os.makedirs(args.save_e2e_img_path, exist_ok=True)

    ### run  process ###
    run(args)
