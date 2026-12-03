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

    for index, data_info in tqdm(enumerate(e2etlr_data_loader), total=len(e2etlr_data_loader)):
        if index % args.step_num !=0:
            continue
        
        ### data convert ###
        keep_model_input_lists, keep_image_lists, _, seqimgsname = data_info
        keep_model_inputs = torch.cat(keep_model_input_lists, dim=0)
        keep_model_inputs = keep_model_inputs.numpy()

         ### trt model inferenc ###
        outputs = inference(tlr_model, query_weight.copy(), pre_query, keep_model_inputs, args.inference_mode)

        ### e2etlr decode ###
        if (index+1) % args.reset_query_num == 0:
            pre_query = query_weight.copy()
        else:
            pre_query = outputs[-1]
            continue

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
        if right_score < args.e2etlrrightthreshold:
            ri_pred_name = 'ignore'

        img_txt_infos = []
        text_info = e2e_type_names[0] +'_score: '+ str("{:.4f}".format(broadcategory_output[0].item())) + " , " +  str("{:.4f}".format(broadcategory_output[1].item()))   + "  " + \
                    bc_pred_name
        img_txt_infos.append(text_info)
        text_info = e2e_type_names[1] +'_score: '+ str("{:.4f}".format(turn_around_output[0].item())) + " , " +  str("{:.4f}".format(turn_around_output[1].item()))   + "  " + \
                        str("{:.4f}".format(turn_around_output[2].item())) + " , " + ta_pred_name
        img_txt_infos.append(text_info)
        text_info = e2e_type_names[2] +'_score: '+ str("{:.4f}".format(left_output[0].item())) + " , " +  str("{:.4f}".format(left_output[1].item()))   + "  " + \
                        str("{:.4f}".format(left_output[2].item())) + " , " + lf_pred_name
        img_txt_infos.append(text_info)
        text_info = e2e_type_names[3] +'_score: '+ str("{:.4f}".format(straight_output[0].item())) + " , " +  str("{:.4f}".format(straight_output[1].item()))   + "  " + \
                        str("{:.4f}".format(straight_output[2].item())) + " , " + st_pred_name
        img_txt_infos.append(text_info)
        text_info = e2e_type_names[4] +'_score: '+ str("{:.4f}".format(right_output[0].item())) + " , " +  str("{:.4f}".format(right_output[1].item()))   + "  " + \
                        str("{:.4f}".format(right_output[2].item())) + " , " + ri_pred_name
        img_txt_infos.append(text_info)

        ### vis images ####
        front_img = keep_image_lists[0][0].numpy()[0]
        fishfront_img = keep_image_lists[0][1].numpy()[0]
        save_image = cv2.hconcat([front_img, fishfront_img])
        cv2.putText(save_image, img_txt_infos[0], (200,1800), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 0, 255), 4)
        cv2.putText(save_image, img_txt_infos[1], (200,2000), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 255, 0), 4)
        cv2.putText(save_image, img_txt_infos[2], (4000,1600), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 0, 0), 4)
        cv2.putText(save_image, img_txt_infos[3], (4000,1800), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 255, 0), 4)
        cv2.putText(save_image, img_txt_infos[4], (4000,2000), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 255, 0), 4)
        image_save_path = os.path.join(args.save_path, seqimgsname[0])
        cv2.imwrite(image_save_path, save_image)     

def run(args):
    ### run e2etlr ###
    run_tlr_e2e(args)

if __name__ == "__main__":
    ### make args ###
    args = parse_args()

    ### set input data info ###
    case_bag_name = 'EP41-ORIN-0S18-00G_FULL_MCAP_02.17.07_20240320-113057_12.mcap'
    args.e2e_data_root = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/badcase/badcase_label/day/day3.29/' + case_bag_name
    args.e2e_data_json_name = 'match_result.json'
    args.e2e_data_json_path = os.path.join(args.e2e_data_root, args.e2e_data_json_name)

    args.onnx_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_4.19_data/simplifytlrsequence.onnx'
    args.trt_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_4.19_data/simplifytlrsequence.trt'
    args.query_weight_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_4.19_data/query.bin'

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
    args.extract_frame_model = ['interval_continuous_frame_extraction', 1, True] 

    ### set onnx model info ### 
    args.tlr2dshreshold = 0.45
    args.tlr2dnmssocres = 0.65
    args.e2etlrrightthreshold = 0.85
    args.iou_thr = 0.7
    args.scale_ranges = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1240), (0, 1240)]
    args.num_workers = 30
    args.step_num = 1
    args.reset_query_num = 5

    ### set output info ###
    
    # args.inference_mode = 'trt_mode'
    args.inference_mode = 'onnx_mode'
    if 'trt' in args.inference_mode:
        args.model_base_name = os.path.basename(args.trt_path).split('.')[0]
    else:
        args.model_base_name = os.path.basename(args.onnx_path).split('.')[0]

    args.save_root_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/badcase/history"
    args.save_path = os.path.join(args.save_root_path, case_bag_name + args.inference_mode + 'dddd' + args.model_base_name)
    os.makedirs(args.save_path, exist_ok=True)

    args.save_output_name = ['tlr2d_output', 'e2etlr_output', 'e2etlr_hidden_output']    
    args.save_vis_image = [False, False] # e2e tlr2d
    args.save_tlr2d_path = os.path.join(args.save_path, 'tlr2d_vis_results')
    if args.save_vis_image[1]:
        os.makedirs(args.save_tlr2d_path, exist_ok=True)

    ### run  process ###
    run(args)
