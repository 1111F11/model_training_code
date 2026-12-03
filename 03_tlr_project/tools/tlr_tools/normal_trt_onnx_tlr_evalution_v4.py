import os
import cv2
import numpy as np
import json
import onnxruntime
from tqdm import tqdm
from tlr_map import *
from tlr_tools_utils import *
from tlr_tools_utils_v2 import *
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
    e2e_outputs = outputs[1]   # outputs[1]为模型e2e推理结果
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
    # print('right_score: ', right_score)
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

    # print('seqlabels:', seqlabels)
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
    
    
    ###  save_img  ###
    if args.save_vis_image[0]:
        front_img_path = result['label_path']
        fishfront_img = result['label_path_sub']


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
        keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname, label_range, label_path, label_path_sub, sence_info, mcap_path = zip(*batch)
        model_input = np.concatenate(keep_model_input_lists)
        image_input = np.concatenate(keep_image_lists)[0]

        return model_input, image_input, seqlabels, seqimgsname, label_range, label_path, label_path_sub, sence_info, mcap_path

    # e2etlrdataset = E2etlrDatasetv2(args)
    e2etlrdataset = E2etlrDatasetv3_mcap(args)

    e2etlr_data_loader = DataLoader(e2etlrdataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    query_weight = np.fromfile(args.query_weight_path, dtype=np.float32).reshape(1,2,256)
    pre_query = query_weight.copy()
    pre_seconds = False
    current_index = 1
    result_jsons = []
    continuous_results = []
    mcap_path_list = []
    reset_frame_out = None
    
    for index, data_info in tqdm(enumerate(e2etlr_data_loader), total=len(e2etlr_data_loader)):
        keep_model_inputs, keep_image_lists, seqlabels, seqimgsname, label_range, label_path, label_path_sub, sence_info, mcap_path = data_info
        label_range = np.array(label_range[0])
        if mcap_path not in mcap_path_list:
            continuous_flag = False
            mcap_path_list.append(mcap_path)
        else:
            continuous_flag = True
        
        if not continuous_flag:   # 若为mcap第一帧，则copy提前准备好的权重信息
            pre_query = query_weight.copy()
            current_index = 1
            reset_frame_out = None

        ### trt model inferenc ###
        outputs = inference(tlr_model, query_weight.copy(), pre_query, keep_model_inputs, args.inference_mode)

        ### e2etlr decode ###
        result = dict()
        result['label_path'] = label_path[0]
        result['label_path_sub'] = label_path_sub[0]
        result['label_range'] = label_range.tolist()
        result['sence_info'] = sence_info
        result['temporal_frame_index'] = None
        result['mcap_path'] = mcap_path[0]
        
        ### dispose continuous_results 
        if current_index < args.start_query_num:   # args.start_query_num=3 第三帧
            if reset_frame_out:
                reset_frame_out['label_path'] = result['label_path']
                reset_frame_out['label_path_sub'] = result['label_path_sub']
                reset_frame_out['label_range'] = result['label_range']
                reset_frame_out['sence_info'] = result['sence_info']
                reset_frame_out['mcap_path'] = result['mcap_path']
                reset_frame_out['temporal_frame_index'] = 'reset_frame'
                reset_frame_out['frame_index'] = current_index
                continuous_results.append(reset_frame_out)
                pre_query = outputs[-1].copy()
                reset_frame_out = reset_frame_out.copy()
            else:
                pre_query = outputs[-1].copy()
                result = e2e_decode(outputs, args, seqlabels[0], result, keep_image_lists, seqimgsname)
                result['temporal_frame_index'] = 'start_frame'
                result['frame_index'] = current_index
                continuous_results.append(result)

        elif args.start_query_num <= current_index <= args.reset_query_num:   # args.start_query_num=3 第三帧开始输出
            pre_query = outputs[-1].copy()
            result = e2e_decode(outputs, args, seqlabels[0], result, keep_image_lists, seqimgsname)
            result['temporal_frame_index'] = 'interval_frame'
            result['frame_index'] = current_index
            continuous_results.append(result)
            # 第12帧重置
            if current_index % args.reset_query_num == 0:
                current_index = 0
                pre_query = query_weight.copy()
                reset_frame_out = result.copy()
            else:
                reset_frame_out = None
        current_index += 1

    if args.save_e2e_json:
        mcap_path_all = {}
        eval_jsons = continuous_results.copy()
        for eval_json in eval_jsons:
            try: 
                mcap_path = eval_json['mcap_path']
                if mcap_path not in mcap_path_all:
                    mcap_path_all[mcap_path] = []
                eval_json.pop('mcap_path')
                mcap_path_all[mcap_path].append(eval_json)
            except:
                print(eval_json)
         
        for mcap_path, eval_json_results in mcap_path_all.items():
            data_dir_name = args.e2e_data_json_name.split('/')[0]
            mcap_pre_json_path = str(mcap_path).replace('/data/Hozon_Dataset', args.e2e_data_eval_out_dir).replace(data_dir_name, data_dir_name + '_eval')
            mcap_dir_path = os.path.dirname(mcap_pre_json_path)
            os.makedirs(mcap_dir_path, exist_ok=True) 
            with open(mcap_pre_json_path, 'w') as json_file:
                json_file.write(json.dumps(eval_json_results))
            f = open(mcap_pre_json_path, "a+")
        
        savedStdout = sys.stdout  #保存标准输出流
        json_save_path = os.path.join(args.save_path, args.inference_mode + '_e2etlr_evalution.json')

        # 打开文件准备写入
        f = open(json_save_path, "a+")
        sys.stdout=f
        e2etlr_acc(eval_jsons, args)
        e2etlr_precision_recall_f1(eval_jsons, args)
        sys.stdout = savedStdout  #恢复标准输出流

def run(args):
    ### run e2etlr ###
    run_tlr_e2e(args)


if __name__ == "__main__":
    ### make args ###
    args = parse_args()

    ### set input data info ###
    args.e2e_data_root = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/cqy/cloud_training/Tlr_Sequence/data/Hozon_Dataset'
    args.e2e_data_json_name = 'label_data_tlr_orin_tigger/20240809_tigger.json'
    args.e2e_data_eval_out_dir = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/video/data_eval_0814'

    # args.e2e_data_json_format = 'simple_json_format'
    args.e2e_data_json_format = 'complex_json_format'
    args.e2e_data_json_path = os.path.join(args.e2e_data_root, args.e2e_data_json_name)

    args.onnx_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/cqy/cloud_training/Tlr_Sequence/train_model/tlr_sequence_e2emutilclass_8.14/tlrsequence.onnx'
    # args.trt_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/model_inference_result/tlr_sequence_base_remove_layernormal_location/simplifytlrsequence.trt'
    args.trt_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_7.12/simplifytlrsequence.trt'
    args.query_weight_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_8.14/query.bin'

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
    
    args.e2etlrshreshold = 0.45
    args.iou_thr = 0.7
    args.scale_ranges = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1240), (0, 1240)]
    args.num_workers = 20
    args.step_num = 20
    args.reset_query_num = 12 # 第12帧重置
    args.start_query_num = 3 # 第3帧开始输出
    args.interval_query_num = 1 # 间隔3帧输出
    

    ### set output info ###
    # args.inference_mode = 'trt_mode'
    args.inference_mode = 'onnx_mode'
    if 'trt' in args.inference_mode:
        args.model_base_name = os.path.basename(args.trt_path).split('.')[0]
    else:
        args.model_base_name = os.path.basename(args.onnx_path).split('.')[0]

    args.save_root_path = "/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/cqy/cloud_training/Tlr_Sequence/model_inference_result/evalution_file/"
    args.save_path = os.path.join(args.save_root_path, 'tlr_sequence_e2emutilclass_8.14' + args.inference_mode + '_' + args.model_base_name)
    os.makedirs(args.save_path, exist_ok=True)

    args.save_output_name = ['tlr2d_output', 'e2etlr_output', 'e2etlr_hidden_output']    
    args.save_vis_image = [False, False] # e2e tlr2d

    if args.save_vis_image[1]:
        os.makedirs(args.save_tlr2d_img_path, exist_ok=True)

    args.save_e2e_json = True # e2e json
    args.save_e2e_json_path = os.path.join(args.save_path, 'e2e_json_results')
    args.save_e2e_img_path = os.path.join(args.save_path, 'e2e_vis_img_results')
    ### run  process ###
    run(args)


