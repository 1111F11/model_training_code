import os
import numpy as np
import sys

# 定义两个文件夹路径
onnx_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/mutil_output_v1_onnx_mode _simplifytlrsequence_havesoftmax"
trt_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/mutil_output_v1_trt_mode_simplifytlrsequence_havesoftmax"
compare_result_path = 'compare_result.json'

# 获取文件夹中的所有文件名
onnx_files = os.listdir(onnx_path)
trt_files = os.listdir(trt_path)
file_class_names = ['input_images', 'pre_query', 'query', 'hidden_output', "e2etlr_output", "temporal_output", "cross_output", "cross_mlp_output"]
frame_nums = 5

savedStdout = sys.stdout  #保存标准输出流
eval_json_save_path = os.path.join(trt_path, compare_result_path)
f = open(eval_json_save_path, "w")
sys.stdout=f

for index, onnx_file in enumerate(onnx_files):
    if onnx_file.endswith('.npy'):
        file_name = '.'.join(os.path.basename(onnx_file).split('.')[:2])
        print("--------------start-------------------------")
        for frame_num in range(frame_nums):
            for file_class_name in file_class_names:
                file_all_name = file_name + '.jpg' + file_class_name + '_' + str(frame_num) + '.npy'
                trt_file_path = os.path.join(trt_path, file_all_name)
                onnx_file_path = os.path.join(onnx_path, file_all_name)
                # print(trt_file_path)
                trt_data = np.load(trt_file_path)
                onnx_data = np.load(onnx_file_path)
                
                # 计算MSE（均方误差）
                mse = np.mean(np.abs(trt_data - onnx_data))
                
                # 打印结果
                print(f"文件对：{file_all_name}", f"MSE值:{mse}")
        print("--------------end-------------------------")

sys.stdout = savedStdout  #恢复标准输出流
