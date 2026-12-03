import os
import numpy as np
import sys

# 定义两个文件夹路径
trt_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result1/nv_data/tlr_evalution_bin_trt_mode_simplifytlrsequencefp32notf32"

# 获取文件夹中的所有文件名
trt_files = os.listdir(trt_path)
file_class_names = ['input_images', 'pre_query', 'query', 'hidden_output']
frame_nums = 5
save_data_name_lists = []
for index, trt_file in enumerate(trt_files):
    if trt_file.endswith('.npy'):
        file_name = '.'.join(os.path.basename(trt_file).split('.')[:2])
        print("--------------start-------------------------")
        for frame_num in range(frame_nums):
            save_data_name_list = []
            for file_class_name in file_class_names:
                file_all_name = file_name + '.jpg' + file_class_name + '_' + str(frame_num) + '.bin'
                save_data_name_list.append(file_all_name)
            save_data_name_lists.append(save_data_name_list)

save_txt_path = os.path.join(trt_path, 'compare_calibrateion_lists.txt')
with open(save_txt_path, 'w') as file:
    # 遍历列表中的每个数值，并将其写入文件
    for data_info in save_data_name_lists:
        file.write(str(data_info[0]) + ',' + str(data_info[1])  + ',' + str(data_info[2]) + ',' + str(data_info[3])+ '\n')
        