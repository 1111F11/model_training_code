
import os
import json
import math
root = "/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/badcase/badcase_label/badcase_test/tlr1"
folder_name = 'EP41-ORIN-EP4115-00G_FULL_MCAP_02.25.22_20240605-071835_14.mcap'
folder_a = os.path.join(root, folder_name, "front_narrow")  # 请替换成实际的文件夹路径
folder_b = os.path.join(root, folder_name, "front_wide")  # 请替换成实际的文件夹路径
save_folder =  os.path.join(root, folder_name, "match_result.json")  # 请替换成实际的文件夹路径

time_threshold = 100

# 时间同步
# # 创建一个空的结果列表
filename_a_list = sorted(os.listdir(folder_a))
filename_b_list = sorted(os.listdir(folder_b))
a_index = 0

results = []
for filename_a in filename_a_list:    
    a_time = int(filename_a.split('.')[0])  # 获取文件名中的秒
    a_milliseconds = int(filename_a.split('.')[1][:3])  # 获取文件名中的毫秒

    # 初始化匹配结果
    matching_result = {'image_71': filename_a}
    min_time_diff = time_threshold 

    # 遍历文件夹b中的文件
    for filename_b in filename_b_list:
        b_time = int(filename_b.split('.')[0])  # 获取文件名中的秒
        if b_time > a_time:
            break
        b_milliseconds = int(filename_b.split('.')[1][:3])  # 获取文件名中的毫秒

        # 计算时间差
        # time_diff = abs((c_time - b_time) * 1000 + abs((c_milliseconds - b_milliseconds)))
        if a_time == b_time:
            time_diff = abs((a_milliseconds - b_milliseconds))
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                matching_result['image_73'] = filename_b
    print(filename_a)            
    # 如果有匹配成功的结果，将其添加到结果列表中
    if len(matching_result) == 2:  # 三个值表示匹配成功
        results.append(matching_result)


# 将结果保存到新的JSON文件
with open(save_folder, 'w') as json_file:
    json.dump(results, json_file, indent=4)


