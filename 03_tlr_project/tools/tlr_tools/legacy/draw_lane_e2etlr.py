import os
import cv2
import numpy as np
import json

def e2elabel_map(e2etlr_label):
    turn_around_num2name =  {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ta_empty', -1 : 'ignore'}
    left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'lf_empty', -1 : 'ignore'}
    straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'st_empty', -1 : 'ignore'}
    right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ri_inside_empty',  4:'ri_empty', -1 : 'ignore'}
    broadcategory_num2name = { 0 : 'unempty', 1 : 'empty'}
    e2etlr_label_str = ''
    e2etlr_label_str += broadcategory_num2name[int(e2etlr_label[0])] + "  "
    e2etlr_label_str += turn_around_num2name[int(e2etlr_label[1])] + "  "
    e2etlr_label_str += left_num2name[int(e2etlr_label[2])] + "  "
    e2etlr_label_str += straight_num2name[int(e2etlr_label[3])] + "  "
    e2etlr_label_str += right_num2name[int(e2etlr_label[4])] + "  "
    return e2etlr_label_str

def topology_label_map(topology_label):
    lane_type_num2name =  [{0 : 'no_turn_around_lane', 1 : 'turn_around_lane'}, {0 : 'no_left_lane', 1 : 'left_lane'},
        {0 : 'no_straight_lane', 1 : 'straight_lane'}, {0 : 'no_right_lane', 1 : 'right_lane'}]
    
    lane_light_num2name =  [{0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'empty'}, {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'empty'},
        {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'empty'}, {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'empty'}]

    main_lane_type = topology_label[0]
    main_lane_type_str = ""
    for i in range(4):
        main_lane_type_str += lane_type_num2name[i][int(main_lane_type[i])] + "  "
    
    main_lane_light_str = ""
    main_lane_light = topology_label[1]
    for i in range(4):
        main_lane_light_str += lane_light_num2name[i][int(main_lane_light[i])] + "  "
    
    main_lane_narrow_pointxy = topology_label[2]
    main_lane_wide_pointxy = topology_label[3]

    left_lane_type = topology_label[4]
    left_lane_type_str = ""
    for i in range(4):
        left_lane_type_str += lane_type_num2name[i][int(left_lane_type[i])] + "  "
    
    left_lane_light_str = ""
    left_lane_light = topology_label[5]
    for i in range(4):
        left_lane_light_str += lane_light_num2name[i][int(left_lane_light[i])] + "  "
    
    left_lane_narrow_pointxy = topology_label[6]
    left_lane_wide_pointxy = topology_label[7]

    right_lane_type = topology_label[8]
    right_lane_type_str = ""
    for i in range(4):
        right_lane_type_str += lane_type_num2name[i][int(right_lane_type[i])] + "  "
    
    right_lane_light_str = ""
    right_lane_light = topology_label[9]
    for i in range(4):
        right_lane_light_str += lane_light_num2name[i][int(right_lane_light[i])] + "  "

    right_lane_narrow_pointxy = topology_label[10]
    right_lane_wide_pointxy = topology_label[11]

    return [main_lane_type_str, main_lane_light_str, main_lane_narrow_pointxy, main_lane_wide_pointxy], \
        [left_lane_type_str, left_lane_light_str, left_lane_narrow_pointxy, left_lane_wide_pointxy], \
        [right_lane_type_str, right_lane_light_str, right_lane_narrow_pointxy, right_lane_wide_pointxy]

def e2epred_map(e2etlr_pred):
    turn_around_num2name =  {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ta_empty', -1 : 'ignore'}
    left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'lf_empty', -1 : 'ignore'}
    straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'st_empty', -1 : 'ignore'}
    right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red', 3 : 'ri_inside_empty',  4:'ri_empty', -1 : 'ignore'}
    broadcategory_num2name = { 0 : 'unempty', 1 : 'empty'}
    e2etlr_pred_str = ''
    e2etlr_pred_str +=  broadcategory_num2name[e2etlr_pred[0][0].index(max(e2etlr_pred[0][0]))] + "  "
    e2etlr_pred_str +=  turn_around_num2name[e2etlr_pred[1][0].index(max(e2etlr_pred[1][0]))] + "  "
    e2etlr_pred_str +=  left_num2name[e2etlr_pred[2][0].index(max(e2etlr_pred[2][0]))] + "  "
    e2etlr_pred_str +=  straight_num2name[e2etlr_pred[3][0].index(max(e2etlr_pred[3][0]))]+ "  "
    e2etlr_pred_str +=  right_num2name[e2etlr_pred[4][0].index(max(e2etlr_pred[4][0]))] + "  "
    return e2etlr_pred_str

def topology_pred_map(topology_label):
    def type_map_func(lane_type):
        name_mapping = ["turn", "left", "straight", "right"]
        positive_samples = []
        for idx, value in enumerate(lane_type):
            if value > 0.45:
                positive_samples.append(f"{name_mapping[idx]}:{value:.2f}")
        lane_type_str = ", ".join(positive_samples)
        return lane_type_str
    
    def light_map_func(lane_light):
        direction_mapping = ["turn", "left", "straight", "right"]
        color_mapping = {0: 'green', 1: 'yellow', 2: 'red', 3: 'ta_empty'}
        result = []
        # 遍历4组
        for i in range(4):
            group = lane_light[i*4:(i+1)*4] # 每4个元素为一组
            max_index = group.index(max(group))  # 找到每组的最大值索引
            max_value = max(group)  # 找到最大值
            direction = direction_mapping[i]  # 对应的方向
            color = color_mapping[max_index]  # 对应的颜色
            result.append(f"{direction}:{color}_{max_value:.2f}")  # 格式化并添加到结果列表
        formatted_output = ", ".join(result)
        return formatted_output

    main_lane_type_str = type_map_func(topology_label[0])
    main_lane_light_str = light_map_func(topology_label[1])
    left_lane_type_str = type_map_func(topology_label[2])
    left_lane_light_str = light_map_func(topology_label[3])
    right_lane_type_str = type_map_func(topology_label[4])
    right_lane_light_str = light_map_func(topology_label[5])
    return main_lane_type_str, main_lane_light_str, left_lane_type_str, left_lane_light_str, right_lane_type_str, right_lane_light_str

def scale_points(points, x_scale, y_scale):
    return [(int(x / x_scale), int(y / y_scale)) for x, y in points]

def draw_image(narrow_image, wide_image, e2etlr_label_str, topology_label_map_list, e2etlr_pred, topology_pred):
    # 获取 e2etlr_pred 字符串
    e2etlr_pred_str = 'e2etlr_pred is :' + e2epred_map(e2etlr_pred)

    main_lane_type_str, main_lane_light_str, left_lane_type_str, left_lane_light_str, right_lane_type_str, \
        right_lane_light_str = topology_pred_map(topology_pred)

    ### 设置参数 颜色和厚度 ###
    color, thickness = (255, 255, 0), 3
    text_start_y = 50  # 文本的起始y位置
    text_spacing = 70  # 每段文本之间的垂直间距

    ### 创建黑色背景图像 ###
    # 3840是宽，2160是高
    black_background_height = 800  # 黑色背景的高度
    black_background_width = 3840  # 黑色背景的宽度

    # black_background_height = 800  # 黑色背景的高度   
    # black_background_width = 960  # 黑色背景的宽度
    # 创建两个黑色背景图像
    narrow_black_background = np.zeros((black_background_height, black_background_width, 3), dtype=np.uint8)
    wide_black_background = np.zeros((black_background_height, black_background_width, 3), dtype=np.uint8)

    ### 绘制主车道信息 ###
    main_lane_info = topology_label_map_list[0]

    ### 绘制主车道线 ###
    # main_lane_info[2] = scale_points(main_lane_info[2], (3840/960), (2160/544))
    ori_size_main_lane_info_pointxy = []
    for point in main_lane_info[2]:
        point[0] = point[0] * ((3840 / 800) *16)
        point[1] = point[1] * ((2160 / 480) * 16)
        ori_size_main_lane_info_pointxy.append(point)

    for i in range(len(main_lane_info[2]) - 1):
        start_point = tuple(map(int, ori_size_main_lane_info_pointxy[i]))
        end_point = tuple(map(int, ori_size_main_lane_info_pointxy[i + 1]))
        cv2.line(narrow_image, start_point, end_point, color, thickness)

    # main_lane_info[3] = scale_points(main_lane_info[3], (3840/960), (2160/544))
    # for i in range(len(main_lane_info[3]) - 1):
    #     start_point = tuple(map(int, main_lane_info[3][i]))
    #     end_point = tuple(map(int, main_lane_info[3][i + 1]))
    #     cv2.line(wide_image, start_point, end_point, color, thickness)

    # 绘制主车道信息文本到黑色背景上
    cv2.putText(narrow_black_background, 'main info : ', (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
    text_start_y += text_spacing
    cv2.putText(narrow_black_background, 'main lane label type is :' + main_lane_info[0], (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(narrow_black_background, 'main lane label light is :' + main_lane_info[1], (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(narrow_black_background, 'main lane type pred is :' + main_lane_type_str, (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(narrow_black_background, 'main lane light pred  is :' + main_lane_light_str, (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)

    ### 绘制左车道信息 ###
    text_start_y += text_spacing   # 更新文本起始位置
    left_lane_info = topology_label_map_list[1]

    # 绘制左车道线
    # left_lane_info[2] = scale_points(left_lane_info[2], (3840/960), (2160/544))
    ori_size_left_lane_info_pointxy = []
    for point in left_lane_info[2]:
        point[0] = point[0] * ((3840 / 800) *16)
        point[1] = point[1] * ((2160 / 480) * 16)
        ori_size_left_lane_info_pointxy.append(point)

    for i in range(len(left_lane_info[2]) - 1):
        start_point = tuple(map(int, ori_size_left_lane_info_pointxy[i]))
        end_point = tuple(map(int, ori_size_left_lane_info_pointxy[i + 1]))
        cv2.line(narrow_image, start_point, end_point, color, thickness)

    # left_lane_info[3] = scale_points(left_lane_info[3], (3840/960), (2160/544))
    # for i in range(len(left_lane_info[3]) - 1):
    #     start_point = tuple(map(int, left_lane_info[3][i]))
    #     end_point = tuple(map(int, left_lane_info[3][i + 1]))
    #     cv2.line(wide_image, start_point, end_point, color, thickness)

    # 绘制左车道信息文本到黑色背景上
    cv2.putText(narrow_black_background, 'left info : ', (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
    text_start_y += text_spacing
    cv2.putText(narrow_black_background, 'left lane label type is :' + left_lane_info[0], (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(narrow_black_background, 'left lane label light is :' + left_lane_info[1], (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(narrow_black_background, 'left lane type pred is :' + left_lane_type_str, (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(narrow_black_background, 'left lane light pred  is :' + left_lane_light_str, (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)

    ### 绘制右车道信息 ###
    text_start_y = 50   # 更新文本起始位置
    right_lane_info = topology_label_map_list[2]
    
    ori_size_right_lane_info_pointxy = []
    for point in right_lane_info[2]:
        point[0] = point[0] * ((3840 / 800) *16)
        point[1] = point[1] * ((2160 / 480) * 16)
        ori_size_right_lane_info_pointxy.append(point)

    # 绘制右车道线
    # right_lane_info[2] = scale_points(right_lane_info[2], (3840/960), (2160/544))
    for i in range(len(right_lane_info[2]) - 1):
        start_point = tuple(map(int, ori_size_right_lane_info_pointxy[i]))
        end_point = tuple(map(int, ori_size_right_lane_info_pointxy[i + 1]))
        cv2.line(narrow_image, start_point, end_point, color, thickness)

    # right_lane_info[3] = scale_points(right_lane_info[3], (3840/960), (2160/544))
    # for i in range(len(right_lane_info[3]) - 1):
    #     start_point = tuple(map(int, right_lane_info[3][i]))
    #     end_point = tuple(map(int, right_lane_info[3][i + 1]))
    #     cv2.line(wide_image, start_point, end_point, color, thickness)

    # 绘制右车道信息文本到黑色背景上
    cv2.putText(wide_black_background, 'right info : ', (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
    text_start_y += text_spacing
    cv2.putText(wide_black_background, 'right lane label type is :' + right_lane_info[0], (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(wide_black_background, 'right lane label light is :' + right_lane_info[1], (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(wide_black_background, 'right lane type pred is :' + right_lane_type_str, (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
    text_start_y += text_spacing
    cv2.putText(wide_black_background, 'right lane light pred  is :' + right_lane_light_str, (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)

    ### 在 wide 黑色背景上绘制 e2etlr_pred 字符串 ###
    text_start_y += text_spacing
    cv2.putText(wide_black_background, e2etlr_pred_str, (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)

    text_start_y += text_spacing
    e2etlr_label_str = 'e2etlr_label_str is :' + e2etlr_label_str
    cv2.putText(wide_black_background, e2etlr_label_str, (50, text_start_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)

    ### 将黑色背景图像与原始图像拼接 ###
    combined_narrow_image = cv2.vconcat([narrow_image, narrow_black_background])
    combined_wide_image = cv2.vconcat([wide_image, wide_black_background])

    return combined_narrow_image, combined_wide_image

def vis_single_image(file_path, e2etlr_label, topology_label, e2etlr_pred, topology_pred, save_path):
    narrow_image = cv2.imread(os.path.join(file_path[0]))
    wide_image = cv2.imread(os.path.join(file_path[1]))
    narrow_image = cv2.resize(narrow_image,(3840,2160))
    wide_image = cv2.resize(wide_image,(3840,2160))
    # narrow_image = cv2.resize(narrow_image,(960,544))
    # wide_image = cv2.resize(wide_image,(960,544))
    e2etlr_label_str = e2elabel_map(e2etlr_label)
    topology_label_map_list = topology_label_map(topology_label)
    narrow_image, wide_image = draw_image(narrow_image, wide_image, e2etlr_label_str, topology_label_map_list, e2etlr_pred, topology_pred)

    save_img_path = os.path.join(save_path, os.path.basename(file_path[0]))
    concatenated_image = cv2.hconcat([narrow_image, wide_image])
    cv2.imwrite(save_img_path, concatenated_image)

def vis_json_info(json_path, save_path):
    with open(json_path, 'r') as json_file:
        json_infos = json.load(json_file)

    for json_info in json_infos:
        filepath = json_info['filepath']

        e2etlr_label = json_info['e2etlr_label']
        topology_label = json_info['topology_label']
        pred_result = json_info['result']
        for index in range(len(filepath)):
            # if os.path.basename(filepath[index][0]) !=  '1716777310.612312078.jpg':
            #     continue
            vis_single_image(filepath[index], e2etlr_label, topology_label, pred_result[0][index], pred_result[1][index], save_path)
            print(filepath[index])
            break

if __name__ == "__main__":
    json_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/work_dirs/label_data_tlr_lane_label_data_notype_e2etlr_label_approaching_lane_light/topology_pred.json'
    save_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/work_dirs/label_data_tlr_lane_label_data_notype_e2etlr_label_approaching_lane_light/'
    os.makedirs(save_path, exist_ok=True)
    vis_json_info(json_path, save_path)
