import os
#台架需要有yaml支持，如果没有，有下载好的包安装
import yaml

'''
本脚本基于mdc tool 中的单帧跑om获取结果的脚本：script/dump_operators_result.sh 之上实现多帧跑om得到结果。
前置条件：
1 台架可以正常运行dump_operators_result.sh
2 多帧的输入输出分两个文件夹放，其中：
2.1 输入的文件夹放所有需要运行的帧，每一帧的各个输入bin文件的名字要按规则命名。所有帧的相同输入文件名，前半段保持一致，后半段用数字、时间戳区分
类似 input_data_12321.234.bin
2.2 输出文件夹放所有帧的outputs文件，命名规则跟输入一样
'''

#确认1 输入文件夹在台架上的保存路径
file_path = '/opt/usr/hz_map/input'
#config文件位置
yaml_path = 'conf/config_dump.yaml'
#推理结果保存位置
infer_outputs_path = 'multi_results'
#确认2 输入文件夹中每一帧的几个输入固定的名字
fix_input_img = 'input_data_'
fix_input_12 = '10_img2lidars_7v_'
fix_input_grid = '01_coords_7v_'
fix_input_zeros = 'zeros_sim_7v_'
#确认3 输出文件夹中每一帧的几个输出固定名字，台架推理默认得到输出名是以output_0.bin output_1.bin 命名
#这里需要对比匹配上，方便后续每一帧推理完成后修改名字跟原始输出文件夹的一致
fix_output_0 = 'all_cls_scores_save_np_'
fix_output_1 = 'all_bbox_preds_save_np_'
fix_output_2 = 'all_rot_cls_save_np_'
fix_output_3 = 'all_rot_offset_save_np_'
#推理脚本命令
cmd_mdc_infer = "bash script/dump_operators_result.sh"


def clear_folder(folder_name):
    for root, dirs, files in os.walk(folder_name):
        for name in files:
            os.remove(os.path.join(root, name))
        for name in dirs:
            os.rmdir(os.path.join(root, name))

#修改config文件里的每一帧的输入路径
def change_inputs_on_yaml(yaml_path, input_img, input_12, input_grid, input_zeros):
    with open(yaml_path, 'r', encoding='utf-8') as f:
        dump_config = yaml.safe_load(f)
        for input_ in dump_config['input']:
            if str(input_['name']) == 'img':
                input_['file'] = input_img
            if str(input_['name']) == '12':
                input_['file'] = input_12
            if str(input_['name']) == 'grid':
                input_['file'] = input_grid
            if str(input_['name']) == 'zeros':
                input_['file'] = input_zeros

    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(dump_config, f, default_flow_style=False, allow_unicode=True)

#确认4 如果模型不同，输入的个数，以及名字有可能也不同，需要参考上面函数的实现，来实现自己模型的修改config
def change_inputs_on_yaml_custom():
    print("to be fixed")

all_input_datas = []
for root, dirs, files in os.walk(file_path):
    for file in files:
        #file = os.path.splitext(file)[0]
        if file.find(fix_input_img) != -1:
            all_input_datas.append(file)

all_suffixs = []
for single_input_data in all_input_datas:
    all_suffixs.append(single_input_data[len(fix_input_img):])
print(len(all_suffixs))

clear_folder(infer_outputs_path)

#确认5 主循环，根据之前确认的几点，调整里面的内容，主要就是根据不同模型输入个数来调整
for single_suffix in all_suffixs:
    input_img = file_path + '/' + fix_input_img + single_suffix
    input_12 = file_path + '/' + fix_input_12 + single_suffix
    input_grid = file_path + '/' + fix_input_grid + single_suffix
    input_zeros = file_path + '/' + fix_input_zeros + single_suffix

    change_inputs_on_yaml(yaml_path, input_img, input_12, input_grid, input_zeros)

    old_output_0 = 'output_0.bin'
    old_output_1 = 'output_1.bin'
    old_output_2 = 'output_2.bin'
    old_output_3 = 'output_3.bin'
    new_output_0 = fix_output_0 + single_suffix
    new_output_1 = fix_output_1 + single_suffix
    new_output_2 = fix_output_2 + single_suffix
    new_output_3 = fix_output_3 + single_suffix
    mv_output_0 = "mv " + old_output_0 + " " + infer_outputs_path + '/' + new_output_0
    mv_output_1 = "mv " + old_output_1 + " " + infer_outputs_path + '/' + new_output_1
    mv_output_2 = "mv " + old_output_2 + " " + infer_outputs_path + '/' + new_output_2
    mv_output_3 = "mv " + old_output_3 + " " + infer_outputs_path + '/' + new_output_3

    os.system(cmd_mdc_infer)
    os.system(mv_output_0)
    os.system(mv_output_1)
    os.system(mv_output_2)
    os.system(mv_output_3)



print("done")
