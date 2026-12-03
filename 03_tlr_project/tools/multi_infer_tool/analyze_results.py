import argparse

if __name__ == "__main__":
    parse = argparse.ArgumentParser(description="it's a script to compare om result with python result.")
    parse.add_argument("--txt", type=str, required=True, help="om result")
    args = parse.parse_args()

    result_txt_path = args.txt
    confirm_txt = []

    # 确认1 根据模型原始output的个数和名字规则来调整下面八个变量
    outputs_0_all_cls_scores_save_np = []
    outputs_1_all_bbox_preds_save_np = []
    outputs_2_all_rot_cls_save_np = []
    outputs_3_all_rot_offset_save_np = []

    output_0 = 'all_cls_scores_save_np'
    output_1 = 'all_bbox_preds_save_np'
    output_2 = 'all_rot_cls_save_np'
    output_3 = 'all_rot_offset_save_np'

    try:
        with open(result_txt_path,"r") as f:
            data = f.readlines()
            for line in data:
                line = line.strip('\n')
                if len(line) != 0:
                    confirm_txt.append(line)
            print("open txt done")
    except Exception as e:
        print("can not find txt", e)

    #确认2 根据确认1的内容 调整下面赋值的逻辑和打印的个数
    for i in range(len(confirm_txt)):
        line = confirm_txt[i]
        if line.startswith('===>>'):
            line_2 = confirm_txt[i+2]
            index_1 = line_2.find('(')
            index_2 = line_2.find(')')
            if index_1 != -1 and index_2 != -1:
                str_number = line_2[index_1 + 1:index_2 - 1]
                one_res = float(str_number)
                if line.find(output_0) != -1:
                    outputs_0_all_cls_scores_save_np.append(one_res)
                if line.find(output_1) != -1:
                    outputs_1_all_bbox_preds_save_np.append(one_res)
                if line.find(output_2) != -1:
                    outputs_2_all_rot_cls_save_np.append(one_res)
                if line.find(output_3) != -1:
                    outputs_3_all_rot_offset_save_np.append(one_res)

    sum = 0.0
    if len(outputs_0_all_cls_scores_save_np) != 0:
        for value in outputs_0_all_cls_scores_save_np:
            sum = sum + value
            res = sum/len(outputs_0_all_cls_scores_save_np)  # to be fixed, when meet equal thing 
        print("all_cls_scores_save_np result is : ", f'{res/100:.2%}')

    sum = 0.0
    if len(outputs_1_all_bbox_preds_save_np) != 0:
        for value in outputs_1_all_bbox_preds_save_np:
            sum = sum + value
            res = sum/len(outputs_1_all_bbox_preds_save_np) # to be fixed, when meet equal thing 
        print("all_bbox_preds_save_np result is : ", f'{res/100:.2%}')

    sum = 0.0
    if len(outputs_2_all_rot_cls_save_np) != 0:
        for value in outputs_2_all_rot_cls_save_np:
            sum = sum + value
            res = sum/len(outputs_2_all_rot_cls_save_np) # to be fixed, when meet equal thing 
        print("all_rot_cls_save_np result is : ", f'{res/100:.2%}')

    sum = 0.0
    if len(outputs_3_all_rot_offset_save_np) != 0:
        for value in outputs_3_all_rot_offset_save_np:
            sum = sum + value
            res = sum/len(outputs_3_all_rot_offset_save_np) # to be fixed, when meet equal thing 
        print("all_rot_offset_save_np result is : ", f'{res/100:.2%}')

