import os 
import numpy as np


def e2etlr_acc(result_jsons):
    data_num_st = 0
    data_num_lf = 0
    st_correct_num = 0
    lf_correct_num = 0
    for line in result_jsons:
        if line['straight_info']['straight_label'] != 'unknown':  
            if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                st_correct_num += 1
            data_num_st += 1
            
        if line['left_info']['left_label'] != 'unknown':
            if line['left_info']['left_pred_name'] == line['left_info']['left_label']:
                lf_correct_num += 1
            data_num_lf += 1
            
    st_acc = st_correct_num/data_num_st * 100
    lf_acc = lf_correct_num/data_num_lf * 100
    print(f'Go Straight accuracy:{st_acc:.2f}%')
    print(f'Left Turn accuracy:{lf_acc:.2f}%')

def e2etlr_precision_recall_f1(result_jsons):
    st_green_tp = 1e-10
    st_grean_tp_fp = 1e-10
    st_green_tp_fn = 1e-10
    st_red_tp = 1e-10
    st_red_tp_fp = 1e-10
    st_red_tp_fn = 1e-10
    st_empty_tp = 1e-10
    st_empty_tp_fp = 1e-10
    st_empty_tp_fn = 1e-10
    
    
    st_green_precision = 1e-10
    st_green_recall = 1e-10
    st_green_f1 = 1e-10
    st_red_precision = 1e-10
    st_red_recall = 1e-10
    st_red_f1 = 1e-10
    
    lf_green_tp = 1e-10
    lf_grean_tp_fp = 1e-10
    lf_green_tp_fn = 1e-10
    lf_red_tp = 1e-10
    lf_red_tp_fp = 1e-10
    lf_red_tp_fn = 1e-10
    lf_empty_tp = 1e-10
    lf_empty_tp_fp = 1e-10
    lf_empty_tp_fn = 1e-10
    
    lf_green_precision = 1e-10
    lf_green_recall = 1e-10
    lf_green_f1 = 1e-10
    lf_red_precision = 1e-10
    lf_red_recall = 1e-10
    lf_red_f1 = 1e-10

    for line in result_jsons:
        if line['straight_info']['straight_label'] != 'unknown':
            if line['straight_info']['straight_pred_name'] == 'allowstraight':
                st_grean_tp_fp += 1
                if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                    st_green_tp += 1
            elif line['straight_info']['straight_pred_name'] == 'unstraight':
                st_red_tp_fp += 1
                if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                    st_red_tp += 1            
            else:
                st_empty_tp_fp += 1
                if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                    st_empty_tp += 1     
        
        if  line['left_info']['left_label'] != 'unknown':
            if line['left_info']['left_pred_name'] == 'allowleft':
                lf_grean_tp_fp += 1
                if line['left_info']['left_pred_name'] == line['left_info']['left_label']:
                    lf_green_tp += 1
            elif line['left_info']['left_pred_name'] == 'unleft':
                lf_red_tp_fp += 1
                if line['left_info']['left_pred_name'] == line['left_info']['left_label']:
                    lf_red_tp += 1  
            else:
                lf_empty_tp_fp += 1
                if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                    lf_empty_tp += 1     

        if line['straight_info']['straight_label'] != 'unknown':
            if line['straight_info']['straight_label'] == 'allowstraight':
                st_green_tp_fn += 1
            if line['straight_info']['straight_label'] == 'unstraight':
                st_red_tp_fn += 1
            else:
                st_empty_tp_fn += 1

        if line['left_info']['left_label'] != 'unknown':
            if line['left_info']['left_label'] == 'allowleft':
                lf_green_tp_fn += 1
            elif line['left_info']['left_label'] == 'unleft':
                lf_red_tp_fn += 1
            else:
                lf_empty_tp_fn += 1
            
    st_green_precision = st_green_tp / st_grean_tp_fp
    st_green_recall = st_green_tp / st_green_tp_fn
    st_green_f1 = 2*st_green_precision * st_green_recall / (st_green_precision + st_green_recall)
    
    st_red_precision = st_red_tp / st_red_tp_fp
    st_red_recall = st_red_tp / st_red_tp_fn
    st_red_f1 = 2 * st_red_precision * st_red_recall / (st_red_precision + st_red_recall)

    st_empty_precision = st_empty_tp / st_empty_tp_fp
    st_empty_recall = st_empty_tp / st_empty_tp_fn
    st_empty_f1 = 2*st_empty_precision * st_empty_recall / (st_empty_precision + st_empty_recall)

    lf_green_precision = lf_green_tp / lf_grean_tp_fp
    lf_green_recall = lf_green_tp / lf_green_tp_fn
    lf_green_f1 = 2* lf_green_precision * lf_green_recall / (lf_green_precision + lf_green_recall)

    lf_red_precision = lf_red_tp / lf_red_tp_fp
    lf_red_recall = lf_red_tp / lf_red_tp_fn
    lf_red_f1 = 2 * lf_red_precision * lf_red_recall / (lf_red_precision + lf_red_recall)

    lf_empty_precision = lf_empty_tp / lf_empty_tp_fp
    lf_empty_recall = lf_empty_tp / lf_empty_tp_fn
    lf_empty_f1 = 2*lf_empty_precision * lf_empty_recall / (lf_empty_precision + lf_empty_recall)

    print(f"Go Straight Pass precision:{st_green_precision*100:.2f}%, recall:{st_green_recall*100:.2f}%, F1 score:{st_green_f1*100:.2f}%")
    print(f"Go Straight Stop precision:{st_red_precision*100:.2f}%, recall:{st_red_recall*100:.2f}%, F1 score:{st_red_f1*100:.2f}%")
    print(f"Go Straight Empty precision:{st_empty_precision*100:.2f}%, recall:{st_empty_recall*100:.2f}%, F1 score:{st_empty_f1*100:.2f}%")

    print(f"Left Turn Pass precision:{lf_green_precision*100:.2f}%, recall:{lf_green_recall*100:.2f}%, F1 score:{lf_green_f1*100:.2f}%")
    print(f"Left Turn Stop precision:{lf_red_precision*100:.2f}%, recall:{lf_red_recall*100:.2f}%, F1 score:{lf_red_f1*100:.2f}%")
    print(f"Left Turn Empty precision:{lf_empty_precision*100:.2f}%, recall:{lf_empty_recall*100:.2f}%, F1 score:{lf_empty_f1*100:.2f}%\n")

    