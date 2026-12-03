import os 
import numpy as np


def e2etlr_acc(result_jsons):
    data_num_bc= 1e-10
    data_num_ta= 1e-10
    data_num_lf= 1e-10
    data_num_st= 1e-10
    data_num_ri= 1e-10

    bc_correct_num= 1e-10
    ta_correct_num= 1e-10
    lf_correct_num= 1e-10
    st_correct_num= 1e-10
    ri_correct_num= 1e-10

    for line in result_jsons:
        if line['broadcategory_info']['broadcategory_label'] != 'ignore':  
            if line['broadcategory_info']['broadcategory_pred_name'] == line['broadcategory_info']['broadcategory_label']:
                bc_correct_num += 1
            data_num_bc += 1
            
        if line['turn_around_info']['turn_around_label'] != 'ignore':
            if line['turn_around_info']['turn_around_pred_name'] == line['turn_around_info']['turn_around_label']:
                ta_correct_num += 1
            data_num_ta += 1
            
        if line['left_info']['left_label'] != 'ignore':  
            if line['left_info']['left_pred_name'] == line['left_info']['left_label']:
                lf_correct_num += 1
            data_num_lf += 1
            
        if line['straight_info']['straight_label'] != 'ignore':
            if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                st_correct_num += 1
            data_num_st += 1
        
        if line['right_info']['right_label'] != 'ignore':  
            if line['right_info']['right_pred_name'] == line['right_info']['right_label']:
                ri_correct_num += 1
            data_num_ri += 1
        
    data_num_bc = max(data_num_bc, 1)
    data_num_ta = max(data_num_ta, 1)
    data_num_lf = max(data_num_lf, 1)
    data_num_st = max(data_num_st, 1)
    data_num_ri = max(data_num_ri, 1)
    
    bc_acc = bc_correct_num/data_num_bc * 100
    ta_acc = ta_correct_num/data_num_ta * 100
    lf_acc = lf_correct_num/data_num_lf * 100
    st_acc = st_correct_num/data_num_st * 100
    ri_acc = ri_correct_num/data_num_ri * 100
    print(f'broadcategory accuracy:{bc_acc:.2f}%, bc_correct_num:{bc_correct_num}, data_num_bc:{data_num_bc}')
    print(f'turn_around accuracy:{ta_acc:.2f}%, ta_correct_num:{ta_correct_num}, data_num_ta:{data_num_ta}')
    print(f'left accuracy:{lf_acc:.2f}%, lf_correct_num:{lf_correct_num}, data_num_lf:{data_num_lf}')
    print(f'straight accuracy:{st_acc:.2f}%, st_correct_num:{st_correct_num}, data_num_st:{data_num_st}')
    print(f'right accuracy:{ri_acc:.2f}%, ri_correct_num:{ri_correct_num}, data_num_ri:{data_num_ri}')

def e2etlr_precision_recall_f1(result_jsons):
    bc_unempty_tp = 1e-10
    bc_unempty_tp_fp = 1e-10
    bc_unempty_tp_fn = 1e-10
    bc_empty_tp = 1e-10
    bc_empty_tp_fp = 1e-10
    bc_empty_tp_fn = 1e-10
    
    ta_green_tp = 1e-10
    ta_green_tp_fp = 1e-10
    ta_green_tp_fn = 1e-10
    ta_yellow_tp = 1e-10
    ta_yellow_tp_fp = 1e-10
    ta_yellow_tp_fn = 1e-10
    ta_red_tp = 1e-10
    ta_red_tp_fp = 1e-10
    ta_red_tp_fn = 1e-10
    ta_empty_tp = 1e-10
    ta_empty_tp_fp = 1e-10
    ta_empty_tp_fn = 1e-10

    lf_green_tp = 1e-10
    lf_green_tp_fp = 1e-10
    lf_green_tp_fn = 1e-10
    lf_yellow_tp = 1e-10
    lf_yellow_tp_fp = 1e-10
    lf_yellow_tp_fn = 1e-10
    lf_red_tp = 1e-10
    lf_red_tp_fp = 1e-10
    lf_red_tp_fn = 1e-10
    lf_empty_tp = 1e-10
    lf_empty_tp_fp = 1e-10
    lf_empty_tp_fn = 1e-10
    
    st_green_tp = 1e-10
    st_green_tp_fp = 1e-10
    st_green_tp_fn = 1e-10
    st_yellow_tp = 1e-10
    st_yellow_tp_fp = 1e-10
    st_yellow_tp_fn = 1e-10
    st_red_tp = 1e-10
    st_red_tp_fp = 1e-10
    st_red_tp_fn = 1e-10
    st_empty_tp = 1e-10
    st_empty_tp_fp = 1e-10
    st_empty_tp_fn = 1e-10

    ri_green_tp = 1e-10
    ri_green_tp_fp = 1e-10
    ri_green_tp_fn = 1e-10
    ri_yellow_tp = 1e-10
    ri_yellow_tp_fp = 1e-10
    ri_yellow_tp_fn = 1e-10
    ri_red_tp = 1e-10
    ri_red_tp_fp = 1e-10
    ri_red_tp_fn = 1e-10
    ri_inside_empty_tp = 1e-10
    ri_inside_empty_tp_fp = 1e-10
    ri_inside_empty_tp_fn = 1e-10
    ri_empty_tp = 1e-10
    ri_empty_tp_fp = 1e-10
    ri_empty_tp_fn = 1e-10
    
    for line in result_jsons:
        # broadcategory
        if line['broadcategory_info']['broadcategory_label'] != 'ignore':
            if line['broadcategory_info']['broadcategory_pred_name'] == 'unempty':
                bc_unempty_tp_fp += 1
                if line['broadcategory_info']['broadcategory_pred_name'] == line['broadcategory_info']['broadcategory_label']:
                    bc_unempty_tp += 1
            elif line['broadcategory_info']['broadcategory_pred_name'] == 'empty':
                bc_empty_tp_fp += 1
                if line['broadcategory_info']['broadcategory_pred_name'] == line['broadcategory_info']['broadcategory_label']:
                    bc_empty_tp += 1                  
        if line['broadcategory_info']['broadcategory_label'] != 'ignore':
            if line['broadcategory_info']['broadcategory_label'] == 'unempty':
                bc_unempty_tp_fn += 1
            elif line['broadcategory_info']['broadcategory_label'] == 'empty':
                bc_empty_tp_fn += 1
                
        # turn around
        if line['turn_around_info']['turn_around_label'] != 'ignore':
            if line['turn_around_info']['turn_around_pred_name'] == 'green':
                ta_green_tp_fp += 1
                if line['turn_around_info']['turn_around_pred_name'] == line['turn_around_info']['turn_around_label']:
                    ta_green_tp += 1
            elif line['turn_around_info']['turn_around_pred_name'] == 'yellow':
                ta_yellow_tp_fp += 1
                if line['turn_around_info']['turn_around_pred_name'] == line['turn_around_info']['turn_around_label']:
                    ta_yellow_tp += 1            
            elif line['turn_around_info']['turn_around_pred_name'] == 'red':
                ta_red_tp_fp += 1
                if line['turn_around_info']['turn_around_pred_name'] == line['turn_around_info']['turn_around_label']:
                    ta_red_tp += 1
            elif line['turn_around_info']['turn_around_pred_name'] == 'ta_empty':
                ta_empty_tp_fp += 1
                if line['turn_around_info']['turn_around_pred_name'] == line['turn_around_info']['turn_around_label']:
                    ta_empty_tp += 1
        
        if line['turn_around_info']['turn_around_label'] != 'ignore':
            if line['turn_around_info']['turn_around_label'] == 'green':
                ta_green_tp_fn += 1
            elif line['turn_around_info']['turn_around_label'] == 'yellow':
                ta_yellow_tp_fn += 1
            elif line['turn_around_info']['turn_around_label'] == 'red':
                ta_red_tp_fn += 1
            elif line['turn_around_info']['turn_around_label'] == 'ta_empty':
                ta_empty_tp_fn += 1
                
        # left
        if line['left_info']['left_label'] != 'ignore':
            if line['left_info']['left_pred_name'] == 'green':
                lf_green_tp_fp += 1
                if line['left_info']['left_pred_name'] == line['left_info']['left_label']:
                    lf_green_tp += 1
            elif line['left_info']['left_pred_name'] == 'yellow':
                lf_yellow_tp_fp += 1
                if line['left_info']['left_pred_name'] == line['left_info']['left_label']:
                    lf_yellow_tp += 1            
            elif line['left_info']['left_pred_name'] == 'red':
                lf_red_tp_fp += 1
                if line['left_info']['left_pred_name'] == line['left_info']['left_label']:
                    lf_red_tp += 1  
            elif line['left_info']['left_pred_name'] == 'lf_empty':
                lf_empty_tp_fp += 1
                if line['left_info']['left_pred_name'] == line['left_info']['left_label']:
                    lf_empty_tp += 1  

        if line['left_info']['left_label'] != 'ignore':
            if line['left_info']['left_label'] == 'green':
                lf_green_tp_fn += 1
            elif line['left_info']['left_label'] == 'yellow':
                lf_yellow_tp_fn += 1
            elif line['left_info']['left_label'] == 'red':
                lf_red_tp_fn += 1
            elif line['left_info']['left_label'] == 'lf_empty':
                lf_empty_tp_fn += 1
    
        # straight
        if line['straight_info']['straight_label'] != 'ignore':
            if line['straight_info']['straight_pred_name'] == 'green':
                st_green_tp_fp += 1
                if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                    st_green_tp += 1
            elif line['straight_info']['straight_pred_name'] == 'yellow':
                st_yellow_tp_fp += 1
                if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                    st_yellow_tp += 1            
            elif line['straight_info']['straight_pred_name'] == 'red':
                st_red_tp_fp += 1
                if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                    st_red_tp += 1
            elif line['straight_info']['straight_pred_name'] == 'st_empty':
                st_empty_tp_fp += 1
                if line['straight_info']['straight_pred_name'] == line['straight_info']['straight_label']:
                    st_empty_tp += 1

        if line['straight_info']['straight_label'] != 'ignore':
            if line['straight_info']['straight_label'] == 'green':
                st_green_tp_fn += 1
            elif line['straight_info']['straight_label'] == 'yellow':
                st_yellow_tp_fn += 1
            elif line['straight_info']['straight_label'] == 'red':
                st_red_tp_fn += 1
            elif line['straight_info']['straight_label'] == 'st_empty':
                st_empty_tp_fn += 1

        # # right
        if line['right_info']['right_label'] != 'ignore':
            if line['right_info']['right_pred_name'] == 'green':
                ri_green_tp_fp += 1
                if line['right_info']['right_pred_name'] == line['right_info']['right_label']:
                    ri_green_tp += 1
            elif line['right_info']['right_pred_name'] == 'yellow':
                ri_yellow_tp_fp += 1
                if line['right_info']['right_pred_name'] == line['right_info']['right_label']:
                    ri_yellow_tp += 1            
            elif line['right_info']['right_pred_name'] == 'red':
                ri_red_tp_fp += 1
                if line['right_info']['right_pred_name'] == line['right_info']['right_label']:
                    ri_red_tp += 1   
            elif line['right_info']['right_pred_name'] == 'ri_inside_empty':
                ri_inside_empty_tp_fp += 1
                if line['right_info']['right_pred_name'] == line['right_info']['right_label']:
                    ri_inside_empty_tp += 1  
            elif line['right_info']['right_pred_name'] == 'ri_empty':
                ri_empty_tp_fp += 1
                if line['right_info']['right_pred_name'] == line['right_info']['right_label']:
                    ri_empty_tp += 1  

        if line['right_info']['right_label'] != 'ignore':
            if line['right_info']['right_label'] == 'green':
                ri_green_tp_fn += 1
            elif line['right_info']['right_label'] == 'yellow':
                ri_yellow_tp_fn += 1
            elif line['right_info']['right_label'] == 'red':
                ri_red_tp_fn += 1
            elif line['right_info']['right_label'] == 'ri_inside_empty':
                ri_inside_empty_tp_fn += 1
            elif line['right_info']['right_label'] == 'ri_empty':
                ri_empty_tp_fn += 1
    
    bc_unempty_precision = bc_unempty_tp / bc_unempty_tp_fp
    bc_unempty_recall = bc_unempty_tp / bc_unempty_tp_fn
    bc_unempty_f1 = 2*bc_unempty_precision * bc_unempty_recall / (bc_unempty_precision + bc_unempty_recall)
    
    bc_empty_precision = bc_empty_tp / bc_empty_tp_fp
    bc_empty_recall = bc_empty_tp / bc_empty_tp_fn
    bc_empty_f1 = 2*bc_empty_precision * bc_empty_recall / (bc_empty_precision + bc_empty_recall)

    ta_green_precision = ta_green_tp / ta_green_tp_fp
    ta_green_recall = ta_green_tp / ta_green_tp_fn
    ta_green_f1 = 2*ta_green_precision * ta_green_recall / (ta_green_precision + ta_green_recall)

    ta_yellow_precision = ta_yellow_tp / ta_yellow_tp_fp
    ta_yellow_recall = ta_yellow_tp / ta_yellow_tp_fn
    ta_yellow_f1 = 2*ta_yellow_precision * ta_yellow_recall / (ta_yellow_precision + ta_yellow_recall)

    ta_red_precision = ta_red_tp / ta_red_tp_fp
    ta_red_recall = ta_red_tp / ta_red_tp_fn
    ta_red_f1 = 2*ta_red_precision * ta_red_recall / (ta_red_precision + ta_red_recall)

    ta_empty_precision = ta_empty_tp / ta_empty_tp_fp
    ta_empty_recall = ta_empty_tp / ta_empty_tp_fn
    ta_empty_f1 = 2*ta_empty_precision * ta_empty_recall / (ta_empty_precision + ta_empty_recall)

    lf_green_precision = lf_green_tp / lf_green_tp_fp
    lf_green_recall = lf_green_tp / lf_green_tp_fn
    lf_green_f1 = 2*lf_green_precision * lf_green_recall / (lf_green_precision + lf_green_recall)

    lf_yellow_precision = lf_yellow_tp / lf_yellow_tp_fp
    lf_yellow_recall = lf_yellow_tp / lf_yellow_tp_fn
    lf_yellow_f1 = 2*lf_yellow_precision * lf_yellow_recall / (lf_yellow_precision + lf_yellow_recall)

    lf_red_precision = lf_red_tp / lf_red_tp_fp
    lf_red_recall = lf_red_tp / lf_red_tp_fn
    lf_red_f1 = 2*lf_red_precision * lf_red_recall / (lf_red_precision + lf_red_recall)

    lf_empty_precision = lf_empty_tp / lf_empty_tp_fp
    lf_empty_recall = lf_empty_tp / lf_empty_tp_fn
    lf_empty_f1 = 2*lf_empty_precision * lf_empty_recall / (lf_empty_precision + lf_empty_recall)

    st_green_precision = st_green_tp / st_green_tp_fp
    st_green_recall = st_green_tp / st_green_tp_fn
    st_green_f1 = 2*st_green_precision * st_green_recall / (st_green_precision + st_green_recall)

    st_yellow_precision = st_yellow_tp / st_yellow_tp_fp
    st_yellow_recall = st_yellow_tp / st_yellow_tp_fn
    st_yellow_f1 = 2*st_yellow_precision * st_yellow_recall / (st_yellow_precision + st_yellow_recall)

    st_red_precision = st_red_tp / st_red_tp_fp
    st_red_recall = st_red_tp / st_red_tp_fn
    st_red_f1 = 2*st_red_precision * st_red_recall / (st_red_precision + st_red_recall)

    st_empty_precision = st_empty_tp / st_empty_tp_fp
    st_empty_recall = st_empty_tp / st_empty_tp_fn
    st_empty_f1 = 2*st_empty_precision * st_empty_recall / (st_empty_precision + st_empty_recall)

    ri_green_precision = ri_green_tp / ri_green_tp_fp
    ri_green_recall = ri_green_tp / ri_green_tp_fn
    ri_green_f1 = 2*ri_green_precision * ri_green_recall / (ri_green_precision + ri_green_recall)

    ri_yellow_precision = ri_yellow_tp / ri_yellow_tp_fp
    ri_yellow_recall = ri_yellow_tp / ri_yellow_tp_fn
    ri_yellow_f1 = 2*ri_yellow_precision * ri_yellow_recall / (ri_yellow_precision + ri_yellow_recall)

    ri_red_precision = ri_red_tp / ri_red_tp_fp
    ri_red_recall = ri_red_tp / ri_red_tp_fn
    ri_red_f1 = 2*ri_red_precision * ri_red_recall / (ri_red_precision + ri_red_recall)

    ri_inside_empty_precision = ri_inside_empty_tp / ri_inside_empty_tp_fp
    ri_inside_empty_recall = ri_inside_empty_tp / ri_inside_empty_tp_fn
    ri_inside_empty_f1 = 2*ri_inside_empty_precision * ri_inside_empty_recall / (ri_inside_empty_precision + ri_inside_empty_recall)

    ri_empty_precision = ri_empty_tp / ri_empty_tp_fp
    ri_empty_recall = ri_empty_tp / ri_empty_tp_fn
    ri_empty_f1 = 2*ri_empty_precision * ri_empty_recall / (ri_empty_precision + ri_empty_recall)

    result = {
        'bc_unempty_info': [bc_unempty_precision, bc_unempty_recall, bc_unempty_f1, bc_unempty_tp_fn],
        'bc_empty_info': [bc_empty_precision, bc_empty_recall, bc_empty_f1, bc_empty_tp_fn],

        'ta_green_info': [ta_green_precision, ta_green_recall, ta_green_f1, ta_green_tp_fn],
        'ta_yellow_info': [ta_yellow_precision, ta_yellow_recall, ta_yellow_f1, ta_yellow_tp_fn],
        'ta_red_info': [ta_red_precision, ta_red_recall, ta_red_f1, ta_red_tp_fn],
        'ta_empty_info': [ta_empty_precision, ta_empty_recall, ta_empty_f1, ta_empty_tp_fn],

        'lf_green_info': [lf_green_precision, lf_green_recall, lf_green_f1, lf_green_tp_fn],
        'lf_yellow_info': [lf_yellow_precision, lf_yellow_recall, lf_yellow_f1, lf_yellow_tp_fn],
        'lf_red_info': [lf_red_precision, lf_red_recall, lf_red_f1, lf_red_tp_fn],
        'lf_empty_info': [lf_empty_precision, lf_empty_recall, lf_empty_f1, lf_empty_tp_fn],


        'st_green_info': [st_green_precision, st_green_recall, st_green_f1, st_green_tp_fn],
        'st_yellow_info': [st_yellow_precision, st_yellow_recall, st_yellow_f1, st_yellow_tp_fn],
        'st_red_info': [st_red_precision, st_red_recall, st_red_f1, st_red_tp_fn],
        'st_empty_info': [st_empty_precision, st_empty_recall, st_empty_f1, st_empty_tp_fn],

        'ri_green_info': [ri_green_precision, ri_green_recall, ri_green_f1, ri_green_tp_fn],
        'ri_yellow_info': [ri_yellow_precision, ri_yellow_recall, ri_yellow_f1, ri_yellow_tp_fn],
        'ri_red_info': [ri_red_precision, ri_red_recall, ri_red_f1, ri_red_tp_fn],
        'ri_inside_empty_info': [ri_inside_empty_precision, ri_inside_empty_recall, ri_inside_empty_f1, ri_inside_empty_tp_fn],
        'ri_empty_info': [ri_empty_precision, ri_empty_recall, ri_empty_f1, ri_empty_tp_fn],
        }
    
    for key, value in result.items():
        precision, recall, f1, tp_fn = value
        print(f"{key}: Precision: {precision}  Recall: {recall}  F1 Score: {f1}  num: {tp_fn}")

