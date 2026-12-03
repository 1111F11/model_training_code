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
        
    lf_green_tp = 1e-10
    lf_green_tp_fp = 1e-10
    lf_green_tp_fn = 1e-10
    lf_yellow_tp = 1e-10
    lf_yellow_tp_fp = 1e-10
    lf_yellow_tp_fn = 1e-10
    lf_red_tp = 1e-10
    lf_red_tp_fp = 1e-10
    lf_red_tp_fn = 1e-10
    
    st_green_tp = 1e-10
    st_green_tp_fp = 1e-10
    st_green_tp_fn = 1e-10
    st_yellow_tp = 1e-10
    st_yellow_tp_fp = 1e-10
    st_yellow_tp_fn = 1e-10
    st_red_tp = 1e-10
    st_red_tp_fp = 1e-10
    st_red_tp_fn = 1e-10
    
    ri_green_tp = 1e-10
    ri_green_tp_fp = 1e-10
    ri_green_tp_fn = 1e-10
    ri_yellow_tp = 1e-10
    ri_yellow_tp_fp = 1e-10
    ri_yellow_tp_fn = 1e-10
    ri_red_tp = 1e-10
    ri_red_tp_fp = 1e-10
    ri_red_tp_fn = 1e-10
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
        if line['turn_around_info']['turn_around_label'] != 'ignore':
            if line['turn_around_info']['turn_around_label'] == 'green':
                ta_green_tp_fn += 1
            elif line['turn_around_info']['turn_around_label'] == 'yellow':
                ta_yellow_tp_fn += 1
            elif line['turn_around_info']['turn_around_label'] == 'red':
                ta_red_tp_fn += 1
                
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
        if line['left_info']['left_label'] != 'ignore':
            if line['left_info']['left_label'] == 'green':
                lf_green_tp_fn += 1
            elif line['left_info']['left_label'] == 'yellow':
                lf_yellow_tp_fn += 1
            elif line['left_info']['left_label'] == 'red':
                lf_red_tp_fn += 1
    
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
        if line['straight_info']['straight_label'] != 'ignore':
            if line['straight_info']['straight_label'] == 'green':
                st_green_tp_fn += 1
            elif line['straight_info']['straight_label'] == 'yellow':
                st_yellow_tp_fn += 1
            elif line['straight_info']['straight_label'] == 'red':
                st_red_tp_fn += 1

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
            elif line['right_info']['right_pred_name'] == 'right_empty':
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
            elif line['right_info']['right_label'] == 'right_empty':
                ri_empty_tp_fn += 1
       
    bc_unempty_precision = bc_unempty_tp / bc_unempty_tp_fp
    bc_unempty_recall = bc_unempty_tp / bc_unempty_tp_fn
    bc_unempty_f1 = 2*bc_unempty_precision * bc_unempty_recall / (bc_unempty_precision + bc_unempty_recall)
    print(f"unempty Pass precision:{bc_unempty_precision*100:.2f}%, recall:{bc_unempty_recall*100:.2f}%, F1 score:{bc_unempty_f1*100:.2f}%")
    
    bc_empty_precision = bc_empty_tp / bc_empty_tp_fp
    bc_empty_recall = bc_empty_tp / bc_empty_tp_fn
    bc_empty_f1 = 2*bc_empty_precision * bc_empty_recall / (bc_empty_precision + bc_empty_recall)
    print(f"empty Pass precision:{bc_empty_precision*100:.2f}%, recall:{bc_empty_recall*100:.2f}%, F1 score:{bc_empty_f1*100:.2f}%")

    ta_green_precision = ta_green_tp / ta_green_tp_fp
    ta_green_recall = ta_green_tp / ta_green_tp_fn
    ta_green_f1 = 2*ta_green_precision * ta_green_recall / (ta_green_precision + ta_green_recall)
    print(f"ta green precision:{ta_green_precision*100:.2f}%, recall:{ta_green_recall*100:.2f}%, F1 score:{ta_green_f1*100:.2f}%")

    ta_yellow_precision = ta_yellow_tp / ta_yellow_tp_fp
    ta_yellow_recall = ta_yellow_tp / ta_yellow_tp_fn
    ta_yellow_f1 = 2*ta_yellow_precision * ta_yellow_recall / (ta_yellow_precision + ta_yellow_recall)
    print(f"ta yellow precision:{ta_yellow_precision*100:.2f}%, recall:{ta_yellow_recall*100:.2f}%, F1 score:{ta_yellow_f1*100:.2f}%")

    ta_red_precision = ta_red_tp / ta_red_tp_fp
    ta_red_recall = ta_red_tp / ta_red_tp_fn
    ta_red_f1 = 2*ta_red_precision * ta_red_recall / (ta_red_precision + ta_red_recall)
    print(f"ta red precision:{ta_red_precision*100:.2f}%, recall:{ta_red_recall*100:.2f}%, F1 score:{ta_red_f1*100:.2f}%")

    lf_green_precision = lf_green_tp / lf_green_tp_fp
    lf_green_recall = lf_green_tp / lf_green_tp_fn
    lf_green_f1 = 2*lf_green_precision * lf_green_recall / (lf_green_precision + lf_green_recall)
    print(f"lf green precision:{lf_green_precision*100:.2f}%, recall:{lf_green_recall*100:.2f}%, F1 score:{lf_green_f1*100:.2f}%")

    lf_yellow_precision = lf_yellow_tp / lf_yellow_tp_fp
    lf_yellow_recall = lf_yellow_tp / lf_yellow_tp_fn
    lf_yellow_f1 = 2*lf_yellow_precision * lf_yellow_recall / (lf_yellow_precision + lf_yellow_recall)
    print(f"lf yellow precision:{lf_yellow_precision*100:.2f}%, recall:{lf_yellow_recall*100:.2f}%, F1 score:{lf_yellow_f1*100:.2f}%")

    lf_red_precision = lf_red_tp / lf_red_tp_fp
    lf_red_recall = lf_red_tp / lf_red_tp_fn
    lf_red_f1 = 2*lf_red_precision * lf_red_recall / (lf_red_precision + lf_red_recall)
    print(f"lf red precision:{lf_red_precision*100:.2f}%, recall:{lf_red_recall*100:.2f}%, F1 score:{lf_red_f1*100:.2f}%")

    st_green_precision = st_green_tp / st_green_tp_fp
    st_green_recall = st_green_tp / st_green_tp_fn
    st_green_f1 = 2*st_green_precision * st_green_recall / (st_green_precision + st_green_recall)
    print(f"st green precision:{st_green_precision*100:.2f}%, recall:{st_green_recall*100:.2f}%, F1 score:{st_green_f1*100:.2f}%")

    st_yellow_precision = st_yellow_tp / st_yellow_tp_fp
    st_yellow_recall = st_yellow_tp / st_yellow_tp_fn
    st_yellow_f1 = 2*st_yellow_precision * st_yellow_recall / (st_yellow_precision + st_yellow_recall)
    print(f"st yellow precision:{st_yellow_precision*100:.2f}%, recall:{st_yellow_recall*100:.2f}%, F1 score:{st_yellow_f1*100:.2f}%")

    st_red_precision = st_red_tp / st_red_tp_fp
    st_red_recall = st_red_tp / st_red_tp_fn
    st_red_f1 = 2*st_red_precision * st_red_recall / (st_red_precision + st_red_recall)
    print(f"st red precision:{st_red_precision*100:.2f}%, recall:{st_red_recall*100:.2f}%, F1 score:{st_red_f1*100:.2f}%")

    ri_green_precision = ri_green_tp / ri_green_tp_fp
    ri_green_recall = ri_green_tp / ri_green_tp_fn
    ri_green_f1 = 2*ri_green_precision * ri_green_recall / (ri_green_precision + ri_green_recall)
    print(f"ri green precision:{ri_green_precision*100:.2f}%, recall:{ri_green_recall*100:.2f}%, F1 score:{ri_green_f1*100:.2f}%")

    ri_yellow_precision = ri_yellow_tp / ri_yellow_tp_fp
    ri_yellow_recall = ri_yellow_tp / ri_yellow_tp_fn
    ri_yellow_f1 = 2*ri_yellow_precision * ri_yellow_recall / (ri_yellow_precision + ri_yellow_recall)
    print(f"ri yellow precision:{ri_yellow_precision*100:.2f}%, recall:{ri_yellow_recall*100:.2f}%, F1 score:{ri_yellow_f1*100:.2f}%")

    ri_red_precision = ri_red_tp / ri_red_tp_fp
    ri_red_recall = ri_red_tp / ri_red_tp_fn
    ri_red_f1 = 2*ri_red_precision * ri_red_recall / (ri_red_precision + ri_red_recall)
    print(f"ri red precision:{ri_red_precision*100:.2f}%, recall:{ri_red_recall*100:.2f}%, F1 score:{ri_red_f1*100:.2f}%")

    ri_empty_precision = ri_empty_tp / ri_empty_tp_fp
    ri_empty_recall = ri_empty_tp / ri_empty_tp_fn
    ri_empty_f1 = 2*ri_empty_precision * ri_empty_recall / (ri_empty_precision + ri_empty_recall)
    print(f"ri red precision:{ri_empty_precision*100:.2f}%, recall:{ri_empty_recall*100:.2f}%, F1 score:{ri_empty_f1*100:.2f}%")


