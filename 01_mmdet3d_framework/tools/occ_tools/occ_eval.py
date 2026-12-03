import os
import glob
import numpy as np
import json
import sys

class_names = ["other", "ground", "fence", "roadside", "nature","unmove_obstacle",
               "sidewalk", "vehicle", "ped", "cyclist", "trafficbarrier"]

def eval(results_path, distance_range):
    metric_dict = {}
    for class_idx, class_name in enumerate(class_names):
        metric_dict[class_idx] = {
            'tp': 0,
            'gt_positive': 0,
            'pred_positive': 0,
            'height_loss': 0
        }
    
    for path in glob.glob(f"{results_path}/*"):
        label_gt = np.load(f"{path}/label_gt.npy")[:, distance_range[0]:distance_range[1]]
        label_pred = np.load(f"{path}/label_pred.npy")[:, distance_range[0]:distance_range[1]]
        height_gt = np.load(f"{path}/height_gt.npy")[:, distance_range[0]:distance_range[1]]
        height_pred = np.load(f"{path}/height_pred.npy")[:, distance_range[0]:distance_range[1]]
        
        label_gt = label_gt.reshape(-1)
        label_pred = label_pred.reshape(-1)
        height_gt = height_gt.reshape(-1)
        height_pred = height_pred.reshape(-1)
        
        for class_idx in range(len(class_names)):
            class_mask = (label_gt == class_idx)
            gt_positive = class_mask.sum()
            tp = (label_pred[class_mask] == class_idx).sum() 
            pred_positive = (label_pred == class_idx).sum()
            height_loss = np.abs(height_gt[class_mask] - height_pred[class_mask]).sum()
            
            class_idx = int(class_idx)
            metric_dict[class_idx]['tp'] += int(tp)
            metric_dict[class_idx]['gt_positive'] += int(gt_positive)
            metric_dict[class_idx]['pred_positive'] += int(pred_positive)
            metric_dict[class_idx]['height_loss'] += float(height_loss)
    
    all_num_gt = 0
    for class_idx, class_name in enumerate(class_names):
        tp = metric_dict[class_idx]['tp']
        gt_positive = metric_dict[class_idx]['gt_positive']
        pred_positive = metric_dict[class_idx]['pred_positive']
        height_loss = metric_dict[class_idx]['height_loss']
        
        precision = tp / (pred_positive + 1e-8)
        recall = tp / (gt_positive + 1e-8)
        metric_dict[class_idx]['precision'] = precision
        metric_dict[class_idx]['recall'] = recall
        metric_dict[class_idx]['F1'] = 2 * precision * recall / (precision + recall + 1e-8)
        metric_dict[class_idx]['iou'] = tp / (pred_positive + gt_positive - tp + 1e-8)
        metric_dict[class_idx]['height_loss'] = height_loss / (gt_positive + 1e-8)
        
        if class_idx != 0:
            all_num_gt += gt_positive
        
    mean_prec = 0.0
    mean_recl = 0.0
    mean_F1 = 0.0
    mean_iou = 0.0
    mean_height_loss = 0.0
    for class_idx, class_name in enumerate(class_names):  # all classes
        if class_idx == 0:
            continue
        weight = metric_dict[class_idx]['gt_positive'] / (all_num_gt + 1e-8)
        mean_prec += metric_dict[class_idx]['precision'] * weight
        mean_recl += metric_dict[class_idx]['recall'] * weight
        mean_F1 += metric_dict[class_idx]['F1'] * weight
        mean_iou += metric_dict[class_idx]['iou'] * weight
        mean_height_loss += metric_dict[class_idx]['height_loss'] * weight
    
    return metric_dict, mean_recl, mean_prec, mean_F1, mean_iou, mean_height_loss, all_num_gt

if __name__ == "__main__":
    results_path = sys.argv[1]
    
    distance = [[-64, -30],
                [-30, -10],
                [-10, 0],
                [0, 10],
                [10, 30],
                [30, 50],
                [50, 80],
                [80, 100],
                [100, 120],
                [120, 150],
                [-64, 152]]
    voxel_size = [0.3, 0.3, 8]
    pc_range = [-64.0, -38.4, -3.0, 152.0, 38.4, 5.0]
    
    grid_range = []
    for dis_range in distance:
        start = int((dis_range[0] - pc_range[0]) / voxel_size[0])
        end = int((dis_range[1] - pc_range[0]) / voxel_size[0])
        grid_range.append([start, end])
    
    eval_results = []
    for i, dis_range in enumerate(grid_range):
        metric_dict, mean_recl, mean_prec, mean_F1, mean_iou, mean_height_loss, all_num_gt = eval(results_path, dis_range)
        eval_results.append([metric_dict, mean_recl, mean_prec, mean_F1, mean_iou, mean_height_loss, all_num_gt])
        
        print("distance: {}-{}".format(distance[i][0], distance[i][1]))
        print_str = "\t\tRecall \t Precision \t F1 \t iou \t Height \t gt_positive \n\n"
        for class_idx, class_name in enumerate(class_names):  # all classes
            print_str += "{:<15} {:.4f}\t {:.4f}\t\t {:.4f}\t {:.4f}\t {:.4f}\t\t {}\n".format(
                            class_name, 
                            metric_dict[class_idx]['recall'], 
                            metric_dict[class_idx]['precision'], 
                            metric_dict[class_idx]['F1'],
                            metric_dict[class_idx]['iou'],
                            metric_dict[class_idx]['height_loss'],
                            metric_dict[class_idx]['gt_positive'])
        print_str+="{:<15} {:.4f}\t {:.4f}\t\t {:.4f}\t {:.4f}\t {:.4f}\t\t {}\n".format("mean", mean_recl, mean_prec, mean_F1, mean_iou, mean_height_loss, all_num_gt)
        print(print_str)
    
    print_str = "\t\t   distance \t Recall \t Precision \t F1 \t iou \t Height \t gt_positive\n"
    for class_idx, class_name in enumerate(class_names):
        for i, dis in enumerate(distance):
            metric_dict = eval_results[i][0]
            print_str += "{:<15} {:>5} ~ {:<5}\t {:.4f} \t {:.4f}\t\t {:.4f} \t {:.4f} \t {:.4f}\t\t {}\n".format(
                class_name,
                dis[0], dis[1],
                metric_dict[class_idx]['recall'], 
                metric_dict[class_idx]['precision'], 
                metric_dict[class_idx]['F1'], 
                metric_dict[class_idx]['iou'], 
                metric_dict[class_idx]['height_loss'], 
                metric_dict[class_idx]['gt_positive'])
    print(print_str)
    
    
    # with open("{}/result.txt".format(self.output_dir), 'w') as fp:
    #     fp.writelines(print_str)