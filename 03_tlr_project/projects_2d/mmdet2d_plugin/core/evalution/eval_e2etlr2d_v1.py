import numpy as np
import math
from mmdet.core.evaluation.bbox_overlaps import bbox_overlaps
from mmdet.core.evaluation.mean_ap import average_precision
from terminaltables import AsciiTable
import mmcv
from mmdet.core.evaluation.class_names import get_classes
from mmcv.utils import print_log
from terminaltables import AsciiTable

def tpfp_HonZon(det_bboxes,
               gt_bboxes,
               gt_bboxes_ignore=None,
               iou_thr=0.5,
               area_ranges=None,
               use_legacy_coordinate=False):

    if not use_legacy_coordinate:
        extra_length = 0.
    else:
        extra_length = 1.

    # an indicator of ignored gts
    gt_ignore_inds = np.concatenate(
        (np.zeros(gt_bboxes.shape[0], dtype=np.bool),
         np.ones(gt_bboxes_ignore.shape[0], dtype=np.bool)))
    # stack gt_bboxes and gt_bboxes_ignore for convenience
    gt_bboxes = np.vstack((gt_bboxes, gt_bboxes_ignore))

    num_dets = det_bboxes.shape[0]
    num_gts = gt_bboxes.shape[0]
    if area_ranges is None:
        area_ranges = [(None, None)]
    num_scales = len(area_ranges)
    # tp and fp are of shape (num_scales, num_dets), each row is tp or fp of
    # a certain scale
    tp = np.zeros((num_scales, num_dets), dtype=np.float32)
    fp = np.zeros((num_scales, num_dets), dtype=np.float32)
    # det_match_gt_ids, shape(num_scales, num_dets), -1表示det没有匹配的gt
    det_match_gt_ids = -(np.ones((num_scales, num_dets), dtype=np.float32))
    # gt_match_det_ids, shape(num_scales, num_gts), -1表示gt没有匹配的det
    gt_match_det_ids = -(np.ones((num_scales, num_gts), dtype=np.float32))
    
    # if there is no gt         bboxes in this image, then all det bboxes
    # within area range are false positives
    if gt_bboxes.shape[0] == 0:
        if area_ranges == [(None, None)]:
            fp[...] = 1
        else:
            det_areas = (
                det_bboxes[:, 2] - det_bboxes[:, 0] + extra_length) * (
                    det_bboxes[:, 3] - det_bboxes[:, 1] + extra_length)
            for i, (min_area, max_area) in enumerate(area_ranges):
                fp[i, (det_areas >= min_area) & (det_areas < max_area)] = 1
        return tp, fp, det_match_gt_ids, gt_match_det_ids
    # 计算每个det和gt之间的iou大小，ious的大小为(num_dets, num_gts)
    ious = bbox_overlaps(det_bboxes, gt_bboxes, use_legacy_coordinate=use_legacy_coordinate)#[detbox_num,gt_num]
    # for each det, the max iou with all gts
    ious_max = ious.max(axis=1)
    # for each det, which gt overlaps most with it
    ious_argmax = ious.argmax(axis=1)
    # sort all dets in descending order by scores
    sort_inds = np.argsort(-det_bboxes[:, 4])
    for k, (min_area, max_area) in enumerate(area_ranges):
        gt_covered = np.zeros(num_gts, dtype=bool)
        # if no area range is specified, gt_area_ignore is all False
        if min_area is None:
            gt_area_ignore = np.zeros_like(gt_ignore_inds, dtype=bool)
        else:
            gt_areas = (gt_bboxes[:, 2] - gt_bboxes[:, 0] + extra_length) * (
                gt_bboxes[:, 3] - gt_bboxes[:, 1] + extra_length)
            gt_area_ignore = (gt_areas < min_area) | (gt_areas >= max_area)
        for i in sort_inds:
            if ious_max[i] >= iou_thr:
                matched_gt = ious_argmax[i]
                if not (gt_ignore_inds[matched_gt] or gt_area_ignore[matched_gt]):
                    if not gt_covered[matched_gt]:
                        gt_covered[matched_gt] = True
                        tp[k, i] = 1
                        det_match_gt_ids[k, i] = matched_gt
                        gt_match_det_ids[k, matched_gt] = i
                    else:
                        fp[k, i] = 1
                # otherwise ignore this detected bbox, tp = 0, fp = 0
            elif min_area is None:
                fp[k, i] = 1
            else:
                bbox = det_bboxes[i, :4]
                area = (bbox[2] - bbox[0] + extra_length) * (
                    bbox[3] - bbox[1] + extra_length)
                if area >= min_area and area < max_area:
                    fp[k, i] = 1

    return tp, fp, det_match_gt_ids, gt_match_det_ids

def get_cls_results_HoZon(det_results, annotations, class_id):
    cls_dets = [img_res[class_id][:, :5] for img_res in det_results] # [num_img,[bbox_num,5[xyxyscore]] ]
    cls_dets_attrs = [img_res[class_id][:, 5:]for img_res in det_results]
    cls_gts = []
    cls_gts_attrs = []
    cls_gts_ignore = []

    for ann in annotations:
        gt_inds = ann['labels'][:, 0] == class_id
        cls_gts.append(ann['bboxes'][gt_inds, :])
        cls_gts_attrs.append(ann['labels'][gt_inds, 1:])
        if ann.get('labels_ignore', None) is not None:
            ignore_inds = ann['label_ignore'][:, 0] == class_id
            cls_gts_ignore.append(ann['bboxes_ignore'][ignore_inds, :])
        else:
            cls_gts_ignore.append(np.empty((0, 4), dtype=np.float32))
    return cls_dets, cls_dets_attrs, cls_gts, cls_gts_attrs, cls_gts_ignore

def eval_map_e2etlr2d_v1(det_results,
                   annotations,
                   scale_ranges=None,
                   iou_thr=0.5,
                   dataset=None,
                   logger=None,
                   tpfp_fn=None,
                   use_legacy_coordinate=False,
                   save_path=None):
  
    assert len(det_results) == len(annotations)
    if not use_legacy_coordinate:
        extra_length = 0.
    else:
        extra_length = 1.

    num_imgs = len(det_results)
    num_scales = len(scale_ranges) if scale_ranges is not None else 1
    num_classes = len(det_results[0])  # positive class num
    area_ranges = ([(rg[0]**2, rg[1]**2) for rg in scale_ranges] 
                   if scale_ranges is not None else None)
    eval_results = []
    # 评测每一个类别
    for i in range(num_classes):
        # get gt and det bboxes of this class
        cls_dets, cls_dets_attrs, cls_gts, cls_gts_attrs, cls_gts_ignore = get_cls_results_HoZon(det_results, annotations, i)
        # choose proper function according to datasets to compute tp and fp
        if tpfp_fn is None:
            tpfp_fn = tpfp_HonZon
        if not callable(tpfp_fn):
            raise ValueError(
                f'tpfp_fn has to be a function or None, but got {tpfp_fn}')

        # compute tp and fp, det_match_gt_ids and gt_match_det_ids for each image with multiple processes
        tp = []
        fp = []
        det_match_gt_ids = []
        gt_match_det_ids = []
        for img_id in range(num_imgs):
            img_tp, img_fp, img_dmt, img_tmd = tpfp_fn(cls_dets[img_id], cls_gts[img_id], cls_gts_ignore[img_id], iou_thr, area_ranges, use_legacy_coordinate)
            tp.append(img_tp)
            fp.append(img_fp)
            det_match_gt_ids.append(img_dmt)
            gt_match_det_ids.append(img_tmd)

        # calculate gt number of each scale
        # ignored gts or gts beyond the specific scale are not counted
        # 整个数据集中该类别的gt数量，按照scales区分
        num_gts = np.zeros(num_scales, dtype=int)
        for j, bbox in enumerate(cls_gts):
            if area_ranges is None:
                num_gts[0] += bbox.shape[0]
            else:
                gt_areas = (bbox[:, 2] - bbox[:, 0] + extra_length) * (
                    bbox[:, 3] - bbox[:, 1] + extra_length)
                for k, (min_area, max_area) in enumerate(area_ranges):
                    num_gts[k] += np.sum((gt_areas >= min_area)
                                         & (gt_areas < max_area))       
        num_dets = np.zeros(num_scales, dtype=int)
        for j, bbox_det in enumerate(cls_dets):
            if area_ranges is None:
                num_dets[0] += bbox.shape[0]
            else:
                det_areas = (bbox_det[:, 2] - bbox_det[:, 0] + extra_length) * (
                    bbox_det[:, 3] - bbox_det[:, 1] + extra_length)
                for k, (min_area, max_area) in enumerate(area_ranges):
                    num_dets[k] += np.sum((det_areas >= min_area)
                                         & (det_areas < max_area))  
                    
        # sort all det bboxes by score, also sort tp and fp
        cls_dets = np.vstack(cls_dets)
        # num_dets = cls_dets.shape[0]
        sort_inds = np.argsort(-cls_dets[:, 4])
        # np.hstack(tp) -> size(num_scales * num_dets)
        tp = np.hstack(tp)[:, sort_inds]
        fp = np.hstack(fp)[:, sort_inds]
        # calculate recall and precision with tp and fp
        tp = np.cumsum(tp, axis=1)
        fp = np.cumsum(fp, axis=1)
        eps = np.finfo(np.float32).eps
        recalls = tp / np.maximum(num_gts[:, np.newaxis], eps)
        precisions = tp / np.maximum((tp + fp), eps)
        # calculate AP
        if scale_ranges is None:
            recalls = recalls[0, :]
            precisions = precisions[0, :]
            num_gts = num_gts.item()
        mode = 'area' if dataset != 'voc07' else '11points'
        ap = average_precision(recalls, precisions, mode)
        eval_results.append({
            'class_id': i,
            'iou_thr': iou_thr,
            'num_gts': num_gts,  # num_scales * 1
            'num_dets': num_dets, # int, num_dets
            'recall': recalls, # num_scales * num_dets
            'precision': precisions, # num_scales * num_dets
            'ap': ap, # num_scales * 1
            'det_match_gt_ids': det_match_gt_ids, # num_imgs * num_scales * num_img_dets
            'gt_match_det_ids': gt_match_det_ids # num_imgs * num_scales * num_img_gts
        })
    if scale_ranges is not None:
        # shape (num_classes, num_scales)
        all_ap = np.vstack([cls_result['ap'] for cls_result in eval_results])
        all_num_gts = np.vstack(
            [cls_result['num_gts'] for cls_result in eval_results])
        mean_ap = [] # num_scales * 1
        for i in range(num_scales):
            if np.any(all_num_gts[:, i] > 0):
                mean_ap.append(all_ap[all_num_gts[:, i] > 0, i].mean())
            else:
                mean_ap.append(0.0)
    else:
        aps = []
        for cls_result in eval_results:
            if cls_result['num_gts'] > 0:
                aps.append(cls_result['ap'])
        mean_ap = np.array(aps).mean().item() if aps else 0.0

    print_map_summary(
        mean_ap, eval_results, dataset, scale_ranges, logger=logger, save_path=save_path)
    return mean_ap, eval_results

def print_map_summary(mean_ap,
                      results,
                      dataset=None,
                      scale_ranges=None,
                      logger=None,
                      save_path=None):
    """Print mAP and results of each class.

    A table will be printed to show the gts/dets/recall/AP of each class and
    the mAP.

    Args:
        mean_ap (float): Calculated from `eval_map()`.
        results (list[dict]): Calculated from `eval_map()`.
        dataset (list[str] | str | None): Dataset name or dataset classes.
        scale_ranges (list[tuple] | None): Range of scales to be evaluated.
        logger (logging.Logger | str | None): The way to print the mAP
            summary. See `mmcv.utils.print_log()` for details. Default: None.
    """

    if logger == 'silent':
        return

    if isinstance(results[0]['ap'], np.ndarray):
        num_scales = len(results[0]['ap'])
    else:
        num_scales = 1

    if scale_ranges is not None:
        assert len(scale_ranges) == num_scales

    num_classes = len(results)

    recalls = np.zeros((num_scales, num_classes), dtype=np.float32)
    precisions = np.zeros((num_scales, num_classes), dtype=np.float32)
    aps = np.zeros((num_scales, num_classes), dtype=np.float32)
    num_gts = np.zeros((num_scales, num_classes), dtype=int)
    num_dets = np.zeros((num_scales, num_classes), dtype=int)

    for i, cls_result in enumerate(results):
        if cls_result['recall'].size > 0:
            recalls[:, i] = np.array(cls_result['recall'], ndmin=2)[:, -1]
        if cls_result['precision'].size >0:
            precisions[:, i] = np.array(cls_result['precision'], ndmin=2)[:, -1]
        aps[:, i] = cls_result['ap']
        # TODO(wdl): 按照img scale划分
        num_gts[:, i] = cls_result['num_gts']
        num_dets[:, i] = cls_result['num_dets']

    if dataset is None:
        label_names = [str(i) for i in range(num_classes)]
    elif mmcv.is_str(dataset):
        label_names = get_classes(dataset)
    else:
        label_names = dataset

    if not isinstance(mean_ap, list):
        mean_ap = [mean_ap]

    header = ['class', 'scale_range', 'gts', 'dets', 'recall', 'precision', 'ap']
    table_data = [header]
    # num_classes+1, 包含每个scale的map
    for i in range(num_classes+1):
        for j in range(num_scales):
            scale = scale_ranges[j]
            if j == num_scales-1:
                scale = 'total'

            if i < num_classes:
                class_name = ''
                if j == 0:
                    class_name = label_names[i]
                row_data = [
                    class_name, f'{scale}', num_gts[j, i], num_dets[j,i],
                    f'{recalls[j, i]:.3f}', f'{precisions[j, i]:.3f}', f'{aps[j, i]:.3f}'
                ]
                table_data.append(row_data)
            else:
                class_name = ''
                if j == 0:
                    class_name = 'mAP'
                table_data.append([class_name, f'{scale}', '', '', '', '', f'{mean_ap[j]:.3f}'])
    table = AsciiTable(table_data)
    print_log('\n' + table.table, logger=logger)

def eval_Tlr2d_Hozon_Attr(det_results,
                    annotations,
                    map_eval_results,
                    scale_ranges=None,
                    dataset=None,
                    logger=None,
                    save_path=None):

    assert len(det_results) == len(annotations)
    num_imgs = len(det_results)
    
    assert len(dataset) == len(det_results[0])
    num_classes = len(dataset)
    
    for class_id in range(num_classes):
        # 获取dets和gts之间的匹配关系, map_eval_results的数据结构
        cls_map_eval_results = map_eval_results[class_id]
        det_match_gt_ids = cls_map_eval_results['det_match_gt_ids'] #num_imgs * num_scales * num_img_dets
        
        cls_dets, cls_dets_attrs, cls_gts, cls_gts_attrs, cls_gts_ignore = get_cls_results_HoZon(det_results, annotations, class_id)
        
        parsed_cls_dets_attrs = parse_Tlr2d_cls_dets(cls_dets_attrs)

    #     # 计算每个类别的corners属性指标
        cls_shape_color_eval_results = eval_Tlr_attrs_HoZon(parsed_cls_dets_attrs, cls_gts_attrs, det_match_gt_ids, scale_ranges)

        if class_id == 0:
            break

    print_Tlr2d_summary(cls_shape_color_eval_results, scale_ranges, logger)

    return  None

color_names = ['Red', 'Yellow', 'Green', 'empty', 'unclear']
shapes_names = ['Turn_right', 'Straight', 'Turn_left', 'Circle', 'Turn_around', 'Allow_through', 'Non_passage', "empty", 'unclear']

def parse_Tlr2d_cls_dets(cls_dets_attrs):
    parsed_cls_dets_attrs = []
    for i in range(len(cls_dets_attrs)):
        per_img_cls_dets_attrs = cls_dets_attrs[i]
        parsed_per_img_cls_dets_attrs = []
        for det_attrs in per_img_cls_dets_attrs:
            # label scores 间隔取相label字段， 
            # shape_label, shape_score, shape_label, shape_score, shape_label, shape_score, 
            # color_label, color_score, color_label, color_score, color_label, color_score
            parsed_per_img_cls_dets_attrs.append(det_attrs[::2]) 
        if len(parsed_per_img_cls_dets_attrs) == 0:
            parsed_cls_dets_attrs.append(np.empty((0, 6), dtype=np.float32))
        else:
            parsed_cls_dets_attrs.append(np.array(parsed_per_img_cls_dets_attrs, dtype=np.float32))
    return parsed_cls_dets_attrs

def eval_Tlr_attrs_HoZon(cls_dets_attrs, cls_gts_attrs, det_match_gt_ids, scale_ranges=None):
    assert len(cls_dets_attrs) == len(cls_gts_attrs)
    num_imgs = len(cls_dets_attrs)
    num_scales = len(scale_ranges) if scale_ranges is not None else 1
    
    shape_1_lamp_precision_list = list([0]*len(shapes_names) for i in range(num_scales))
    shape_2_lamp_precision_list = list([0]*len(shapes_names) for i in range(num_scales))
    shape_3_lamp_precision_list = list([0]*len(shapes_names) for i in range(num_scales))
    color_1_lamp_precision_list = list([0]*len(color_names) for i in range(num_scales))
    color_2_lamp_precision_list = list([0]*len(color_names) for i in range(num_scales))
    color_3_lamp_precision_list = list([0]*len(color_names) for i in range(num_scales))

    shape_1_lamp_recall_list = list([0]*len(shapes_names) for i in range(num_scales))
    shape_2_lamp_recall_list = list([0]*len(shapes_names) for i in range(num_scales))
    shape_3_lamp_recall_list = list([0]*len(shapes_names) for i in range(num_scales))
    color_1_lamp_recall_list = list([0]*len(color_names) for i in range(num_scales))
    color_2_lamp_recall_list = list([0]*len(color_names) for i in range(num_scales))
    color_3_lamp_recall_list = list([0]*len(color_names) for i in range(num_scales))
    
    shape_1_lamp_tp_fp = list([0]*len(shapes_names) for i in range(num_scales))
    shape_1_lamp_tp_fn = list([0]*len(shapes_names) for i in range(num_scales))
    shape_1_lamp_tp = list([0]*len(shapes_names) for i in range(num_scales))

    shape_2_lamp_tp_fp = list([0]*len(shapes_names) for i in range(num_scales))
    shape_2_lamp_tp_fn = list([0]*len(shapes_names) for i in range(num_scales))
    shape_2_lamp_tp = list([0]*len(shapes_names) for i in range(num_scales))

    shape_3_lamp_tp_fp = list([0]*len(shapes_names) for i in range(num_scales))
    shape_3_lamp_tp_fn = list([0]*len(shapes_names) for i in range(num_scales))
    shape_3_lamp_tp = list([0]*len(shapes_names) for i in range(num_scales))

    color_1_lamp_tp_fp = list([0]*len(color_names) for i in range(num_scales))
    color_1_lamp_tp_fn = list([0]*len(color_names) for i in range(num_scales))
    color_1_lamp_tp = list([0]*len(color_names) for i in range(num_scales))

    color_2_lamp_tp_fp = list([0]*len(color_names) for i in range(num_scales))
    color_2_lamp_tp_fn = list([0]*len(color_names) for i in range(num_scales))
    color_2_lamp_tp = list([0]*len(color_names) for i in range(num_scales))

    color_3_lamp_tp_fp = list([0]*len(color_names) for i in range(num_scales))
    color_3_lamp_tp_fn = list([0]*len(color_names) for i in range(num_scales))
    color_3_lamp_tp = list([0]*len(color_names) for i in range(num_scales))

    # 对每一张图进行计算
    for img_id in range(num_imgs):
        # 当前帧的检测结果和真值匹配
        dets_attrs = cls_dets_attrs[img_id]
        gts_attrs = cls_gts_attrs[img_id]
        dmt = det_match_gt_ids[img_id] # num_scales * num_img_dets
        
        # 计算不同图像尺寸大小的障碍物的2D属性指标
        for scale_id in range(num_scales):
            scale_dmt = dmt[scale_id] #num_img_dets
            det_inds = np.array(scale_dmt > -1, dtype=bool)
            gt_inds = np.array(scale_dmt[det_inds], dtype=int)
            scale_dets_attrs = dets_attrs[det_inds] # shape1 shape2 shape3 color1 color2 color3
            scale_gts_attrs = gts_attrs[gt_inds] # shape1 shape2 shape3 color1 color2 color3
            assert np.sum(det_inds) == len(gt_inds)

            #计算tp 和 真值总个数
            for i in range(len(scale_gts_attrs[:,0])):
                if scale_dets_attrs[:,0][i] == scale_gts_attrs[:,0][i]:
                    shape_1_lamp_type = int(scale_dets_attrs[:,0][i])
                    shape_1_lamp_tp[scale_id][shape_1_lamp_type] += 1
            for i in scale_dets_attrs[:,0]:
                shape_1_lamp_type = int(i)
                shape_1_lamp_tp_fp[scale_id][shape_1_lamp_type] += 1
            for i in scale_gts_attrs[:,0]:
                shape_1_lamp_type = int(i)
                shape_1_lamp_tp_fn[scale_id][shape_1_lamp_type] += 1

            for i in range(len(scale_gts_attrs[:,1])):
                if scale_dets_attrs[:,1][i] == scale_gts_attrs[:,1][i]:
                    shape_2_lamp_type = int(scale_dets_attrs[:,1][i])
                    shape_2_lamp_tp[scale_id][shape_2_lamp_type] += 1
            for i in scale_dets_attrs[:,1]:
                shape_2_lamp_type = int(i)
                shape_2_lamp_tp_fp[scale_id][shape_2_lamp_type] += 1
            for i in scale_gts_attrs[:,1]:
                shape_2_lamp_type = int(i)
                shape_2_lamp_tp_fn[scale_id][shape_2_lamp_type] += 1

            for i in range(len(scale_gts_attrs[:,2])):
                if scale_dets_attrs[:,2][i] == scale_gts_attrs[:,2][i]:
                    shape_3_lamp_type = int(scale_dets_attrs[:,2][i])
                    shape_3_lamp_tp[scale_id][shape_3_lamp_type] += 1
            for i in scale_dets_attrs[:,2]:
                shape_3_lamp_type = int(i)
                shape_3_lamp_tp_fp[scale_id][shape_3_lamp_type] += 1
            for i in scale_gts_attrs[:,2]:
                shape_3_lamp_type = int(i)
                shape_3_lamp_tp_fn[scale_id][shape_3_lamp_type] += 1

            for i in range(len(scale_gts_attrs[:,3])):
                if scale_dets_attrs[:,3][i] == scale_gts_attrs[:,3][i]:
                    color_1_lamp_type = int(scale_dets_attrs[:,3][i])
                    color_1_lamp_tp[scale_id][color_1_lamp_type] += 1
            for i in scale_dets_attrs[:,3]:
                color_1_lamp_type = int(i)
                color_1_lamp_tp_fp[scale_id][color_1_lamp_type] += 1
            for i in scale_gts_attrs[:,3]:
                color_1_lamp_type = int(i)
                color_1_lamp_tp_fn[scale_id][color_1_lamp_type] += 1

            for i in range(len(scale_gts_attrs[:,4])):
                if scale_dets_attrs[:,4][i] == scale_gts_attrs[:,4][i]:
                    color_2_lamp_type = int(scale_dets_attrs[:,4][i])
                    color_2_lamp_tp[scale_id][color_2_lamp_type] += 1
            for i in scale_dets_attrs[:,4]:
                color_2_lamp_type = int(i)
                color_2_lamp_tp_fp[scale_id][color_2_lamp_type] += 1
            for i in scale_gts_attrs[:,4]:
                color_2_lamp_type = int(i)
                color_2_lamp_tp_fn[scale_id][color_2_lamp_type] += 1

            for i in range(len(scale_gts_attrs[:,5])):
                if scale_dets_attrs[:,5][i] == scale_gts_attrs[:,5][i]:
                    color_3_lamp_type = int(scale_dets_attrs[:,5][i])
                    color_3_lamp_tp[scale_id][color_3_lamp_type] += 1
            for i in scale_dets_attrs[:,5]:
                color_3_lamp_type = int(i)
                color_3_lamp_tp_fp[scale_id][color_3_lamp_type] += 1
            for i in scale_gts_attrs[:,5]:
                color_3_lamp_type = int(i)
                color_3_lamp_tp_fn[scale_id][color_3_lamp_type] += 1

    def calculate_precision_recall(tp, tp_fp, tp_fn):
        if tp_fp == 0:
            precision = '*'
        else:
            precision = f"{tp / tp_fp:.3f}"

        if tp_fn == 0:
            recall = '*'
        else:
            recall = f"{tp / tp_fn:.3f}"

        return precision, recall

    def format_output(precision, tp_fp, recall, tp_fn):
        precision_str = f"{precision}/{tp_fp}".ljust(15)
        recall_str = f"{recall}/{tp_fn}".ljust(15)
        return f"{precision_str} {recall_str}"

    for scale_id in range(num_scales):
        for i in range(len(shape_1_lamp_tp_fp[scale_id])):
            shape_1_precision, shape_1_recall = calculate_precision_recall(
                shape_1_lamp_tp[scale_id][i], shape_1_lamp_tp_fp[scale_id][i], shape_1_lamp_tp_fn[scale_id][i])
            shape_1_lamp_precision_list[scale_id][i] = f"{shape_1_precision}/{shape_1_lamp_tp_fp[scale_id][i]}"
            shape_1_lamp_recall_list[scale_id][i] = format_output(
                shape_1_precision, shape_1_lamp_tp_fp[scale_id][i], shape_1_recall, shape_1_lamp_tp_fn[scale_id][i])

            shape_2_precision, shape_2_recall = calculate_precision_recall(
                shape_2_lamp_tp[scale_id][i], shape_2_lamp_tp_fp[scale_id][i], shape_2_lamp_tp_fn[scale_id][i])
            shape_2_lamp_precision_list[scale_id][i] = f"{shape_2_precision}/{shape_2_lamp_tp_fp[scale_id][i]}"
            shape_2_lamp_recall_list[scale_id][i] = format_output(
                shape_2_precision, shape_2_lamp_tp_fp[scale_id][i], shape_2_recall, shape_2_lamp_tp_fn[scale_id][i])

            shape_3_precision, shape_3_recall = calculate_precision_recall(
                shape_3_lamp_tp[scale_id][i], shape_3_lamp_tp_fp[scale_id][i], shape_3_lamp_tp_fn[scale_id][i])
            shape_3_lamp_precision_list[scale_id][i] = f"{shape_3_precision}/{shape_3_lamp_tp_fp[scale_id][i]}"
            shape_3_lamp_recall_list[scale_id][i] = format_output(
                shape_3_precision, shape_3_lamp_tp_fp[scale_id][i], shape_3_recall, shape_3_lamp_tp_fn[scale_id][i])

        for i in range(len(color_1_lamp_tp_fp[scale_id])):
            color_1_precision, color_1_recall = calculate_precision_recall(
                color_1_lamp_tp[scale_id][i], color_1_lamp_tp_fp[scale_id][i], color_1_lamp_tp_fn[scale_id][i])
            color_1_lamp_precision_list[scale_id][i] = f"{color_1_precision}/{color_1_lamp_tp_fp[scale_id][i]}"
            color_1_lamp_recall_list[scale_id][i] = format_output(
                color_1_precision, color_1_lamp_tp_fp[scale_id][i], color_1_recall, color_1_lamp_tp_fn[scale_id][i])

            color_2_precision, color_2_recall = calculate_precision_recall(
                color_2_lamp_tp[scale_id][i], color_2_lamp_tp_fp[scale_id][i], color_2_lamp_tp_fn[scale_id][i])
            color_2_lamp_precision_list[scale_id][i] = f"{color_2_precision}/{color_2_lamp_tp_fp[scale_id][i]}"
            color_2_lamp_recall_list[scale_id][i] = format_output(
                color_2_precision, color_2_lamp_tp_fp[scale_id][i], color_2_recall, color_2_lamp_tp_fn[scale_id][i])

            color_3_precision, color_3_recall = calculate_precision_recall(
                color_3_lamp_tp[scale_id][i], color_3_lamp_tp_fp[scale_id][i], color_3_lamp_tp_fn[scale_id][i])
            color_3_lamp_precision_list[scale_id][i] = f"{color_3_precision}/{color_3_lamp_tp_fp[scale_id][i]}"
            color_3_lamp_recall_list[scale_id][i] = format_output(
                color_3_precision, color_3_lamp_tp_fp[scale_id][i], color_3_recall, color_3_lamp_tp_fn[scale_id][i])
            
    cls_2d_attrs_eval_results = {'shape_1_lamp_recall_list': shape_1_lamp_recall_list,
                                 'shape_2_lamp_recall_list': shape_2_lamp_recall_list,
                                 'shape_3_lamp_recall_list': shape_3_lamp_recall_list,
                                 'color_1_lamp_recall_list': color_1_lamp_recall_list,
                                 'color_2_lamp_recall_list': color_2_lamp_recall_list,
                                 'color_3_lamp_recall_list': color_3_lamp_recall_list}
    
    return cls_2d_attrs_eval_results

def print_Tlr2d_summary(results, scale_ranges=None, logger=None, save_path=None):
    num_scales = len(scale_ranges) if scale_ranges is not None else 1

    header = ['class', 'scale_range', 'shape_1_lamp: precision/num  recall/num', 'shape_2: precision/num  recall/num', 'shape: precision/num  recall/num']
    table_data = [header]
    for i in range(len(shapes_names)):
        for j in range(num_scales):
            row_data = [0, 0, 0]
            row_data[0] = results['shape_1_lamp_recall_list'][j][i]
            row_data[1] = results['shape_2_lamp_recall_list'][j][i]
            row_data[2] = results['shape_3_lamp_recall_list'][j][i]
            
            # 添加scale
            row_data.insert(0, f'{scale_ranges[j]}')
            # 添加class
            if j == 0:
                row_data.insert(0, shapes_names[i])
            else:
                row_data.insert(0, '')
            table_data.append(row_data)

    table_shape = AsciiTable(table_data)
    header = ['class', 'scale_range', 'color_1_lamp: precision/num  recall/num', 'color_2_lamp: precision/num  recall/num', 'color_3_lamp: precision/num  recall/num']
    table_data = [header]
    for i in range(len(color_names)):
        for j in range(num_scales):
            row_data = [0, 0, 0]
            row_data[0] = results['color_1_lamp_recall_list'][j][i]
            row_data[1] = results['color_2_lamp_recall_list'][j][i]
            row_data[2] = results['color_3_lamp_recall_list'][j][i]

            # 添加scale
            row_data.insert(0, f'{scale_ranges[j]}')
            # 添加class
            if j == 0:
                row_data.insert(0, color_names[i])
            else:
                row_data.insert(0, '')
            table_data.append(row_data)
    table_color = AsciiTable(table_data)
    print('\n' + table_shape.table)
    print('\n' + table_color.table)