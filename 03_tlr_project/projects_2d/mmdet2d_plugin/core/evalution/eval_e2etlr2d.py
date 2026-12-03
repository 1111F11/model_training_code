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
    """计算一张图的检测结果的tp或者fp.

    Args:
        det_bbox (ndarray): Detected bboxes of this image, of shape (m, x).
        gt_bboxes (ndarray): GT bboxes of this image, of shape (n, x).
        gt_bboxes_ignore (ndarray): Ignored gt bboxes of this image,
            of shape (k, x). Default: None
        iou_thr (float): IoU threshold to be considered as matched.
            Default: 0.5.
        area_ranges (list[tuple] | None): Range of bbox areas to be
            evaluated, in the format [(min1, max1), (min2, max2), ...].
            Default: None.
        use_legacy_coordinate (bool): Whether to use coordinate system in
            mmdet v1.x. which means width, height should be
            calculated as 'x2 - x1 + 1` and 'y2 - y1 + 1' respectively.
            Default: False.

    Returns:
        tuple[np.ndarray]: (tp, fp, det_match_gt_ids, gt_matc_det_ids) tp, fp, whose elements are 0 and 1. The shape of
            each array is (num_scales, m). The shape of det_match_gt_ids is (num_scales, m), The shape of gt_match_det_ids
            if (num_scales, n)
        tp: num_scales * num_img_dets
        fp: num_scales * num_img_dets
        det_match_gt_ids: num_scales * num_img_dets
        gt_match_det_ids: num_scales * num_img_gts(num_img_gt + num_img_ignore_gt)
    """
    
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
    """
    get det results and gt information of a certain class
    
    Args:
        
    Returns:
        tuple(list[np.ndarray])
        tuple: detected bboxes, detected corners, gt bboxes, ignored gt bboxes, gt corners
        cls_dets: num_imgs * num_per_img_cls_dets * 5(x, y, x, y, score)
        cls_dets_corners:: num_imgs * num_per_img_cls_dets * 21 (corner_flag,corner_points_xy)
        cls_gts: num_imgs * num_per_img_cls_gts * 4(x,y,x,y)
        cls_gts_corners: num_imgs * num_per_img_cls_gts * 14
        cls_gts_ignore:
    """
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

def eval_map_e2etlr2d(det_results,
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



