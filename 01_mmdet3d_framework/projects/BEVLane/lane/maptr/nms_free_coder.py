import torch

from mmdet.models.task_modules import BaseBBoxCoder
from mmdet3d.registry import TASK_UTILS
from projects.BEVLane.lane.other_utils.normalize import normalize_2d_bbox, normalize_2d_pts, denormalize_2d_bbox, denormalize_2d_pts
import cv2
@TASK_UTILS.register_module()
class NMSFreeCoder(BaseBBoxCoder):
    """Bbox coder for NMS-free detector.
    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10):
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):

        pass

    def decode_single(self, cls_scores, bbox_preds):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        max_num = self.max_num

        cls_scores = cls_scores.sigmoid()
        scores, indexs = cls_scores.view(-1).topk(max_num)
        labels = indexs % self.num_classes
        bbox_index = indexs // self.num_classes
        bbox_preds = bbox_preds[bbox_index]
       
        final_box_preds = denormalize_bbox(bbox_preds, self.pc_range)   
        final_scores = scores 
        final_preds = labels 

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
            tmp_score = self.score_threshold
            while thresh_mask.sum() == 0:
                tmp_score *= 0.9
                if tmp_score < 0.01:
                    thresh_mask = final_scores > -1
                    break
                thresh_mask = final_scores >= tmp_score

        if self.post_center_range is not None:
            self.post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            mask = (final_box_preds[..., :3] >=
                    self.post_center_range[:3]).all(1)
            mask &= (final_box_preds[..., :3] <=
                     self.post_center_range[3:]).all(1)

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]

            labels = final_preds[mask]
            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict

    def decode(self, preds_dicts):
        """Decode bboxes.
        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]
        
        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(self.decode_single(all_cls_scores[i], all_bbox_preds[i]))
        return predictions_list


@TASK_UTILS.register_module()
class MapTRNMSFreeCoder(BaseBBoxCoder):
    """Bbox coder for NMS-free detector.
    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10):
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):

        pass

    def decode_single(self, cls_scores, bbox_preds, pts_preds):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            pts_preds (Tensor):
                Shape [num_query, fixed_num_pts, 2]
        Returns:
            list[dict]: Decoded boxes.
        """
        max_num = self.max_num

        cls_scores = cls_scores.sigmoid()
        scores, indexs = cls_scores.view(-1).topk(max_num)
        labels = indexs % self.num_classes
        bbox_index = indexs // self.num_classes
        bbox_preds = bbox_preds[bbox_index]
        pts_preds = pts_preds[bbox_index]
       
        final_box_preds = denormalize_2d_bbox(bbox_preds, self.pc_range) 
        final_pts_preds = denormalize_2d_pts(pts_preds, self.pc_range) #num_q,num_p,2
        # final_box_preds = bbox_preds 
        final_scores = scores 
        final_preds = labels 

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
            tmp_score = self.score_threshold
            while thresh_mask.sum() == 0:
                tmp_score *= 0.9
                if tmp_score < 0.01:
                    thresh_mask = final_scores > -1
                    break
                thresh_mask = final_scores >= tmp_score

        if self.post_center_range is not None:
            self.post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            # mask = (final_box_preds[..., :4] >=
            #         self.post_center_range[:4]).all(1)
            # mask &= (final_box_preds[..., :4] <=
            #          self.post_center_range[4:]).all(1)

            mask = (final_box_preds[..., :2] >=
                    self.post_center_range[:2]).all(1)
            # mask &= (final_box_preds[..., :2] <=
            #          self.post_center_range[2]).all(1)

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            pts = final_pts_preds[mask]
            labels = final_preds[mask]
            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels,
                'pts': pts,
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict

    def decode(self, preds_dicts):
        """Decode bboxes.
        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]
        all_pts_preds = preds_dicts['all_pts_preds'][-1]
        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(self.decode_single(all_cls_scores[i], all_bbox_preds[i],all_pts_preds[i]))
        return predictions_list


@TASK_UTILS.register_module()
class MapTRNMSFreeCoderAttribute(MapTRNMSFreeCoder):
    """Bbox coder for NMS-free detector.
    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10):
        super().__init__(pc_range, voxel_size, post_center_range, max_num, score_threshold, num_classes)

    def decode_single(self, cls_scores, cls_scores_lane_shape, cls_scores_lane_color, bbox_preds, pts_preds):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            pts_preds (Tensor):
                Shape [num_query, fixed_num_pts, 2]
        Returns:
            list[dict]: Decoded boxes.
        """
        max_num = self.max_num

        cls_scores = cls_scores.sigmoid()
        cls_scores_lane_shape = cls_scores_lane_shape.sigmoid()
        cls_scores_lane_color = cls_scores_lane_color.sigmoid()

        scores, indexs = cls_scores.view(-1).topk(max_num)
        labels = indexs % self.num_classes
        bbox_index = indexs // self.num_classes
        bbox_preds = bbox_preds[bbox_index]
        pts_preds = pts_preds[bbox_index]

        scores_lane_shape, labels_lane_shape = cls_scores_lane_shape.max(1)
        scores_lane_shape, labels_lane_shape = scores_lane_shape[bbox_index], labels_lane_shape[bbox_index]
        scores_lane_color, labels_lane_color = cls_scores_lane_color.max(1)
        scores_lane_color, labels_lane_color = scores_lane_color[bbox_index], labels_lane_color[bbox_index]


        final_box_preds = denormalize_2d_bbox(bbox_preds, self.pc_range) 
        final_pts_preds = denormalize_2d_pts(pts_preds, self.pc_range) #num_q,num_p,2
        # final_box_preds = bbox_preds 
        final_scores = scores 
        final_preds = labels 

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
            tmp_score = self.score_threshold
            while thresh_mask.sum() == 0:
                tmp_score *= 0.9
                if tmp_score < 0.01:
                    thresh_mask = final_scores > -1
                    break
                thresh_mask = final_scores >= tmp_score

        if self.post_center_range is not None:
            self.post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            # mask = (final_box_preds[..., :4] >=
            #         self.post_center_range[:4]).all(1)
            # mask &= (final_box_preds[..., :4] <=
            #          self.post_center_range[4:]).all(1)

            mask = (final_box_preds[..., :4] >=
                    self.post_center_range[:2].repeat(2)).all(1)
            mask &= (final_box_preds[..., :4] <=
                     self.post_center_range[3:5].repeat(2)).all(1)
            
            # mask = (final_box_preds[..., :2] >=
            #         self.post_center_range[:2]).all(1)
            # mask &= (final_box_preds[..., :2] <=
            #          self.post_center_range[2]).all(1)

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            pts = final_pts_preds[mask]
            labels = final_preds[mask]

            scores_lane_shape = scores_lane_shape[mask]
            labels_lane_shape = labels_lane_shape[mask]
            scores_lane_color = scores_lane_color[mask]
            labels_lane_color = labels_lane_color[mask]

            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels,
                'scores_lane_shape': scores_lane_shape,
                'labels_lane_shape': labels_lane_shape,
                'scores_lane_color': scores_lane_color,
                'labels_lane_color': labels_lane_color,
                'pts': pts,
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict
    
    def decode(self, preds_dicts):
        """Decode bboxes.
        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        
        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]
        all_pts_preds = preds_dicts['all_pts_preds'][-1]
        all_cls_scores_lane_shape = preds_dicts['all_cls_scores_shape'][-1]
        all_cls_scores_lane_color = preds_dicts['all_cls_scores_color'][-1]
        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(self.decode_single(all_cls_scores[i],all_cls_scores_lane_shape[i], all_cls_scores_lane_color[i], all_bbox_preds[i],all_pts_preds[i]))
        return predictions_list

@TASK_UTILS.register_module()
class MapTRNMSFreeCoderAttributeArrowSplit(MapTRNMSFreeCoderAttribute):
    """Bbox coder for NMS-free detector.
    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=dict(),
                 score_threshold=None,
                 num_classes=dict()):
        super().__init__(pc_range, voxel_size, post_center_range, max_num, score_threshold, num_classes)

    def decode_single(self, cls_scores, cls_scores_lane_shape, cls_scores_lane_color,cls_scores_lane_split,  bbox_preds, pts_preds,task):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            pts_preds (Tensor):
                Shape [num_query, fixed_num_pts, 2]
        Returns:
            list[dict]: Decoded boxes.
        """
        max_num = self.max_num[task]

        cls_scores = cls_scores.sigmoid() #(10,19)
        cls_scores_lane_shape = cls_scores_lane_shape.sigmoid()
        cls_scores_lane_color = cls_scores_lane_color.sigmoid()

        scores, indexs = cls_scores.view(-1).topk(max_num)
        labels = indexs % self.num_classes[task]
        bbox_index = indexs // self.num_classes[task]
        bbox_preds = bbox_preds[bbox_index]
        pts_preds = pts_preds[bbox_index]

        scores_lane_shape, labels_lane_shape = cls_scores_lane_shape.max(1)
        scores_lane_shape, labels_lane_shape = scores_lane_shape[bbox_index], labels_lane_shape[bbox_index]
        scores_lane_color, labels_lane_color = cls_scores_lane_color.max(1)
        scores_lane_color, labels_lane_color = scores_lane_color[bbox_index], labels_lane_color[bbox_index]
        scores_lane_split, labels_lane_split = cls_scores_lane_split.max(1)
        scores_lane_split, labels_lane_split = scores_lane_split[bbox_index], labels_lane_split[bbox_index]


        final_box_preds = denormalize_2d_bbox(bbox_preds, self.pc_range) 
        final_pts_preds = denormalize_2d_pts(pts_preds, self.pc_range) #[num_q,num_p,2]
        # final_box_preds = bbox_preds 
        final_scores = scores 
        final_preds = labels 

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
            tmp_score = self.score_threshold
            while thresh_mask.sum() == 0:
                tmp_score *= 0.9
                if tmp_score < 0.01:
                    thresh_mask = final_scores > -1
                    break
                thresh_mask = final_scores >= tmp_score

        if self.post_center_range is not None:
            self.post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            # mask = (final_box_preds[..., :4] >=
            #         self.post_center_range[:4]).all(1)
            # mask &= (final_box_preds[..., :4] <=
            #          self.post_center_range[4:]).all(1)
            if task == 'lane':
                mask = (final_box_preds[..., :4] >=
                        self.post_center_range[:2].repeat(2)).all(1)
                mask &= (final_box_preds[..., :4] <=
                        self.post_center_range[3:5].repeat(2)).all(1)
            elif task == 'arrow':
                mask = (final_pts_preds[:,0::2, :2].reshape(-1,4) >=
                    self.post_center_range[:2].repeat(2)).all(1)
                mask &= (final_pts_preds[:,0::2, :2].reshape(-1,4) <=
                        self.post_center_range[3:5].repeat(2)).all(1)
            elif task == 'splitpoint':
                mask = (final_pts_preds[:,0, :2] >=
                    self.post_center_range[:2]).all(1)
                mask &= (final_pts_preds[:,0, :2] <=
                        self.post_center_range[3:5]).all(1)
    

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            pts = final_pts_preds[mask]
            labels = final_preds[mask]

            scores_lane_shape = scores_lane_shape[mask]
            labels_lane_shape = labels_lane_shape[mask]
            scores_lane_color = scores_lane_color[mask]
            labels_lane_color = labels_lane_color[mask]
            scores_lane_split = scores_lane_split[mask]
            labels_lane_split = labels_lane_split[mask]

            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels,
                'scores_lane_shape': scores_lane_shape,
                'labels_lane_shape': labels_lane_shape,
                'scores_lane_color': scores_lane_color,
                'labels_lane_color': labels_lane_color,
                'scores_lane_split': scores_lane_split,
                'labels_lane_split': labels_lane_split,
                'pts': pts,
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict
    
    def decode(self, preds_dicts, task):
        """Decode bboxes.
        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        # predictions_list_dict = dict()
        # for key, predict in preds_dicts.items():

        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]
        all_pts_preds = preds_dicts['all_pts_preds'][-1]
        all_cls_scores_lane_shape = preds_dicts['all_cls_scores_shape'][-1]
        all_cls_scores_lane_color = preds_dicts['all_cls_scores_color'][-1]
        all_cls_scores_lane_split = preds_dicts['all_cls_scores_split'][-1]
        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(self.decode_single(all_cls_scores[i],all_cls_scores_lane_shape[i], all_cls_scores_lane_color[i], all_cls_scores_lane_split[i], all_bbox_preds[i],all_pts_preds[i],task))
        return predictions_list

@TASK_UTILS.register_module()
class MapTRNMSFreeCoderAttributeArrowSplitV2(MapTRNMSFreeCoderAttribute):
    """Bbox coder for NMS-free detector.
    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=dict(),
                 score_threshold=None,
                 num_classes=dict()):
        super().__init__(pc_range, voxel_size, post_center_range, max_num, score_threshold, num_classes)

    def polygon2rectangle(self, points):
        rect = cv2.minAreaRect((points*1000).astype(int))
        xy = cv2.boxPoints(rect) / 1000.0
        hw = rect[1][0] / 1000.0, rect[1][1] / 1000.0
        angle = rect[2]
        return xy, hw, angle

    def decode_single(self, cls_scores, cls_scores_attr,  bbox_preds, pts_preds,task):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            pts_preds (Tensor):
                Shape [num_query, fixed_num_pts, 2]
        Returns:
            list[dict]: Decoded boxes.
        """
        max_num = self.max_num[task]

        cls_scores = cls_scores.sigmoid() #(10,19)

        scores, indexs = cls_scores.view(-1).topk(max_num)
        labels = indexs % self.num_classes[task]
        bbox_index = indexs // self.num_classes[task]
        bbox_preds = bbox_preds[bbox_index]
        pts_preds = pts_preds[bbox_index]

        attr_list = []
        for attr_scores in cls_scores_attr:
            attr_scores = attr_scores.sigmoid()
            scores_attr, labels_attr = attr_scores.max(1)
            scores_attr, labels_attr = scores_attr[bbox_index], labels_attr[bbox_index]
            attr_list.append((scores_attr, labels_attr))


        final_box_preds = denormalize_2d_bbox(bbox_preds, self.pc_range) 
        final_pts_preds = denormalize_2d_pts(pts_preds, self.pc_range) #[num_q,num_p,2]

        if task == 'polygon':
            pts_pred_list = []
            for pts_pred in final_pts_preds:
                pts_pred, hw, angle = self.polygon2rectangle(pts_pred[:4,:].cpu().numpy())
                pts_pred_list.append(torch.from_numpy(pts_pred))
            final_pts_preds = torch.stack(pts_pred_list, dim=0).cuda()
        # final_box_preds = bbox_preds 
        final_scores = scores 
        final_preds = labels 

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
            tmp_score = self.score_threshold
            while thresh_mask.sum() == 0:
                tmp_score *= 0.9
                if tmp_score < 0.01:
                    thresh_mask = final_scores > -1
                    break
                thresh_mask = final_scores >= tmp_score

        if self.post_center_range is not None:
            self.post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            # mask = (final_box_preds[..., :4] >=
            #         self.post_center_range[:4]).all(1)
            # mask &= (final_box_preds[..., :4] <=
            #          self.post_center_range[4:]).all(1)
            if task == 'line' or task == 'edge':
                mask = (final_box_preds[..., :4] >=
                        self.post_center_range[:2].repeat(2)).all(1)
                mask &= (final_box_preds[..., :4] <=
                        self.post_center_range[3:5].repeat(2)).all(1)
            elif task == 'polygon':
                mask = (final_pts_preds[:,:4,:][:,0::2, :2].reshape(-1,4) >=
                    self.post_center_range[:2].repeat(2)).all(1)
                mask &= (final_pts_preds[:,:4,:][:,0::2, :2].reshape(-1,4) <=
                        self.post_center_range[3:5].repeat(2)).all(1)
            elif task == 'point':
                mask = (final_pts_preds[:,0, :2] >=
                    self.post_center_range[:2]).all(1)
                mask &= (final_pts_preds[:,0, :2] <=
                        self.post_center_range[3:5]).all(1)
    

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            pts = final_pts_preds[mask]
            labels = final_preds[mask]

            attr_list_final  =  []
            for score_attr, label_attr in attr_list:
                attr_list_final.append((score_attr[mask], label_attr[mask]))

            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels,
                'attr':attr_list_final,
                'pts': pts
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict
    
    def decode(self, preds_dicts, task):
        """Decode bboxes.
        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        # predictions_list_dict = dict()
        # for key, predict in preds_dicts.items():

        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]
        all_pts_preds = preds_dicts['all_pts_preds'][-1]
        all_cls_scores_attr = preds_dicts['all_cls_scores_attr'][-1] #(num_attr)
        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        num_attr = len(all_cls_scores_attr)
        for i in range(batch_size):
            attr_list = [all_cls_scores_attr[j][i] for j in range(num_attr)]
            predictions_list.append(self.decode_single(all_cls_scores[i],attr_list, all_bbox_preds[i],all_pts_preds[i],task))
        return predictions_list

@TASK_UTILS.register_module()
class MapTRNMSFreeCoderAttributeArrowSplitV2PointAttr(MapTRNMSFreeCoderAttribute):
    """Bbox coder for NMS-free detector.
    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=dict(),
                 score_threshold=None,
                 num_classes=dict()):
        super().__init__(pc_range, voxel_size, post_center_range, max_num, score_threshold, num_classes)

    def decode_single(self, cls_scores, cls_scores_attr,  bbox_preds, pts_preds,task):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            pts_preds (Tensor):
                Shape [num_query, fixed_num_pts, 2]
        Returns:
            list[dict]: Decoded boxes.
        """
        max_num = self.max_num[task]

        cls_scores = cls_scores.sigmoid() #(50,20,4)
        if task == 'line':
            scores_pts, labels_pts = cls_scores.max(-1)
            cls_scores_ = scores_pts.mean(1)
            scores, bbox_index = cls_scores_.topk(max_num)
            scores = scores_pts[bbox_index]
            labels = labels_pts[bbox_index]
        else:
            scores, indexs = cls_scores.view(-1).topk(max_num)
            labels = indexs % self.num_classes[task]
            bbox_index = indexs // self.num_classes[task]
            bbox_preds = bbox_preds[bbox_index]
            pts_preds = pts_preds[bbox_index]
        
        attr_list = []
        for attr_scores in cls_scores_attr:
            attr_scores = attr_scores.sigmoid()
            scores_attr, labels_attr = attr_scores.max(-1)
            scores_attr, labels_attr = scores_attr[bbox_index], labels_attr[bbox_index]
            attr_list.append((scores_attr, labels_attr))


        final_box_preds = denormalize_2d_bbox(bbox_preds, self.pc_range) 
        final_pts_preds = denormalize_2d_pts(pts_preds, self.pc_range) #[num_q,num_p,2]
        # final_box_preds = bbox_preds 
        final_scores = scores 
        final_preds = labels 

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
            tmp_score = self.score_threshold
            while thresh_mask.sum() == 0:
                tmp_score *= 0.9
                if tmp_score < 0.01:
                    thresh_mask = final_scores > -1
                    break
                thresh_mask = final_scores >= tmp_score

        if self.post_center_range is not None:
            self.post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            # mask = (final_box_preds[..., :4] >=
            #         self.post_center_range[:4]).all(1)
            # mask &= (final_box_preds[..., :4] <=
            #          self.post_center_range[4:]).all(1)
            if task == 'line' or task == 'edge':
                mask = (final_box_preds[..., :4] >=
                        self.post_center_range[:2].repeat(2)).all(1)
                mask &= (final_box_preds[..., :4] <=
                        self.post_center_range[3:5].repeat(2)).all(1)
            elif task == 'polygon':
                mask = (final_pts_preds[:,:4,:][:,0::2, :2].reshape(-1,4) >=
                    self.post_center_range[:2].repeat(2)).all(1)
                mask &= (final_pts_preds[:,:4,:][:,0::2, :2].reshape(-1,4) <=
                        self.post_center_range[3:5].repeat(2)).all(1)
            elif task == 'point':
                mask = (final_pts_preds[:,0, :2] >=
                    self.post_center_range[:2]).all(1)
                mask &= (final_pts_preds[:,0, :2] <=
                        self.post_center_range[3:5]).all(1)
    

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            pts = final_pts_preds[mask]
            labels = final_preds[mask]

            attr_list_final  =  []
            for score_attr, label_attr in attr_list:
                attr_list_final.append((score_attr[mask], label_attr[mask]))

            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels,
                'attr':attr_list_final,
                'pts': pts
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict
    
    def decode(self, preds_dicts, task):
        """Decode bboxes.
        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        # predictions_list_dict = dict()
        # for key, predict in preds_dicts.items():

        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]
        all_pts_preds = preds_dicts['all_pts_preds'][-1]
        all_cls_scores_attr = preds_dicts['all_cls_scores_attr'][-1] #(num_attr)
        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        num_attr = len(all_cls_scores_attr)
        for i in range(batch_size):
            attr_list = [all_cls_scores_attr[j][i] for j in range(num_attr)]
            predictions_list.append(self.decode_single(all_cls_scores[i],attr_list, all_bbox_preds[i],all_pts_preds[i],task))
        return predictions_list