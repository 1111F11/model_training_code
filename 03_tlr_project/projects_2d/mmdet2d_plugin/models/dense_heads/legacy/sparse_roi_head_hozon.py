from mmdet.models.roi_heads.sparse_roi_head import SparseRoIHead
from mmdet.models.builder import HEADS
from mmdet.core import bbox2result, bbox2roi, bbox_xyxy_to_cxcywh
import torch
import numpy as np
from .recover_box import recover_to_org_img

@HEADS.register_module()
class SparseRoIHeadHozon(SparseRoIHead):
    def simple_test(self,
                        x,
                        proposal_boxes,
                        proposal_features,
                        img_metas,
                        imgs_whwh,
                        rescale=False):
            """Test without augmentation.

            Args:
                x (list[Tensor]): list of multi-level img features.
                proposal_boxes (Tensor): Decoded proposal bboxes, has shape
                    (batch_size, num_proposals, 4)
                proposal_features (Tensor): Expanded proposal
                    features, has shape
                    (batch_size, num_proposals, proposal_feature_channel)
                img_metas (dict): meta information of images.
                imgs_whwh (Tensor): Tensor with shape (batch_size, 4),
                        the dimension means
                        [img_width,img_height, img_width, img_height].
                rescale (bool): If True, return boxes in original image
                    space. Defaults to False.

            Returns:
                list[list[np.ndarray]] or list[tuple]: When no mask branch,
                it is bbox results of each image and classes with type
                `list[list[np.ndarray]]`. The outer list
                corresponds to each image. The inner list
                corresponds to each class. When the model has a mask branch,
                it is a list[tuple] that contains bbox results and mask results.
                The outer list corresponds to each image, and first element
                of tuple is bbox results, second element is mask results.
            """
            assert self.with_bbox, 'Bbox head must be implemented.'
            # Decode initial proposals
            num_imgs = len(img_metas)
            proposal_list = [proposal_boxes[i] for i in range(num_imgs)]
            ori_shapes = tuple(meta['ori_shape'] for meta in img_metas)
            scale_factors = tuple(meta['scale_factor'] for meta in img_metas)

            object_feats = proposal_features
            if all([proposal.shape[0] == 0 for proposal in proposal_list]):
                # There is no proposal in the whole batch
                bbox_results = [[
                    np.zeros((0, 5), dtype=np.float32)
                    for i in range(self.bbox_head[-1].num_classes)
                ]] * num_imgs
                return bbox_results

            for stage in range(self.num_stages):
                rois = bbox2roi(proposal_list)
                bbox_results = self._bbox_forward(stage, x, rois, object_feats,
                                                img_metas)
                object_feats = bbox_results['object_feats']
                cls_score = bbox_results['cls_score']
                proposal_list = bbox_results['detach_proposal_list']

            if self.with_mask:
                rois = bbox2roi(proposal_list)
                mask_results = self._mask_forward(stage, x, rois,
                                                bbox_results['attn_feats'])
                mask_results['mask_pred'] = mask_results['mask_pred'].reshape(
                    num_imgs, -1, *mask_results['mask_pred'].size()[1:])

            num_classes = self.bbox_head[-1].num_classes
            det_bboxes = []
            det_labels = []

            if self.bbox_head[-1].loss_cls.use_sigmoid:
                cls_score = cls_score.sigmoid()
            else:
                cls_score = cls_score.softmax(-1)[..., :-1]

            for img_id in range(num_imgs):
                cls_score_per_img = cls_score[img_id]
                scores_per_img, topk_indices = cls_score_per_img.flatten(
                    0, 1).topk(
                        self.test_cfg.max_per_img, sorted=False)
                labels_per_img = topk_indices % num_classes
                bbox_pred_per_img = proposal_list[img_id][topk_indices //
                                                        num_classes]
                if rescale:
                    scale_factor = img_metas[img_id]['scale_factor']
                    # bbox_pred_per_img /= bbox_pred_per_img.new_tensor(scale_factor)
                    bbox_pred_per_img = recover_to_org_img(bbox_pred_per_img, img_metas[img_id])
                det_bboxes.append(
                    torch.cat([bbox_pred_per_img, scores_per_img[:, None]], dim=1))
                det_labels.append(labels_per_img)

            bbox_results = [
                bbox2result(det_bboxes[i], det_labels[i], num_classes)
                for i in range(num_imgs)
            ]

            if self.with_mask:
                if rescale and not isinstance(scale_factors[0], float):
                    scale_factors = [
                        torch.from_numpy(scale_factor).to(det_bboxes[0].device)
                        for scale_factor in scale_factors
                    ]
                _bboxes = [
                    det_bboxes[i][:, :4] *
                    scale_factors[i] if rescale else det_bboxes[i][:, :4]
                    for i in range(len(det_bboxes))
                ]
                segm_results = []
                mask_pred = mask_results['mask_pred']
                for img_id in range(num_imgs):
                    mask_pred_per_img = mask_pred[img_id].flatten(0,
                                                                1)[topk_indices]
                    mask_pred_per_img = mask_pred_per_img[:, None, ...].repeat(
                        1, num_classes, 1, 1)
                    segm_result = self.mask_head[-1].get_seg_masks(
                        mask_pred_per_img, _bboxes[img_id], det_labels[img_id],
                        self.test_cfg, ori_shapes[img_id], scale_factors[img_id],
                        rescale)
                    segm_results.append(segm_result)

            if self.with_mask:
                results = list(zip(bbox_results, segm_results))
            else:
                results = bbox_results

            return results