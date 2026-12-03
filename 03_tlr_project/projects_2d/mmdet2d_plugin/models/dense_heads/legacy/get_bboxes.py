def get_bboxes(self,
                   cls_scores,
                   bbox_preds,
                   objectnesses,
                   attrs_preds,
                   fake3ds_preds,
                   union3ds_preds,
                   img_metas=None,
                   cfg=None,
                   rescale=False,
                   with_nms=True):
        assert len(cls_scores) == len(bbox_preds) == len(objectnesses)
        cfg = self.test_cfg if cfg is None else cfg
        scale_factors = [img_meta['scale_factor'] for img_meta in img_metas]

        num_imgs = len(img_metas)
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes, cls_scores[0].device, with_stride=True)

        # flatten cls_scores, bbox_preds and objectness
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                  self.cls_out_channels)
            for cls_score in cls_scores
        ]
        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]
        flatten_objectness = [
            objectness.permute(0, 2, 3, 1).reshape(num_imgs, -1)
            for objectness in objectnesses
        ]

        flatten_cls_scores = torch.cat(flatten_cls_scores, dim=1).sigmoid()
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
        flatten_objectness = torch.cat(flatten_objectness, dim=1).sigmoid()
        flatten_priors = torch.cat(mlvl_priors)

        flatten_bboxes = self._bbox_decode(flatten_priors, flatten_bbox_preds)

        if rescale:
            flatten_bboxes[..., :4] /= flatten_bboxes.new_tensor(
                scale_factors).unsqueeze(1)

        # attrs
        flatten_attrs_preds = [
            attrs_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.attrs_dims)
            for attrs_pred in attrs_preds]
        flatten_attrs_preds = torch.cat(
            flatten_attrs_preds, dim=1).sigmoid()

        # fake3ds
        flatten_fake3ds_preds = [
            fake3ds_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.fake3ds_dims)
            for fake3ds_pred in fake3ds_preds]
        
        
        flatten_fake3ds_preds = torch.cat(flatten_fake3ds_preds, dim=1)
        flatten_fake3ds_flags = flatten_fake3ds_preds[..., :self.fake3d_flag_dims].sigmoid()
        flatten_fake3ds_cords = flatten_fake3ds_preds[..., self.fake3d_flag_dims:]
        flatten_fake3ds_cords = self._fake3d_decode(flatten_priors, flatten_fake3ds_cords)
        if rescale:
            flatten_fake3ds_cords[..., :] /= flatten_fake3ds_cords.new_tensor(
                scale_factors).repeat(1, 2).unsqueeze(1)

        # union3ds
        flatten_union3ds_preds = [
            union3ds_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.union3ds_dims)
            for union3ds_pred in union3ds_preds]
        flatten_union3ds_preds = torch.cat(flatten_union3ds_preds, dim=1)

        start_dims = 0
        end_dims = self.size_dims
        flatten_dimensions_preds = flatten_union3ds_preds[..., start_dims:end_dims]

        start_dims += self.size_dims
        end_dims += self.postions_dims
        flatten_positions_preds = flatten_union3ds_preds[..., start_dims:end_dims]

        start_dims += self.postions_dims
        end_dims += self.yaw_dims
        flatten_rotations_preds = torch.atan2(flatten_union3ds_preds[..., start_dims:start_dims + 1] * 2.0 - 1.0,
                                        flatten_union3ds_preds[..., end_dims-1:end_dims] * 2.0 - 1.0)

        result_list = []
        for img_id in range(len(img_metas)):
            cls_scores = flatten_cls_scores[img_id]
            score_factor = flatten_objectness[img_id]
            bboxes = flatten_bboxes[img_id]

            max_scores, labels = torch.max(cls_scores, 1)
            valid_mask = score_factor * max_scores >= cfg.score_thr

            bboxes = bboxes[valid_mask]
            scores = max_scores[valid_mask] * score_factor[valid_mask]
            labels = labels[valid_mask]
            result = []
            if labels.numel() == 0:
                result.append(bboxes)
                result.append(scores)
                result.append(flatten_attrs_preds[img_id][valid_mask])
                result.append(flatten_fake3ds_flags[img_id][valid_mask])
                result.append(flatten_fake3ds_cords[img_id][valid_mask])
                result.append(flatten_dimensions_preds[img_id][valid_mask])
                result.append(flatten_positions_preds[img_id][valid_mask])
                result.append(flatten_rotations_preds[img_id][valid_mask])
                result = torch.cat(result, dim=-1)
                result_list.append([result, labels])
            else:
                dets, keep = batched_nms(bboxes, scores, labels, cfg.nms)
                result.append(dets)
                result.append(flatten_attrs_preds[img_id][valid_mask][keep])
                result.append(flatten_fake3ds_flags[img_id][valid_mask][keep])
                result.append(flatten_fake3ds_cords[img_id][valid_mask][keep])
                result.append(flatten_dimensions_preds[img_id][valid_mask][keep])
                result.append(flatten_positions_preds[img_id][valid_mask][keep])
                result.append(flatten_rotations_preds[img_id][valid_mask][keep])
                result = torch.cat(result, dim=-1)
                result_list.append([result, labels[keep]])
        return result_list
