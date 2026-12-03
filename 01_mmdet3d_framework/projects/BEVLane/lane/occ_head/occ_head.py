from typing import Any, Dict, List, Optional, Tuple, Union

import os
import torch
from torch import nn
from torch.nn import functional as F
from mmcv.cnn import ConvModule
import mmdet
import numpy as np

from mmdet3d.registry import MODELS

from projects.BEVSeg.bevseg.occ_head import BevSegHeadCTF

            
@MODELS.register_module()
class BevSegHeadCTFNew(BevSegHeadCTF):
    def __init__(
        self,
        in_channels=None,
        up_strides=None,
        nclasses=None,
        height_norm=[0.0, 8.0],
        loss_height=None,
        loss_class=None,
        loss_weight=[1.0, 1.0, 1.0],
        final_occ_size=[512, 1440, 8],
        save_img=False
    ) -> None:
        super(BevSegHeadCTFNew, self).__init__(in_channels, up_strides, nclasses, height_norm, 
                                            loss_height, loss_class, loss_weight, final_occ_size, save_img)
        self.loss_func_class_v2 = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']), reduction='none')
        self.loss_func_class_fine = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']), reduction='none')

    def get_raw_targets(self, batch_data_samples,pred):
        label_c = []
        label_h = []
        mask_weight = []
        for data_sample in batch_data_samples:
            if 'gt_pts_seg' in data_sample and 'pts_semantic_mask' in data_sample.gt_pts_seg:
                label_c.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,0:1].permute(2, 1, 0))
                label_h.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,2:3].permute(2, 1, 0))
                mask_weight.append(pred.new_ones((1,self.final_occ_size[0], self.final_occ_size[1]), dtype=torch.long))
            else:
                label_c.append(pred.new_full((1, self.final_occ_size[0], self.final_occ_size[1]),self.nclasses, dtype=torch.long))  #[512, 1440, 8]
                label_h.append(pred.new_full((1, self.final_occ_size[0], self.final_occ_size[1]),1, dtype=torch.float32))
                mask_weight.append(pred.new_zeros((1,self.final_occ_size[0], self.final_occ_size[1]), dtype=torch.long))

        label_c = torch.cat(label_c, dim=0).to(torch.long)
        label_c = label_c.clamp(0, self.nclasses - 1)
        label_h = torch.cat(label_h, dim=0)
        mask_weight = torch.cat(mask_weight, dim=0)
        mask_weight[label_c>=self.nclasses] = 0
        mask_weight[label_c<0] = 0
        return label_c, label_h, mask_weight

    def loss(self, feats, batch_data_samples):
        losses = []

        outs = self.forward(feats)
        output_voxels = outs['output_voxels']
        pred_c = output_voxels[:, 0:self.nclasses, :, :]
        ###B, C, W, H, D = pred_c.shape
        B, C, W, H = pred_c.shape
        #target_c, target_h = self.get_targets(batch_data_samples, H, W)
        target_c, target_h, targe_weight_mask = self.get_raw_targets(batch_data_samples, pred_c)

        downsample_ratio = target_c.shape[-2] // pred_c.shape[-2]
        # print("downsample_ratio", downsample_ratio)
        if downsample_ratio > 1:
            ###label_c_coarse = target_c.reshape(B, H, downsample_ratio, W, downsample_ratio, D).permute(0, 1, 3, 5, 2, 4).reshape(B, H, W, D, downsample_ratio**2)
            label_c_coarse = target_c.reshape(B, W, downsample_ratio, H, downsample_ratio).permute(0, 1, 3, 2, 4).reshape(B, W, H, downsample_ratio**2)
            label_c_coarse = torch.mode(label_c_coarse, dim=-1)[0]

            targe_weight_mask_coarse = targe_weight_mask.reshape(B, W, downsample_ratio, H, downsample_ratio).permute(0, 1, 3, 2, 4).reshape(B, W, H, downsample_ratio**2)
            targe_weight_mask_coarse = torch.mode(targe_weight_mask_coarse, dim=-1)[0]

            label_c_coarse = label_c_coarse.to(torch.long).clamp(0, self.nclasses - 1)
            #print('----', \
            #    label_c_coarse[label_c_coarse<0].shape, \
            #    label_c_coarse[label_c_coarse==0].shape, \
            #    label_c_coarse[label_c_coarse==1].shape, \
            #    label_c_coarse[label_c_coarse==2].shape, \
            #    label_c_coarse[label_c_coarse==3].shape, \
            #    label_c_coarse[label_c_coarse==4].shape, \
            #    label_c_coarse[label_c_coarse==5].shape, \
            #    label_c_coarse[label_c_coarse==6].shape, \
            #    label_c_coarse[label_c_coarse==7].shape, \
            #    label_c_coarse[label_c_coarse>7].shape, \
            #    self.nclasses
            #)

            #loss_class = self.loss_class_weight * self.loss_func_class(pred_c, target_c)
            loss_class = self.loss_func_class_v2(pred_c, label_c_coarse)
            tmp = targe_weight_mask_coarse.to(torch.float).mean().detach()
            tmp2 = loss_class.mean().detach()
            # print(f'loss_class: {tmp2}, targe_weight_mask_coarse:{tmp}')
            loss_ = (loss_class * targe_weight_mask_coarse).mean()
            # loss_height = self.loss_height(pred_h, target_h)
            loss_ = max(pred_c.new_ones(1)*1e-7, loss_)
            losses.append(loss_)

        output_voxels = outs['output_voxels_fine']
        pred_c_fine = output_voxels[:, 0:self.nclasses, :, :]

        # label_c_fine = target_c.to(torch.long).clamp(0, self.nclasses - 1)
        label_c_fine = target_c.to(torch.long)
        #print('====', \
        #    label_c_fine[label_c_fine<0].shape, \
        #    label_c_fine[label_c_fine==0].shape, \
        #    label_c_fine[label_c_fine==1].shape, \
        #    label_c_fine[label_c_fine==2].shape, \
        #    label_c_fine[label_c_fine==3].shape, \
        #    label_c_fine[label_c_fine==4].shape, \
        #    label_c_fine[label_c_fine==5].shape, \
        #    label_c_fine[label_c_fine==6].shape, \
        #    label_c_fine[label_c_fine==7].shape, \
        #    label_c_fine[label_c_fine>7].shape, \
        #    self.nclasses
        #)

        loss_class_fine = self.loss_func_class_fine(pred_c_fine, label_c_fine)
        loss_class_fine = (loss_class_fine * targe_weight_mask).mean()
        loss_class_fine = max(pred_c.new_ones(1)*1e-7, loss_class_fine)
        losses.append(loss_class_fine)


        if self.save_img:
            self.save_to_img(pred_c_fine, target_c, batch_data_samples)
            self.save_to_img(pred_c, label_c_coarse, batch_data_samples)

        # loss_sum = losses[0] + losses[1]
        loss = {
                'loss_occ_class_coarse':losses[0],
                'loss_occ_class_fine':losses[1]
        }
        return loss
