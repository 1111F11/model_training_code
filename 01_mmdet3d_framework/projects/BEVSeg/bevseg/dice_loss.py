# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet3d.registry import MODELS
from mmdet.models.losses.utils import weight_reduce_loss


@MODELS.register_module(force=True)
class DiceLoss(nn.Module):

    def __init__(self,
                 weight,
                 reduction='mean'):

        super(DiceLoss, self).__init__()
        self.weight = weight / torch.max(weight)
        self.num_classes = len(self.weight)
        self.reduction = reduction

    def forward(self,
                pred,
                target):

        target = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        pred = F.softmax(pred, dim=1)

        dims = tuple(range(2, 4))
        intersection = torch.sum(pred * target, dims)
        cardinality = torch.sum(pred + target, dims)
        dice_loss = ((2. * intersection + 1e-8) / (cardinality + 1e-8))


        if self.reduction == 'mean':
            dice_loss = torch.mean(dice_loss)
        if self.reduction == 'sum':
            dice_loss = torch.sum(dice_loss)
        loss = 1 - dice_loss

        w = self.weight.reshape(1, self.num_classes)
        loss = torch.sum(loss * w, axis=1)
        
        return loss