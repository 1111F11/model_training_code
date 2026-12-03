# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops import sigmoid_focal_loss as _sigmoid_focal_loss

from mmdet3d.registry import MODELS
from mmdet.models.losses.utils import weight_reduce_loss


@MODELS.register_module(force=True)
class FocalLoss(nn.Module):
    def __init__(self, weight, gamma=2, reduction='none'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = torch.tensor(weight)
        self.num_classes = len(self.weight)
        self.reduction = reduction

    def forward(self, pred, target):
        w = self.weight.reshape(1, self.num_classes, 1, 1)
        pred = F.softmax(pred, dim=1)
        target = F.one_hot(target, num_classes = self.num_classes).permute(0, 3, 1, 2)
        ce = - torch.log(pred + 1e-8) * w * target
        out = torch.pow(1 - pred, self.gamma) * ce
        out = torch.sum(out, axis=1)
        if self.reduction == 'mean':
            out = torch.mean(out)
        if self.reduction == 'sum':
            out = torch.sum(out)
        return out