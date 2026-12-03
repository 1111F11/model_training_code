from typing import Any, Dict, List, Optional, Tuple, Union

import os
import cv2
import datetime
import torch
from torch import nn
from torch.nn import functional as F
from mmcv.cnn import ConvModule
import mmdet
import numpy as np

from mmdet3d.registry import MODELS
           

@MODELS.register_module()
class BEVOCCHead3D(nn.Module):
    def __init__(
        self,
        in_channels=None,
        Dz=None,
        up_strides=None,
        nclasses=None,
        height_norm=[0.0, 8.0],
        loss_height=None,
        loss_class=None,
        loss_weight=[1.0, 1.0, 1.0],
        occ_size_gt=None,
        save_img=False
    ) -> None:
        super(BEVOCCHead3D, self).__init__()
        self.in_channels = in_channels
        self.nclasses = nclasses
        self.Dz = Dz
        self.height_norm = height_norm
        self.loss_weight = loss_weight
        self.save_img = save_img
        self.up_strides = up_strides
        self.empty_idx = 0
        self.occ_size_gt = occ_size_gt
        
        self.occ_map_color = {
            -1: (0, 0, 0),
            0: (240, 252, 255),
            1: (255, 33, 33),
            2: (240, 194, 57),
            3: (0, 229, 0),
            4: (128, 128, 128),
            5: (80, 97, 109),
            6: (48, 223, 243),
            7: (68, 206, 246),
            8: (158, 217, 0),
            9: (255, 117, 0)}
        
        deblocks = []
        classifiers = []
        
        # conv 1
        conv_layer = nn.Sequential(
            ConvModule(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                padding=1,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            ConvModule(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                padding=1,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")))
        
        deblocks.append(conv_layer)
        
        # cls 1
        conv_classifier = nn.Sequential(
            ConvModule(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            nn.Conv2d(
                in_channels,
                self.Dz[0] * self.nclasses,
                kernel_size=1,
                padding=0))
        classifiers.append(conv_classifier)    
            
            
        self.deblocks = nn.ModuleList(deblocks)
        self.classifiers = nn.ModuleList(classifiers)

        out_channels = in_channels // 2
        upsample_blocks = [nn.Sequential(
            ConvModule(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=up_strides[-1],
                stride=up_strides[-1],
                padding=0,
                bias=False,
                conv_cfg=(dict(type='ConvTranspose2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
        )]
        self.upsamples = nn.ModuleList(upsample_blocks)

        fine_classifier = [nn.Sequential(
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            nn.Conv2d(
                out_channels,
                self.Dz[1] * self.nclasses,
                kernel_size=1,
                padding=0)
        )]
        self.classifiers_fine = nn.ModuleList(fine_classifier)
        
        self.loss_func_class = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']),
            ignore_index=loss_class['ignore_index'])
        self.loss_func_class_v2 = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight'])
        )
        self.loss_func_class_fine = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight'])
        )

        self.loss_class_weight = loss_class['loss_weight']

    def get_raw_targets(self, batch_data_samples):
        label_c = []
        for data_sample in batch_data_samples:
            mask = data_sample.gt_pts_seg['pts_semantic_mask'].to(torch.long)
            mask[:, 3][mask[:, 3] == 16] = 0
            mask[:, 3][mask[:, 3] > 7] = 7
            label = torch.zeros((self.occ_size_gt), dtype=torch.long, device=mask.device)
            label[mask[:,0], mask[:,1], mask[:, 2]] = mask[:, 3]
            label = label.permute(2, 1, 0).unsqueeze(dim=0)
            label_c.append(label)
            
            # slabel = label.squeeze(dim=0).permute(2, 1, 0)
            # slabel = slabel.max(dim=-1, keepdims=True).values.cpu().numpy()
            # width, height, _ = slabel.shape
            # img = np.zeros((width, height, 3), dtype=np.uint8)
            # for i in range(width):
            #     for j in range(height):
            #         lb = slabel[i, j, 0]
            #         img[i, j, :] = self.occ_map_color[lb]
            # # img_gt = img[:,:,::-1]
            # cv2.imwrite("tmp/{}_gt.jpg".format("tmp"), img)
            
        label_c = torch.cat(label_c, dim=0).to(torch.long)

        return label_c

    def forward(self, feats):
        '''
        outs = []
        for i, deblock in enumerate(self.deblocks):
            if i > 0:
                continue

            x = deblock(feats[0])
            pred = self.classifiers[i](x)
            outs.append(pred)
        '''
        #feats[0] = feats[0].unsqueeze(-1)    # TODO B C W H D dims defined in lifting

        output = {}
        # coarse grain
        x = self.deblocks[0](feats[0])
        coarse_occ = self.classifiers[0](x)

        #if self.up_strides[-1] > 1:
        x_fine = self.upsamples[0](x)
        fine_occ = self.classifiers_fine[0](x_fine)

        res = {
            'output_voxels': coarse_occ,
            'output_voxels_fine': fine_occ,
            #'output_coords_fine': output.get('fine_coord', None),
        }

        return res
            
    def loss(self, feats, batch_data_samples):
        losses = []

        outs = self.forward(feats)
        
        target_c = self.get_raw_targets(batch_data_samples)
        # course
        output_voxels = outs['output_voxels']
        B, C, H, W = output_voxels.shape
        down_stride = target_c.shape[-1] // output_voxels.shape[-1]
        label_c_coarse = target_c.reshape(B, target_c.shape[1] // down_stride, down_stride, H, down_stride, W, down_stride)
        label_c_coarse = label_c_coarse.permute(0, 1, 3, 5, 2, 4, 6).reshape(B, target_c.shape[1] // down_stride, H, W, -1)
        # label_c_coarse = torch.mode(label_c_coarse, dim=-1)[0]
        label_c_coarse = label_c_coarse.max(dim=-1)[0]
        
        # if self.save_img:
        #     self.save_to_img(output_voxels, label_c_coarse, batch_data_samples)
        
        pred_c = output_voxels.permute(0, 2, 3, 1).reshape(B, H, W, C//self.nclasses, self.nclasses).reshape(-1, self.nclasses)
        label_c_coarse = label_c_coarse.permute(0, 2, 3, 1).reshape(-1)
        loss_class = self.loss_func_class_v2(pred_c, label_c_coarse)
 
        output_voxels = outs['output_voxels_fine']
        B, C, H, W = output_voxels.shape
        down_stride = target_c.shape[-1] // output_voxels.shape[-1]
        label_c_fine = target_c.reshape(B, target_c.shape[1] // down_stride, down_stride, H, down_stride, W, down_stride)
        label_c_fine = label_c_fine.permute(0, 1, 3, 5, 2, 4, 6).reshape(B, target_c.shape[1] // down_stride, H, W, -1)
        # label_c_fine = torch.mode(label_c_fine, dim=-1)[0]
        label_c_fine = label_c_fine.max(dim=-1)[0]
        
        if self.save_img:
            self.save_to_img(output_voxels, label_c_fine, batch_data_samples)
            
        pred_c_fine = output_voxels.permute(0, 2, 3, 1).reshape(B, H, W, C//self.nclasses, self.nclasses).reshape(-1, self.nclasses)
        label_c_fine = label_c_fine.permute(0, 2, 3, 1).reshape(-1)
        loss_class_fine = self.loss_func_class_fine(pred_c_fine, label_c_fine)

        return {"occ_coarse_loss": loss_class,
                "occ_fine_loss": loss_class_fine}
    
    def get_raw_targets_from_npy(self, batch_data_samples):
        meta_info = batch_data_samples[0].metainfo
        if 'pts_semantic_mask_path' not in meta_info:
            return None
        pts_semantic_mask_path = meta_info['pts_semantic_mask_path']
        mask = torch.from_numpy(np.load(str(pts_semantic_mask_path))).to(torch.long)
        label = torch.zeros((self.occ_size_gt), dtype=torch.long, device=mask.device)
        label[mask[:,0], mask[:,1], mask[:, 2]] = mask[:, 3]
        label = label.permute(2, 1, 0).unsqueeze(0)

        return label
    
    def predict(self,
                feats,
                batch_data_samples,
                **kwargs):
        outs = self.forward(feats)
        pred_c = outs['output_voxels']
        
        B, C, H, W = pred_c.shape
        target_c = self.get_raw_targets_from_npy(batch_data_samples)
        label_c_coarse = None
        if target_c is not None:
            down_stride = target_c.shape[-2] // pred_c.shape[-2]
            label_c_coarse = target_c.reshape(B, target_c.shape[1] // down_stride, down_stride, H, down_stride, W, down_stride)
            label_c_coarse = label_c_coarse.permute(0, 1, 3, 5, 2, 4, 6).reshape(B, target_c.shape[1] // down_stride, H, W, -1)
            label_c_coarse = label_c_coarse.max(dim=-1)[0]
            label_c_coarse = label_c_coarse.permute(0, 2, 3, 1)
        pred_c = pred_c.permute(0, 2, 3, 1).reshape(B, H, W, C//self.nclasses, self.nclasses)
        pred_c = pred_c.softmax(dim=-1).max(dim=-1).indices
        self.save_to_img(pred_c, label_c_coarse, batch_data_samples)
        
        pred_c_fine = outs['output_voxels_fine']
        B, C, H, W = pred_c_fine.shape
        target_c = self.get_raw_targets_from_npy(batch_data_samples)
        label_c_fine = None
        if target_c is not None:
            down_stride = target_c.shape[-2] // pred_c_fine.shape[-2]
            label_c_fine = target_c.reshape(B, target_c.shape[1] // down_stride, down_stride, H, down_stride, W, down_stride)
            label_c_fine = label_c_fine.permute(0, 1, 3, 5, 2, 4, 6).reshape(B, target_c.shape[1] // down_stride, H, W, -1)
            label_c_fine = label_c_fine.max(dim=-1)[0]
            label_c_fine = label_c_fine.permute(0, 2, 3, 1)
        pred_c_fine = pred_c_fine.permute(0, 2, 3, 1).reshape(B, H, W, C//self.nclasses, self.nclasses)
        pred_c_fine = pred_c_fine.softmax(dim=-1).max(dim=-1).indices
        self.save_to_img(pred_c_fine, label_c_fine, batch_data_samples)
        
        res = []
        for i in range(len(batch_data_samples)):
            pred = {
                "output": pred_c,
                "output_fine": pred_c_fine
            }
            res.append(pred)
        
        return None
    
    def save_bin(self, pred_c, target_c, batch_data_samples):
        filename = batch_data_samples[0].metainfo['img_path'][0].stem
        pred_c = pred_c.permute(0, 2, 1, 3)
        target_c = target_c.permute(0, 2, 1, 3)
        B, H, W, D = target_c.shape
        xs = (torch.linspace(0, H - 1, H, dtype=target_c.dtype).view(H, 1, 1).expand(H, W, D))
        ys = (torch.linspace(0, W - 1, W, dtype=target_c.dtype).view(1, W, 1).expand(H, W, D))
        ds = (torch.linspace(0, D - 1, D, dtype=target_c.dtype).view(1, 1, D).expand(H, W, D))
        points = torch.stack((xs, ys, ds), -1).reshape(-1, 3)
        
        voxels = torch.cat([points, target_c.reshape(-1, 1)], dim=1)
        voxels = voxels[voxels[:, 3]!=0]
        voxels = voxels.to(torch.float32).reshape(-1).numpy()
        if not os.path.exists("tmp/pcd"):
            os.mkdir("tmp/pcd")
        voxels.tofile("tmp/pcd/{}-{}-gt.bin".format(filename, H))
        
        voxels = torch.cat([points, pred_c.cpu().reshape(-1, 1)], dim=1)
        voxels = voxels[voxels[:, 3]!=0]
        voxels = voxels.to(torch.float32).reshape(-1).numpy()
        if not os.path.exists("tmp/pcd"):
            os.mkdir("tmp/pcd")
        voxels.tofile("tmp/pcd/{}-{}-dt.bin".format(filename, H))
        
        
    def save_to_img(self, pred_c, target_c, batch_data_samples):
        if not os.path.exists("tmp"):
            os.mkdir("tmp")
        self.save_bin(pred_c, target_c, batch_data_samples)
        
        filename = batch_data_samples[0].metainfo['img_path'][0].stem
        pred_c = pred_c.max(dim=-1).values
        B, height, width, C = target_c.shape
        pred_c = pred_c.permute(2, 1, 0).cpu().numpy()
        img = np.zeros((width, height, 3), dtype=np.uint8)
        for i in range(width):
            for j in range(height):
                lb = pred_c[i, j, 0]
                if lb > 9:
                    lb = 0
                img[i, j, :] = self.occ_map_color[lb]
        cv2.imwrite("tmp/{}_{}_dt.jpg".format(filename, height), img)
        
        if target_c is not None:
            target_c = target_c.max(dim=-1).values
            target_c = target_c.permute(2, 1, 0).cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = target_c[i, j, 0]
                    if lb > 9:
                        lb = 9
                    img[i, j, :] = self.occ_map_color[lb]
            cv2.imwrite("tmp/{}_{}_gt.jpg".format(filename, height), img)
