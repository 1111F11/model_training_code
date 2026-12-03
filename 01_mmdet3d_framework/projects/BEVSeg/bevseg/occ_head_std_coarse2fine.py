from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F
from mmcv.cnn import ConvModule
import mmdet

from mmdet3d.registry import MODELS

from .coordinate_transform import coarse_to_fine_coordinates, coarse_to_fine_coordinates_flat

@MODELS.register_module()
class SimpleBevSegHead(nn.Module):
    def __init__(
        self,
        in_channels=None,
        up_strides=None,
        nclasses=None,
        height_norm=[0.0, 8.0],
        loss_height=None,
        loss_class=None
    ) -> None:
        super(SimpleBevSegHead, self).__init__()
        self.in_channels = in_channels
        self.nclasses = nclasses
        self.height_norm = height_norm
        
        deblocks = []
        out_channels = in_channels
        for i, stride in enumerate(up_strides):
            in_channels = out_channels
            out_channels = in_channels // 2
            upsample_layer = nn.Sequential(
                ConvModule(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=stride,
                    stride=stride,
                    padding=0,
                    bias=False,
                    conv_cfg=(dict(type='ConvTranspose2d')),
                    norm_cfg=dict(type='BN2d', requires_grad=True),
                    act_cfg=dict(type="ReLU")),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                    norm_cfg=dict(type='BN2d', requires_grad=True)),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False,
                    norm_cfg=dict(type='BN2d', requires_grad=True))
                )
            deblocks.append(upsample_layer)
        self.deblocks = nn.ModuleList(deblocks)
        
        self.classifier = nn.Conv2d(
            out_channels,
            nclasses + 1,
            kernel_size=1,
            stride=1,
            padding=0
        )
        
        if loss_height is not None:
            self.loss_height = MODELS.build(loss_height)
        else:
            self.loss_height = nn.L1Loss(reduction='mean')
        
        assert loss_class is not None
        
        self.loss_func_class = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']),
            ignore_index=loss_class['ignore_index'])
        self.loss_class_weight = loss_class['loss_weight']
    
    def get_targets(self, batch_data_samples):
        label_c = []
        label_h = []
        for data_sample in batch_data_samples:
            label_c.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,0:1].permute(2, 1, 0).to(torch.long))
            label_h.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,2:3].permute(2, 1, 0))
        label_c = torch.cat(label_c, dim=0)
        label_h = torch.cat(label_h, dim=0).unsqueeze(dim=1)
        
        label_c = label_c.clamp(0, self.nclasses - 1)
        label_h = label_h.clamp(min=self.height_norm[0], max=self.height_norm[1])
        label_h = label_h / self.height_norm[1]
        
        return label_c, label_h
        
    
    def forward(self, feats):
        x = feats[0]
        for i, deblock in enumerate(self.deblocks):
            x = deblock(x)
        out = self.classifier(x)
        
        return out
            
    def loss(self, feats, batch_data_samples):
        target_c, target_h = self.get_targets(batch_data_samples)
        
        out = self.forward(feats)
        pred_c = out[:,0:self.nclasses,:,:]
        pred_h = out[:,self.nclasses:,:,:]
        
        loss_class = self.loss_class_weight * self.loss_func_class(pred_c, target_c)
        loss_height = self.loss_height(pred_h, target_h)
        loss_dict = dict()
        loss_dict["loss_occ_height"] = loss_height
        loss_dict["loss_occ_class"] = loss_class

        # self.save_to_img(pred_c, target_c, batch_data_samples)
        
        return loss_dict
    
    def predict(self,
                feats,
                batch_data_samples,
                **kwargs):
        out = self.forward(feats)
        pred_c = out[:,0:self.nclasses,:,:]
        pred_h = out[:,self.nclasses:,:,:]
        max_values, max_indices = pred_c.softmax(dim=1).max(dim=1)
        max_values = max_values.unsqueeze(dim=1)
        max_indices = max_indices.unsqueeze(dim=1).to(torch.float32)
        pred_h = pred_h * self.height_norm[1]
        res = torch.cat([max_indices, max_values, pred_h], dim=1)
        
        return res
    
    def save_to_img(self, pred_c, target_c, batch_data_samples):
        # save
        occ_map_color = {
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
        
        import cv2
        import numpy as np
        import datetime
        for b in range(len(batch_data_samples)):
            filename = batch_data_samples[b].metainfo['img_path'][0].stem
            filename = filename + "-" + datetime.datetime.now().isoformat()
            label = target_c[b:b+1, :, :].permute(2, 1, 0).cpu().numpy()
            width = label.shape[0]
            height = label.shape[1]
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = label[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img = img[:,:,::-1]
            cv2.imwrite("tmp/{}_gt.jpg".format(filename), img)
            
            max_values, max_indices = pred_c[b].softmax(dim=0).max(dim=0)
            indices = max_indices.unsqueeze(dim=0).permute(2, 1, 0).cpu().numpy()
            scores = max_values.unsqueeze(dim=0).permute(2, 1, 0).detach().cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    score = scores[i, j, 0]
                    lb = -1 if score < 0.5 else indices[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img = img[:,:,::-1]
            cv2.imwrite("tmp/{}_dt.jpg".format(filename), img)

@MODELS.register_module()
class BevSegHead(nn.Module):
    def __init__(
        self,
        in_channels=None,
        up_strides=None,
        nclasses=None,
        height_norm=[0.0, 8.0],
        loss_height=None,
        loss_class=None,
        maxpool=None
    ) -> None:
        super(BevSegHead, self).__init__()
        self.in_channels = in_channels
        self.nclasses = nclasses
        self.height_norm = height_norm
        self.maxpool = maxpool
        
        deblocks = []
        out_channels = in_channels
        for i, stride in enumerate(up_strides):
            in_channels = out_channels
            out_channels = in_channels // 2
            upsample_layer = nn.Sequential(
                ConvModule(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=stride,
                    stride=stride,
                    padding=0,
                    bias=False,
                    conv_cfg=(dict(type='ConvTranspose2d')),
                    norm_cfg=dict(type='BN2d', requires_grad=True),
                    act_cfg=dict(type="ReLU")),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                    norm_cfg=dict(type='BN2d', requires_grad=True)),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False,
                    norm_cfg=dict(type='BN2d', requires_grad=True))
                )
            deblocks.append(upsample_layer)
        self.deblocks = nn.ModuleList(deblocks)
        
        self.classifier = nn.Conv2d(
            out_channels,
            nclasses + 1,
            kernel_size=1,
            stride=1,
            padding=0
        )
        
        if loss_height is not None:
            self.loss_height = MODELS.build(loss_height)
        else:
            self.loss_height = nn.L1Loss(reduction='mean')
        
        assert loss_class is not None
        
        self.loss_func_class = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']),
            ignore_index=loss_class['ignore_index'])
        self.loss_class_weight = loss_class['loss_weight']
    
    def get_targets(self, batch_data_samples):
        label_c = []
        label_h = []
        for data_sample in batch_data_samples:
            label_c.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,0:1].permute(2, 1, 0))
            label_h.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,2:3].permute(2, 1, 0))
        label_c = torch.cat(label_c, dim=0).unsqueeze(dim=1)
        label_h = torch.cat(label_h, dim=0).unsqueeze(dim=1)
        if self.maxpool is not None:
            label_c = F.max_pool2d(label_c, kernel_size=self.maxpool['kernel_size'], stride=self.maxpool['stride'], padding=0)
            label_h = F.max_pool2d(label_h, kernel_size=self.maxpool['kernel_size'], stride=self.maxpool['stride'], padding=0)
        label_c = label_c.squeeze(dim=1).to(torch.long)
        
        label_c = label_c.clamp(0, self.nclasses - 1)
        label_h = label_h.clamp(min=self.height_norm[0], max=self.height_norm[1])
        label_h = label_h / self.height_norm[1]
        
        return label_c, label_h
        
    
    def forward(self, feats):
        x = feats[0]
        for i, deblock in enumerate(self.deblocks):
            x = deblock(x)
        out = self.classifier(x)
        
        return out
            
    def loss(self, feats, batch_data_samples):
        target_c, target_h = self.get_targets(batch_data_samples)
        
        out = self.forward(feats)
        pred_c = out[:,0:self.nclasses,:,:]
        pred_h = out[:,self.nclasses:,:,:]
        
        loss_class = self.loss_class_weight * self.loss_func_class(pred_c, target_c)
        loss_height = self.loss_height(pred_h, target_h)
        loss_dict = dict()
        loss_dict["loss_occ_height"] = loss_height
        loss_dict["loss_occ_class"] = loss_class

        # self.save_to_img(pred_c, target_c, batch_data_samples)
        
        return loss_dict
    
    def predict(self,
                feats,
                batch_data_samples,
                **kwargs):
        out = self.forward(feats)
        pred_c = out[:,0:self.nclasses,:,:]
        pred_h = out[:,self.nclasses:,:,:]
        max_values, max_indices = pred_c.softmax(dim=1).max(dim=1)
        max_values = max_values.unsqueeze(dim=1)
        max_indices = max_indices.unsqueeze(dim=1).to(torch.float32)
        pred_h = pred_h * self.height_norm[1]
        res = torch.cat([max_indices, max_values, pred_h], dim=1)
        
        return res
    
    def save_to_img(self, pred_c, target_c, batch_data_samples):
        # save
        occ_map_color = {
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
        
        import cv2
        import numpy as np
        import datetime
        for b in range(len(batch_data_samples)):
            filename = batch_data_samples[b].metainfo['img_path'][0].stem
            filename = filename + "-" + datetime.datetime.now().isoformat()
            label = target_c[b:b+1, :, :].permute(2, 1, 0).cpu().numpy()
            width = label.shape[0]
            height = label.shape[1]
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = label[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img = img[:,:,::-1]
            cv2.imwrite("tmp/{}_gt.jpg".format(filename), img)
            
            max_values, max_indices = pred_c[b].softmax(dim=0).max(dim=0)
            indices = max_indices.unsqueeze(dim=0).permute(2, 1, 0).cpu().numpy()
            scores = max_values.unsqueeze(dim=0).permute(2, 1, 0).detach().cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    score = scores[i, j, 0]
                    lb = -1 if score < 0.5 else indices[i, j, 0]
                    # lb = indices[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img = img[:,:,::-1]
            cv2.imwrite("tmp/{}_dt.jpg".format(filename), img)
            

@MODELS.register_module()
class BevSegHeadCTF(nn.Module):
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
        super(BevSegHeadCTF, self).__init__()
        self.in_channels = in_channels
        self.nclasses = nclasses
        self.height_norm = height_norm
        self.loss_weight = loss_weight
        self.save_img = save_img
        self.up_strides = up_strides
        self.empty_idx = 0
        self.final_occ_size = final_occ_size
        
        deblocks = []
        classifiers = []
        out_channels = in_channels
        for i, stride in enumerate(up_strides):
            in_channels = out_channels
            if i > 0:
                break

            out_channels = in_channels // 2
            conv_layer = nn.Sequential(
                ConvModule(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                    conv_cfg=(dict(type='Conv3d')),
                    norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
                    act_cfg=dict(type="ReLU")),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                    conv_cfg=(dict(type='Conv3d')),
                    norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
                    act_cfg=dict(type="ReLU")),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                    conv_cfg=(dict(type='Conv3d')),
                    norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
                    act_cfg=dict(type="ReLU"))
            )
            deblocks.append(conv_layer)

            conv_classifier = nn.Sequential(
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                    conv_cfg=(dict(type='Conv3d')),
                    norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
                    act_cfg=dict(type="ReLU")),
                nn.Conv3d(
                    out_channels,
                    nclasses + 1,
                    kernel_size=1,
                    padding=0)
            )
            
            classifiers.append(conv_classifier)
            
        self.deblocks = nn.ModuleList(deblocks)
        self.classifiers = nn.ModuleList(classifiers)
        self.fine_mlp = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.GroupNorm(16, out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, nclasses)
        )
        
        if loss_height is not None:
            self.loss_height = MODELS.build(loss_height)
        else:
            self.loss_height = nn.L1Loss(reduction='mean')
        
        assert loss_class is not None
        
        self.loss_func_class = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']),
            ignore_index=loss_class['ignore_index'])
        self.loss_func_class_v2 = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight'])
        )
        self.loss_class_weight = loss_class['loss_weight']
    
    def get_targets(self, batch_data_samples, out_h, out_w):
        label_c = []
        label_h = []
        for data_sample in batch_data_samples:
            label_c.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,0:1].permute(2, 1, 0))
            label_h.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,2:3].permute(2, 1, 0))
        label_c = torch.cat(label_c, dim=0).unsqueeze(dim=1)
        label_h = torch.cat(label_h, dim=0).unsqueeze(dim=1)
        feat_b, feat_c, feat_h, feat_w = label_c.shape
        kernel_size = feat_h // out_h
        if kernel_size != 1:
            label_c = label_c.reshape(feat_b, feat_c, out_h, kernel_size, out_w, kernel_size).permute(0, 1, 2, 4, 3, 5).reshape(feat_b, feat_c, out_h, out_w, kernel_size**2)
            label_c = torch.mode(label_c, dim=-1)[0]
            #label_c = F.max_pool2d(label_c, kernel_size=kernel_size, stride=kernel_size, padding=0)
            label_h = F.max_pool2d(label_h, kernel_size=kernel_size, stride=kernel_size, padding=0)

        #label_c[label_c > 1] = 1

        label_c = label_c.squeeze(dim=1).to(torch.long)
        label_c = label_c.clamp(0, self.nclasses - 1)
        label_h = label_h.clamp(min=self.height_norm[0], max=self.height_norm[1])
        label_h = label_h / self.height_norm[1]
        
        return label_c, label_h

    def get_raw_targets(self, batch_data_samples):
        label_c = []
        label_h = []
        for data_sample in batch_data_samples:
            label_c.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,0:1].permute(2, 1, 0))
            label_h.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,2:3].permute(2, 1, 0))

        label_c = torch.cat(label_c, dim=0).unsqueeze(dim=-1).to(torch.long)
        label_c = label_c.clamp(0, self.nclasses - 1)
        label_h = torch.cat(label_h, dim=0)

        return label_c, label_h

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
        feats[0] = feats[0].unsqueeze(-1)    # TODO B C W H D dims defined in lifting

        output = {}
        # coarse grain
        x = self.deblocks[0](feats[0])
        coarse_occ = self.classifiers[0](x)
        #coarse_occ = coarse_occ.squeeze(-1)

        if self.up_strides[-1] > 1:
            coarse_occ_mask = coarse_occ.argmax(1) != self.empty_idx
            B, W, H, D = coarse_occ_mask.shape
            # 8 64 180 1
            coarse_coord_x, coarse_coord_y, coarse_coord_z = torch.meshgrid(torch.arange(W).to(coarse_occ.device), torch.arange(H).to(coarse_occ.device), torch.arange(D).to(coarse_occ.device), indexing='ij')
            # 64, 180, 1    64, 180, 1    64, 180, 1

            output['fine_output'] = []
            output['fine_coord'] = []
            for b in range(B):
                append_feats = []
                this_coarse_coord = torch.stack([coarse_coord_x[coarse_occ_mask[b]],
                                                 coarse_coord_y[coarse_occ_mask[b]],
                                                 coarse_coord_z[coarse_occ_mask[b]]], dim=0)
                this_fine_coord = coarse_to_fine_coordinates_flat(this_coarse_coord, self.up_strides[-1], 1000)    # H W D
                output['fine_coord'].append(this_fine_coord)

                this_fine_coord = this_fine_coord.float()
                print('----', this_fine_coord.shape, \
                    torch.min(this_fine_coord[0, :]), torch.max(this_fine_coord[0, :]), \
                    torch.min(this_fine_coord[1, :]), torch.max(this_fine_coord[1, :]), \
                    torch.min(this_fine_coord[2, :]), torch.max(this_fine_coord[2, :])
                )
                this_fine_coord[0, :] = (this_fine_coord[0, :]/(self.final_occ_size[0]-1) - 0.5) * 2
                this_fine_coord[1, :] = (this_fine_coord[1, :]/(self.final_occ_size[1]-1) - 0.5) * 2
                this_fine_coord[2, :] = (this_fine_coord[2, :]/(self.final_occ_size[2]-1) - 0.5) * 2
                this_fine_coord = this_fine_coord[None,None,None].permute(0,4,1,2,3).float()
                # x: input: [B, C, W, H, D]; cor: [B, N, 1, 1, 3]
                new_feat = F.grid_sample(x[b:b+1].permute(0,1,4,3,2), this_fine_coord, mode='bilinear', padding_mode='zeros', align_corners=False)
                append_feats.append(new_feat[0, :, :, 0, 0].permute(1,0))

                output['fine_output'].append(self.fine_mlp(torch.concat(append_feats, dim=1)))


        res = {
            'output_voxels': coarse_occ,
            'output_voxels_fine': output.get('fine_output', None),
            'output_coords_fine': output.get('fine_coord', None),
        }

        return res
            
    def loss(self, feats, batch_data_samples):
        losses = []

        outs = self.forward(feats)
        output_voxels = outs['output_voxels']
        pred_c = output_voxels[:, 0:self.nclasses, :, :, :]
        ###B, C, H, W, D = pred_c.shape
        B, C, W, H, D = pred_c.shape
        #target_c, target_h = self.get_targets(batch_data_samples, H, W)
        target_c, target_h = self.get_raw_targets(batch_data_samples)

        downsample_ratio = target_c.shape[-2] // pred_c.shape[-2]
        if downsample_ratio > 1:
            ###label_c_coarse = target_c.reshape(B, H, downsample_ratio, W, downsample_ratio, D).permute(0, 1, 3, 5, 2, 4).reshape(B, H, W, D, downsample_ratio**2)
            label_c_coarse = target_c.reshape(B, W, downsample_ratio, H, downsample_ratio, D).permute(0, 1, 3, 5, 2, 4).reshape(B, W, H, D, downsample_ratio**2)
            label_c_coarse = torch.mode(label_c_coarse, dim=-1)[0]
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
            #loss_height = self.loss_height(pred_h, target_h)

            loss = loss_class
            losses.append(loss)

        if self.up_strides[-1] > 1:
            output_voxels_fine=outs['output_voxels_fine']
            output_coords_fine=outs['output_coords_fine']
            for index, (fine_coord, fine_output) in enumerate(zip(output_coords_fine, output_voxels_fine)):
                print('========', fine_coord[2,:])
                #selected_gt = target_c[index, 0, 0, fine_coord[2,:]].long()
                #selected_gt = target_c[index, 0, 0, fine_coord[2,:]].long()
                #print('--------', index, fine_coord.shape, fine_output.shape, target_c.shape, selected_gt.shape)
                #selected_gt = target_c[:, fine_coord[0,:], fine_coord[1,:], fine_coord[2,:]].long()[0]
                ###selected_gt = target_c[:, fine_coord[0,:], fine_coord[1,:], fine_coord[2,:]].long()
                ###print('========', index, fine_coord.shape, fine_output.shape, len(selected_gt))

        #if self.save_img:
        #    self.save_to_img(pred_c, target_c, batch_data_samples)

        loss_sum = losses[0]

        return {"occ_loss": loss_sum}
    
    def predict(self,
                feats,
                batch_data_samples,
                **kwargs):
        out = self.forward(feats)
        pred_c = out[:,0:self.nclasses,:,:]
        pred_h = out[:,self.nclasses:,:,:]
        max_values, max_indices = pred_c.softmax(dim=1).max(dim=1)
        max_values = max_values.unsqueeze(dim=1)
        max_indices = max_indices.unsqueeze(dim=1).to(torch.float32)
        pred_h = pred_h * self.height_norm[1]
        res = torch.cat([max_indices, max_values, pred_h], dim=1)
        
        return res
    
    def save_to_img(self, pred_c, target_c, batch_data_samples):
        # save
        occ_map_color = {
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
        
        import cv2
        import numpy as np
        import datetime
        for b in range(len(batch_data_samples)):
            _, height, width = target_c.shape
            filename = batch_data_samples[b].metainfo['img_path'][0].stem
            date_str = datetime.datetime.now().isoformat().replace(":", "-")
            filename = "{}-{}-{}-{}".format(filename, height, width, date_str)
            label = target_c[b:b+1, :, :].permute(2, 1, 0).cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = label[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img = img[:,:,::-1]
            cv2.imwrite("tmp/{}_gt.jpg".format(filename), img)
            
            max_values, max_indices = pred_c[b].softmax(dim=0).max(dim=0)
            indices = max_indices.unsqueeze(dim=0).permute(2, 1, 0).cpu().numpy()
            scores = max_values.unsqueeze(dim=0).permute(2, 1, 0).detach().cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    score = scores[i, j, 0]
                    lb = -1 if score < 0.1 else indices[i, j, 0]
                    # lb = indices[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img = img[:,:,::-1]
            cv2.imwrite("tmp/{}_dt.jpg".format(filename), img)
