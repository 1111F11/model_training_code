from typing import Any, Dict, List, Optional, Tuple, Union
import json
import os
import torch
from torch import nn
from torch.nn import functional as F
from mmcv.cnn import ConvModule
import mmdet
import numpy as np
import glob
import datetime
import cv2

from mmdet3d.registry import MODELS

from .coordinate_transform import coarse_to_fine_coordinates, coarse_to_fine_coordinates_flat

occ_map_color = {
    -1: (0, 0, 0),
    0: (128, 128, 128),   # 未知
    1: (240, 252, 255),   # 路面  雪白
    2: (255, 33, 33),     # 交通栅栏 红色
    3: (240, 194, 57),    # 路沿(Roadside), 浅黄色
    4: (0, 229, 0),       # 自然(Nature), 绿色
    5: (80, 97, 109),     # 影响行驶其他凸起物, 墨色
    6: (158, 217,   0),   # 人行道(Sidewalk)，葱绿
    7: (255, 164, 0),     # vehicle, 橙黄
    8: (141, 75, 187),    # pedestrian, 紫色
    9: (115, 151, 171),   # bicyclist, 苍青
    10: (149, 85, 57)}    # trafficbarrier, 赭色
        
@MODELS.register_module()
class BevSegHeadCTFHeight(nn.Module):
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
        save_img=False,
        use_dilation=False,
        output_path=None,
        pc_range=None,
        voxel_size=None
    ) -> None:
        super(BevSegHeadCTFHeight, self).__init__()
        self.in_channels = in_channels
        self.nclasses = nclasses
        self.height_norm = height_norm
        self.loss_weight = loss_weight
        self.save_img = save_img
        self.up_strides = up_strides
        self.empty_idx = 0
        self.final_occ_size = final_occ_size
        self.output_path = output_path
        self.pc_range=pc_range
        self.voxel_size = voxel_size
        if self.output_path is not None:
            if os.path.exists(self.output_path):
                os.system(f"rm -rf {self.output_path}")
            os.makedirs(self.output_path)
        
        dilation = 2 if use_dilation else 1
        padding = 2 if use_dilation else 1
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
                    conv_cfg=(dict(type='Conv2d')),
                    ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type="ReLU")),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    dilation=dilation,
                    padding=padding,
                    conv_cfg=(dict(type='Conv2d')),
                    ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type="ReLU")),
                ConvModule(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                    conv_cfg=(dict(type='Conv2d')),
                    ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                    norm_cfg=dict(type='BN'),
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
                    conv_cfg=(dict(type='Conv2d')),
                    ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type="ReLU")),
                nn.Conv2d(
                    out_channels,
                    nclasses,
                    kernel_size=1,
                    padding=0)
            )
            
            classifiers.append(conv_classifier)
            
        self.deblocks = nn.ModuleList(deblocks)
        self.classifiers = nn.ModuleList(classifiers)

        upsample_blocks = [nn.Sequential(
            ConvModule(
                in_channels=out_channels,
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
                dilation=dilation,
                padding=padding,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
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
            nn.Conv2d(
                out_channels,
                nclasses,
                kernel_size=1,
                padding=0)
        )]
        self.classifiers_fine = nn.ModuleList(fine_classifier)

        fine_height = [nn.Sequential(
            ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                conv_cfg=(dict(type='Conv2d')),
                ###norm_cfg=dict(type='GN', num_groups=16, requires_grad=True),
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type="ReLU")),
            nn.Conv2d(
                out_channels,
                1,
                kernel_size=1,
                padding=0)
        )]
        self.height_fine = nn.ModuleList(fine_height)

        if loss_height.type == "bceloss":
            self.loss_func_height_fine = nn.BCELoss(reduce='none')
        else:
            self.loss_func_height_fine = MODELS.build(loss_height)
        
        assert loss_class is not None
        
        self.loss_func_class = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']),
            ignore_index=loss_class['ignore_index'],
            reduction='none')
        self.loss_func_class_v2 = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']),
            reduction='none'
        )
        self.loss_func_class_fine = nn.CrossEntropyLoss(
            weight=torch.tensor(loss_class['class_weight']),
            reduction='none'
        )

        self.loss_class_weight = loss_class['loss_weight']

    def get_raw_targets(self, batch_data_samples, pred):
        label_c = []
        label_h = []
        mask_weight = []
        N, C, H, W = pred.shape
        for data_sample in batch_data_samples:
            if 'gt_pts_seg' in data_sample and 'pts_semantic_mask' in data_sample.gt_pts_seg:   
                label_c.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,0:1].permute(2, 1, 0))
                # label_h.append(data_sample.gt_pts_seg['pts_semantic_mask'][:,:,2:3].permute(2, 1, 0))
                # h_min = data_sample.gt_pts_seg['pts_semantic_mask'][:,:,1:2]
                # h_height = data_sample.gt_pts_seg['pts_semantic_mask'][:,:,2:3]
                # h_max = h_min + h_height
                h_height = data_sample.gt_pts_seg['pts_semantic_mask'][:,:,1:2]
                label_h.append(h_height.permute(2, 1, 0))
                mask_weight.append(pred.new_ones((1, H,  W), dtype=torch.long))
            else:
                label_c.append(pred.new_full((1, H, W), 0, dtype=torch.long))  #[512, 1440, 8]
                label_h.append(pred.new_full((1, H, W), 0, dtype=torch.float32))
                mask_weight.append(pred.new_zeros((1, H, W), dtype=torch.long))

        label_c = torch.cat(label_c, dim=0).to(torch.long)
        label_c[label_c >= self.nclasses] = 0
        label_c[label_c < 0] = 0
        label_h = torch.cat(label_h, dim=0)
        
        label_h = label_h.clamp(min=self.height_norm[0], max=self.height_norm[1])
        label_h = (label_h - self.height_norm[0]) / (self.height_norm[1] - self.height_norm[0])
        
        mask_weight = torch.cat(mask_weight, dim=0)
        mask_weight[label_c >= self.nclasses] = 0
        mask_weight[label_c < 0] = 0

        return label_c, label_h, mask_weight
    
    def get_raw_targets_from_npy(self, batch_data_samples):
        res_label_c, res_label_h = [], []
        for b in range(len(batch_data_samples)):
            meta_info = batch_data_samples[b].metainfo
            if 'pts_semantic_mask_path' not in meta_info:
                return None, None
            pts_semantic_mask_path = meta_info['pts_semantic_mask_path']
            occ_label = torch.from_numpy(np.load(str(pts_semantic_mask_path)))
            label_c  = occ_label[:,:,0:1].permute(2, 1, 0).unsqueeze(dim=0)
            label_h  = occ_label[:,:,1:2].permute(2, 1, 0).unsqueeze(dim=0)
            # h_min    = occ_label[:,:,1:2].permute(2, 1, 0).unsqueeze(dim=0)
            # h_height = occ_label[:,:,2:3].permute(2, 1, 0).unsqueeze(dim=0)
            # label_h = h_min + h_height
        
            label_c = label_c.to(torch.long)
            label_c[label_c >= self.nclasses] = 0
            label_c[label_c < 0] = 0
            
            res_label_c.append(label_c)
            res_label_h.append(label_h)
        res_label_c = torch.cat(res_label_c, dim=0)
        res_label_h = torch.cat(res_label_h, dim=0)

        return res_label_c, res_label_h

    def forward(self, feats):
        #feats[0] = feats[0].unsqueeze(-1)    # TODO B C W H D dims defined in lifting

        output = {}
        # coarse grain
        x = self.deblocks[0](feats[0])
        coarse_occ = self.classifiers[0](x)

        #if self.up_strides[-1] > 1:
        x_fine = self.upsamples[0](x)
        fine_occ = self.classifiers_fine[0](x_fine)
        fine_height = self.height_fine[0](x_fine)
        fine_height = fine_height.sigmoid()

        res = {
            'output_voxels': coarse_occ,
            'output_voxels_fine': fine_occ,
            'output_height_fine': fine_height
            #'output_coords_fine': output.get('fine_coord', None),
        }

        return res
            
    def loss(self, feats, batch_data_samples):
        outs = self.forward(feats)
        output_voxels = outs['output_voxels']
        pred_c = output_voxels[:, 0:self.nclasses, :, :]
        ###B, C, W, H, D = pred_c.shape
        B, C, W, H = pred_c.shape
        #target_c, target_h = self.get_targets(batch_data_samples, H, W)
        target_c, target_h, targe_weight_mask = self.get_raw_targets(batch_data_samples, outs['output_voxels_fine'])

        downsample_ratio = target_c.shape[-2] // pred_c.shape[-2]
        if downsample_ratio > 1:
            ###label_c_coarse = target_c.reshape(B, H, downsample_ratio, W, downsample_ratio, D).permute(0, 1, 3, 5, 2, 4).reshape(B, H, W, D, downsample_ratio**2)
            label_c_coarse = target_c.reshape(B, W, downsample_ratio, H, downsample_ratio).permute(0, 1, 3, 2, 4).reshape(B, W, H, downsample_ratio**2)
            label_c_coarse = torch.mode(label_c_coarse, dim=-1)[0]
            label_c_coarse = label_c_coarse.to(torch.long)
            
            targe_weight_mask_coarse = targe_weight_mask.reshape(B, W, downsample_ratio, H, downsample_ratio).permute(0, 1, 3, 2, 4).reshape(B, W, H, downsample_ratio**2)
            targe_weight_mask_coarse = torch.mode(targe_weight_mask_coarse, dim=-1)[0]

            loss_class = self.loss_func_class_v2(pred_c, label_c_coarse)
            loss_class = (loss_class * targe_weight_mask_coarse).mean()

        output_voxels = outs['output_voxels_fine']
        pred_c_fine = output_voxels[:, 0:self.nclasses, :, :]

        label_c_fine = target_c.to(torch.long)
        label_h_fine = target_h
        _, _, fine_w, fine_h = pred_c_fine.shape
        dratio_fine = target_c.shape[-2] // pred_c_fine.shape[-2]
        if dratio_fine != 1:
            label_c_fine = target_c.reshape(B, fine_w, dratio_fine, fine_h, dratio_fine).permute(0, 1, 3, 2, 4).reshape(B, fine_w, fine_h, dratio_fine**2)
            label_c_fine = torch.mode(label_c_fine, dim=-1)[0]
            label_c_fine = label_c_fine.to(torch.long)
            
            label_h_fine = label_h_fine.reshape(B, fine_w, dratio_fine, fine_h, dratio_fine).permute(0, 1, 3, 2, 4).reshape(B, fine_w, fine_h, dratio_fine**2)
            label_h_fine = label_h_fine.max(dim=-1).values

        loss_class_fine = self.loss_func_class_fine(pred_c_fine, label_c_fine)
        loss_class_fine = (loss_class_fine * targe_weight_mask).mean()
        
        # height
        # nonzero_height_mask = label_c_fine != 0
        # height_mask = nonzero_height_mask & targe_weight_mask
        height_mask = targe_weight_mask
        pred_h_fine = outs['output_height_fine']
        label_h_fine = label_h_fine.unsqueeze(dim=1)
        loss_height_fine = self.loss_func_height_fine(pred_h_fine, label_h_fine)
        loss_height_fine = (loss_height_fine * height_mask).mean()

        if self.save_img:
            self.save_to_img(pred_c_fine, label_c_fine, pred_h_fine, label_h_fine, batch_data_samples)

        return {"occ_coarse_class_loss": self.loss_weight[0] * loss_class,
                "occ_fine_class_loss"  : self.loss_weight[1] * loss_class_fine,
                "occ_fine_height_loss" : self.loss_weight[2] * loss_height_fine}
    
    def predict(self,
                feats,
                batch_data_samples,
                **kwargs):
        outs = self.forward(feats)
        pred_c_coarse = outs['output_voxels']
        pred_c_fine   = outs['output_voxels_fine']
        pred_h_fine   = outs['output_height_fine']
        pred_h_fine = pred_h_fine * (self.height_norm[1] - self.height_norm[0]) + self.height_norm[0]
        
        B, C, W, H = pred_c_fine.shape
        target_c, target_h = self.get_raw_targets_from_npy(batch_data_samples)
        
        if target_c is not None:
            # label_c_fine = target_c.to(torch.long).squeeze(dim=1)
            # _, _, fine_w, fine_h = pred_c_fine.shape
            # dratio_fine = target_c.shape[-2] // pred_c_fine.shape[-2]
            # if dratio_fine != 1:
            #     label_c_fine = target_c.reshape(B, fine_w, dratio_fine, fine_h, dratio_fine).permute(0, 1, 3, 2, 4).reshape(B, fine_w, fine_h, dratio_fine**2)
            #     label_c_fine = torch.mode(label_c_fine, dim=-1)[0]
            #     label_c_fine = label_c_fine.to(torch.long)
            # label_c_fine = label_c_fine.unsqueeze(dim=1)
            
            if self.save_img:
                self.save_to_img(pred_c_fine, target_c, pred_h_fine, target_h, batch_data_samples)
            if self.output_path is not None:
                self.save_results(pred_c_fine, target_c, pred_h_fine, target_h, batch_data_samples)
        
        res = []
        for i in range(len(batch_data_samples)):
            pred = {
                "output": pred_c_coarse[i].softmax(dim=0).detach().cpu().numpy(),
                "output_fine": pred_c_fine[i].softmax(dim=0).detach().cpu().numpy(),
                "output_height_fine": pred_h_fine[i].detach().cpu().numpy()
            }
            res.append(pred)
        
        return res
    
    def pcd_to_img(self, pcd_path):
        pc_range = self.pc_range
        voxel_size = self.voxel_size
        occ_shape = [
            int((pc_range[3] - pc_range[0]) / voxel_size[0]),
            int((pc_range[4] - pc_range[1]) / voxel_size[1])
        ]
        st_pcd = np.fromfile(pcd_path, dtype=np.float32).reshape(-1, 4)
        mask = (st_pcd[:, 0] > pc_range[0]) & (st_pcd[:, 0] < (pc_range[3]) - 1) & \
               (st_pcd[:, 1] > pc_range[1]) & (st_pcd[:, 1] < (pc_range[4]) - 1) & \
               (st_pcd[:, 2] > pc_range[2]) & (st_pcd[:, 2] < (pc_range[5]) - 1)
        st_pcd = st_pcd[mask]
        st_pcd[:, 0] = (st_pcd[:, 0] - pc_range[0]) / voxel_size[0]
        st_pcd[:, 1] = (st_pcd[:, 1] - pc_range[1]) / voxel_size[1]
        st_pcd = np.floor(st_pcd).astype(np.int32)
        st_pcd_2d = np.zeros(occ_shape)
        st_pcd_2d[st_pcd[:,0], st_pcd[:,1]] = 1
        st_pcd_2d = (st_pcd_2d) * 255
        st_pcd_2d_cv = np.repeat(st_pcd_2d[:,:,np.newaxis], repeats=3, axis=2).astype(np.uint8)
        
        return st_pcd_2d_cv
    
    
    def save_to_img(self, pred_c, target_c, pred_h, target_h, batch_data_samples, time=None):
        if not os.path.exists("tmp"):
            os.mkdir("tmp")

        for b in range(len(batch_data_samples)):
            _, _, height, width = target_c.shape
            filename = batch_data_samples[b].metainfo['img_path'][0].stem
            filename = "{}-{}-{}".format(filename, height, width)
            label = target_c[b].permute(2, 1, 0).cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    lb = label[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img_gt = img[:,:,::-1]
            # cv2.imwrite("tmp/{}_gt.jpg".format(filename), img)
            
            max_values, max_indices = pred_c[b].softmax(dim=0).max(dim=0)
            indices = max_indices.unsqueeze(dim=0).permute(2, 1, 0).cpu().numpy()
            scores = max_values.unsqueeze(dim=0).permute(2, 1, 0).detach().cpu().numpy()
            img = np.zeros((width, height, 3), dtype=np.uint8)
            for i in range(width):
                for j in range(height):
                    score = scores[i, j, 0]
                    # lb = -1 if score < 0.1 else indices[i, j, 0]
                    lb = indices[i, j, 0]
                    img[i, j, :] = occ_map_color[lb]
            img_dt = img[:,:,::-1]
            
            # img_height_gt
            label_h_fine = target_h[b:b+1, :, :, :].squeeze(dim=0).permute(2,1,0)
            label_h_fine = 255 * (label_h_fine - label_h_fine.min()) / (label_h_fine.max() - label_h_fine.min())
            label_h_fine = label_h_fine.to(torch.uint8).repeat(1, 1, 3)
            label_h_img_gt = label_h_fine.cpu().numpy()
            
            # img_height_dt
            pred_h_fine = pred_h[b:b+1, :, :, :].squeeze(dim=0).permute(2,1,0)
            pred_h_fine = 255 * (pred_h_fine - pred_h_fine.min()) / (pred_h_fine.max() - pred_h_fine.min())
            pred_h_fine = pred_h_fine.to(torch.uint8).repeat(1, 1, 3)
            pred_h_img_dt = pred_h_fine.cpu().numpy()
            
            # pcd_img = np.zeros((width, height, 3), dtype=np.uint8)
            # pcd_path = f"tmp/{filename}_pcd.jpg"
            # if os.path.exists(pcd_path):
            #     pcd_img = cv2.imread(pcd_path)
            #     os.system(f"rm {pcd_path}")
            
            hesai_lidar_path = batch_data_samples[b].metainfo['lidar_path']
            st_lidar_path = glob.glob("{}/st-*.bin".format(os.path.split(str(hesai_lidar_path))[0]))[0]
            hesai_lidar_img = self.pcd_to_img(hesai_lidar_path)
            st_lidar_img = self.pcd_to_img(st_lidar_path)
            
            # camera 71 73
            # camera_73_path = str(batch_data_samples[b].metainfo['img_path'][0])
            # img_73 = cv2.imread(camera_73_path)
            # camera_71_path = str(batch_data_samples[b].metainfo['img_path'][1])
            # img_71 = cv2.imread(camera_71_path)
            # camera_83_path = str(batch_data_samples[b].metainfo['img_path'][4])
            # img_83 = cv2.imread(camera_83_path)

            # img_73_71 = np.concatenate([img_73, img_71, img_83], axis=0)
            # resize_ratio = min(img_gt.shape[0] / img_73_71.shape[0], img_gt.shape[1] / img_73_71.shape[1])
            # resize_w, reseize_h = int(resize_ratio * img_73_71.shape[0]), int(resize_ratio * img_73_71.shape[1])
            # img_73_71 = cv2.resize(img_73_71, (reseize_h, resize_w))
            # img_73_71 = cv2.copyMakeBorder(img_73_71, 0, img_gt.shape[0] - img_73_71.shape[0], 0, img_gt.shape[1] - img_73_71.shape[1], 0)
            # cv2.imwrite("tmp/{}_dt.jpg".format(filename), img)
            img_all = np.concatenate([img_gt, img_dt, label_h_img_gt, pred_h_img_dt, hesai_lidar_img, st_lidar_img], axis=1)
            
            current_time = datetime.datetime.now()
            current_time_str = current_time.strftime("%Y-%m-%d-%H-%M-%S")
            save_jpg_file = "tmp/{}_gtdt_{}.jpg".format(filename, current_time_str)
            
            cv2.imwrite(save_jpg_file, img_all)
            
            x = np.arange(pred_h_fine.shape[1])
            y = np.arange(pred_h_fine.shape[0])
            X, Y = np.meshgrid(x, y)
            point_x = X[:, :, np.newaxis].astype(np.float32)
            point_y = Y[:, :, np.newaxis].astype(np.float32)
            point_z = pred_h[b:b+1, :, :, :].squeeze().permute(1,0).cpu().numpy()[:, :, np.newaxis]
            point_i = indices.astype(np.float32)
            points = np.concatenate([point_x, point_y, point_z, point_i], axis=-1).reshape(-1, 4)
            points = points[points[:,2] > -2.5]
            points[:, 0] = points[:, 0] * self.voxel_size[0]
            points[:, 1] = points[:, 1] * self.voxel_size[1]
            points.reshape(-1).tofile(save_jpg_file.replace(".jpg", ".bin"))
            
    def save_results(self, pred_c, target_c, pred_h, target_h, batch_data_samples):
        for b in range(len(batch_data_samples)):
            _, _, height, width = target_c.shape
            pts_semantic_mask_path = str(batch_data_samples[b].metainfo['pts_semantic_mask_path'])
            save_path = self.output_path + "/" + "_".join(pts_semantic_mask_path.split("/", 4)[-1].split("/")).replace("_25d.npy", "")
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            
            label = target_c[b].cpu().numpy()[0]
            pred = pred_c[b].softmax(dim=0).cpu().numpy().astype(np.float32)
            pred = pred.argmax(axis=0)
            height = target_h[b].cpu().numpy().astype(np.float32)[0]
            pred_height = pred_h[b].cpu().numpy().astype(np.float32)[0]
            
            np.save(f"{save_path}/label_gt.npy", label)
            np.save(f"{save_path}/label_pred.npy", pred)
            np.save(f"{save_path}/height_gt.npy", height)
            np.save(f"{save_path}/height_pred.npy", pred_height)
            
            # label = label.reshape(-1)
            # pred = pred.reshape(-1)
            # height = height.reshape(-1)
            # pred_height = pred_height.reshape(-1)
            
            # metric_dict = {}
            # for class_idx in range(self.nclasses):
                
            #     class_mask = (label == class_idx)
            #     npos = class_mask.sum()
            #     tp = (pred[class_mask] == class_idx).sum() 
            #     pred_positive = (pred == class_idx).sum()
            #     height_loss = np.abs(height[class_mask] - pred_height[class_mask]).sum()
                
            #     metric_dict[class_idx] ={
            #         'tp': int(tp),
            #         'npos': int(npos),
            #         'pred_positive': int(pred_positive),
            #         'height_loss': float(height_loss)
            #     }
                
            # with open(f"{save_path}/out_dict.json", 'w') as f:
            #     json.dump(metric_dict, f, indent=4)