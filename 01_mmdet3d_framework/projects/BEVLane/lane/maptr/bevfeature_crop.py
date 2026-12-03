import torch.nn as nn
import torch
import torch.nn.functional as F
from .bevfeature_slice import calculate_birds_eye_view_parameters

class BevFeatureCrop(nn.Module):
    # crop the interested area in BEV feature for semantic map segmentation
    def __init__(self, grid_conf, map_grid_conf):
        super().__init__()

            # bev_resolution, bev_start_position, bev_dimension = calculate_birds_eye_view_parameters(
            #     grid_conf['xbound'], grid_conf['ybound'], grid_conf['zbound'],
            # )
        map_bev_resolution, map_bev_start_position, map_bev_dimension = calculate_birds_eye_view_parameters(
            map_grid_conf['xbound'], map_grid_conf['ybound'], map_grid_conf['zbound'],
        )
        self.bev_size = map_bev_dimension
        self.start_pos = torch.tensor([
            int((grid_conf['xbound'][1] - map_grid_conf['xbound'][1]) / map_grid_conf['xbound'][2]), 
            int((grid_conf['ybound'][1] - map_grid_conf['ybound'][1]) / map_grid_conf['ybound'][2])])
        
    def forward(self, x):
        # x: bev feature map tensor of shape (b, c, h, w)
        b,c,h,w = x.shape
        self.bev_size = self.bev_size.to(x.device)
        # start = (int((h - self.bev_size[0])/2), int((w-self.bev_size[1])/2))
        self.start_pos = self.start_pos.to(x.device)
        # x_crop_old = x[:,:,start[0]:self.bev_size[0]+start[0], start[1]:self.bev_size[1]+start[1]]
        x_crop = x[:,:,self.start_pos[0]:self.bev_size[0]+self.start_pos[0], self.start_pos[1]:self.bev_size[1]+self.start_pos[1]]
        return x_crop