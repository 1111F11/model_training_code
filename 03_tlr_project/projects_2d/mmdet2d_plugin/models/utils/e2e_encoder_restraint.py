import torch
import torch.nn as nn
from mmcv.cnn import Conv2d, Linear
from .e2e_encoder_block import TemporalAttention, CGRUCellLinear, Sca, Tca, Tcav1
from mmdet.models.builder import NECKS

@NECKS.register_module()
class E2eTlrEncoderRestraint(nn.Module):
    def __init__(self, num_query, embed_dim, num_heads, temporal_atten_config, spatial_atten_config):
        super(E2eTlrEncoderRestraint, self).__init__()
        self.num_query = num_query
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        self.temporal_atten_config = temporal_atten_config
        if self.temporal_atten_config['type'] == 'TemporalAttention':
            self.temporalModule = TemporalAttention(self.num_heads, self.embed_dim)
        elif self.temporal_atten_config['type'] == 'CGRUCellLinear':
            self.temporalModule =  CGRUCellLinear(self.num_query, self.embed_dim)
        else:
            assert "No build temporal attentation module"

        self.spatial_atten_config = spatial_atten_config
        if self.spatial_atten_config['type'] == 'sca':
            self.crossModule = Sca(self.num_heads, self.embed_dim, spatial_atten_config)
        elif self.spatial_atten_config['type'] == 'tca':
            self.crossModule = Tca(self.num_heads, self.embed_dim, spatial_atten_config)
        elif self.spatial_atten_config['type'] == 'tcav1':
            self.crossModule = Tcav1(self.num_heads, self.embed_dim, spatial_atten_config, self.num_query)
        else:
            assert "No build cross attentation module"

        self.temporal_cross_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        # self.norm = nn.LayerNorm(self.embed_dim)
        self.prev_embed = None

    def forward(self, query, all_img_feats, sizeinfo):
        """
        query: query_num, embed_dim
        all_img_feats: B*T*N,C,H,W
        sizeinfo: all_img_feats size info
        """
        mutil_frame_output = []
        B, T, N = sizeinfo
        BTN, C, H, W = all_img_feats.shape
        all_img_feats = all_img_feats.view(B, T, N, C, H ,W)
        if self.spatial_atten_config['type'] == 'sca':
            flatten_img_feates = all_img_feats.flatten(4).permute(0,1,2,4,3)
            ref_2d = self.get_reference_points(H, W, B*N)
            query = query.unsqueeze(0).repeat(B, 1, 1) # B, num_query, embed_dim
            for i in range(T):
                temporal_output = self.temporalModule(query, self.prev_embed) # B, num_query, embed_dim
                single_frame_img_flatten_img_feat  = flatten_img_feates[:, i, :, :, :] # B, N, H*W, embed_dim
                crossattn_output = self.crossModule(temporal_output, single_frame_img_flatten_img_feat, ref_2d, H, W, i)# B, H*W, embed_dim
                output = crossattn_output.mean(1).unsqueeze(1)  # B, 1, embed_dim
                output = self.temporal_cross_mlp(output) + output
                # output = self.norm(output)
                self.prev_embed = output

        if self.spatial_atten_config['type'] == 'tca':
            all_img_feats = all_img_feats.permute(0, 1, 2, 4, 5, 3)
            query = query.unsqueeze(0).repeat(B, 1, 1) # B, num_query, embed_dim
            for i in range(T):
                temporal_output = self.temporalModule(query, self.prev_embed) # B, num_query, embed_dim
                single_frame_img_img_feat  = all_img_feats[:, i, :, :, :, :] # B, N, H, W, embed_dim
                crossattn_output = self.crossModule(temporal_output, single_frame_img_img_feat, H, W, i) # 4 312 256
                output = crossattn_output.mean(1).unsqueeze(1)  
                output = self.temporal_cross_mlp(output) + output
                # output = self.norm(output)
                self.prev_embed = output
    
        if self.spatial_atten_config['type'] == 'tcav1':
            all_img_feats = all_img_feats.permute(0, 1, 2, 4, 5, 3)
            query = query.unsqueeze(0).repeat(B, 1, 1) # B, num_query, embed_dim
            for i in range(T):
                temporal_output = self.temporalModule(query, self.prev_embed) # B, num_query, embed_dim
                single_frame_img_img_feat  = all_img_feats[:, i, :, :, :, :] # B, N, H, W, embed_dim
                crossattn_output = self.crossModule(temporal_output, single_frame_img_img_feat, H, W, i) # bs, query_num, topk_area_pix, embed_dim
                output = crossattn_output.mean(2)
                output = self.temporal_cross_mlp(output) + output
                # output = self.norm(output)
                self.prev_embed = output
                mutil_frame_output.append(output)

        self.prev_embed = None
        return mutil_frame_output
       
    def get_reference_points(self, H=4, W=11, bs=8, device='cuda'):
        ref_y, ref_x = torch.meshgrid(torch.linspace(0.5, H - 0.5, H, dtype=torch.float, device=device), torch.linspace(0.5, W - 0.5, W, dtype=torch.float, device=device))
        ref_y = ref_y.reshape(-1)[None] / H
        ref_x = ref_x.reshape(-1)[None] / W
        ref_2d = torch.stack((ref_x, ref_y), -1)
        ref_2d = ref_2d.repeat(bs, 1, 1).unsqueeze(2)
        return ref_2d