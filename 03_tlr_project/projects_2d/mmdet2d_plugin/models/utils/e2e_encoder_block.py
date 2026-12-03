import torch
import torch.nn as nn
from mmcv.cnn import Conv2d, Linear
import mmcv
from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
import torch.nn.functional as F
import cv2
import os
import numpy as np
from einops import rearrange


class CGRUCellLinear(nn.Module):
    def __init__(self, num_query, input_channels):
        super(CGRUCellLinear, self).__init__()
        self.num_query = num_query
        self.input_channels = input_channels
        self.linear1 = nn.Sequential(Linear(self.input_channels*2, 2 * self.input_channels))
        self.linear2 = nn.Sequential(Linear(self.input_channels*2, self.input_channels))
    
    def forward(self, inputs=None, hidden_state=None):
        """
        inputs: bs, query_num, C
        hidden_state: bs, query_num, C
        """
        if hidden_state is None:
            htprev = torch.zeros(inputs.shape).cuda()
        else:
            htprev = hidden_state
        combined_1 = torch.cat((inputs, htprev), -1)  # X_t + H_t-1
        gates = self.linear1(combined_1) # W * (X_t + H_t-1)

        zgate, rgate = torch.split(gates, self.input_channels, dim=-1)
        z = torch.sigmoid(zgate)
        r = torch.sigmoid(rgate)
            
        combined_2 = torch.cat((inputs, r * htprev),-1)  # h' = tanh(W*(x+r*H_t-1))
        ht = self.linear2(combined_2)
        ht = torch.tanh(ht)
        htnext = (1 - z) * htprev + z * ht
        return htnext

class TemporalAttention(nn.Module): # temporal self attention
    def __init__(self, num_heads, embed_dim):
        super(TemporalAttention,self).__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.temporal_attn = nn.MultiheadAttention(self.embed_dim, self.num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(self.embed_dim)

    def forward(self, query, prev_embed=None): 
        """
        query:[bs,1,256]
        prev_embed:[bs,1,256]
        """
        bypass = query
        if prev_embed is None:
            prev_embed = query
        output, _ = self.temporal_attn(query, prev_embed, prev_embed)
        output = self.norm(output + bypass)
        return output

class Sca(nn.Module): # spatial cross attention
    def __init__(self, num_heads, embed_dim, config):
        super(Sca,self).__init__()
        self.num_heads = num_heads 
        self.embed_dim = embed_dim
        self.num_sam_pts = config['num_sam_pts']
        self.num_levels = config['num_levels']
        self.sampling_offset = nn.Linear(self.embed_dim, self.num_heads*self.num_sam_pts*self.num_levels*2)
        self.attention_weights = nn.Linear(self.embed_dim, self.num_heads*self.num_sam_pts*self.num_levels)
        self.norm = nn.LayerNorm(self.embed_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query,  single_feat, ref_2d, h, w, index): 
        """
        query: 
        single_feat: B, N , H*W , embed_dim
        ref_2d: deformable red 2d
        h: imgs heigh
        w: imgs width
        index: temporal imges index
        """
        B, N, HW, C = single_feat.shape
        value = single_feat.reshape(B*N, HW, self.num_heads, -1) # B*N, H*W,  num_heads, embed_dim//num_heads
        value = single_feat.reshape(B*N, HW, self.num_heads, -1) # B*N, H*W,  num_heads, embed_dim//num_heads
        query = query.unsqueeze(1).repeat(1, N, 1, 1).repeat(1, 1, HW, 1).view(B*N, HW, -1) # B*N, H*W, embed_dim
        sampling_offsets = self.sampling_offset(query) # B*N, H*W, self.num_heads*self.num_sam_pts*self.num_levels*2
        sampling_offsets = sampling_offsets.relu()
        sampling_offsets = sampling_offsets.view(B*N, HW, self.num_heads,  self.num_levels, self.num_sam_pts, 2) # B*N, H*W,  num_heads, num_levels, num_sam_pts, 2
        spatial_shapes = torch.tensor([[h, w]], device=query.device)
        offset_normalizer = torch.stack([spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
        sampling_locations = ref_2d[:, :, None, :, None, :] + sampling_offsets / offset_normalizer[None, None, None, :, None, :] # B*N, H*W,  num_heads, num_levels, num_sam_pts, 2
        attention_weights = self.attention_weights(query) # B*N, H*W, self.num_heads*self.num_sam_pts*self.num_levels
        attention_weights = attention_weights.relu()
        attention_weights = attention_weights.view(B*N, HW, self.num_heads,  self.num_levels, self.num_sam_pts)  # B*N, H*W,  num_heads, num_levels, num_sam_pts
        attention_weights = attention_weights.softmax(-1)
        deformable_output = multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights) # B*N, H*W, embed_dim
        mutil_view_output  = self.dropout(deformable_output) + query 
        output = mutil_view_output.view(B, N, HW, C).sum(dim=1) # B, H*W, embed_dim     
        return output


class Tca(nn.Module): # Topk cross attention
    def __init__(self, num_heads, embed_dim, config):
        super(Tca,self).__init__()
        self.config = config
        # self.bs = bs # hard code
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.win_h_num = self.config["win_h_num"]
        self.win_w_num = self.config["win_w_num"]
        self.topk = self.config["topk"]
        self.norm = nn.LayerNorm(self.embed_dim)
        self.dropout = nn.Dropout(0.1)
        self.tca_cross_attn = nn.MultiheadAttention(self.embed_dim, self.num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(self.embed_dim)

    def forward(self, query,  single_feat, h, w, index): 
        """
        query:[bs,1,embed_dim]
        single_feat: B, N , H, W , embed_dim
        h: imgs heigh
        w: imgs width
        index: temporal imges index
        """

        assert h % self.win_h_num == 0 and w % self.win_w_num == 0 #
        B, N, H, W, C = single_feat.shape
        single_feat = single_feat.reshape(B*N, H, W, C) # B*N, H, W, embed_dim
        query = query.unsqueeze(1).repeat(1, N, 1, 1).view(B*N, 1, -1) # B*N, query_num, embed_dim
        feature_windos = rearrange(single_feat, "n (j h) (i w) c -> n (j i) (h w) c", j=self.win_h_num, i=self.win_w_num)
        _, q2, area_pix, _ = feature_windos.shape # B*N, win_h_num*self.win_w_num, win_area, embed_dim
        # 特征窗口取平均计算均值
        feature_win_mean = feature_windos.mean(2) # B*N, win_h_num*self.win_w_num, embed_dim
        
        # 特征计算tok权重
        feature_win_mean_detach, query_detach = feature_win_mean.detach(), query.detach()
        attn_logit = feature_win_mean_detach @ query_detach.transpose(-2, -1) # [B*N, win_h_num*self.win_w_num, embed_dim] * [B*N, embed_dim, query_num] -> # [B*N, win_h_num*self.win_w_num, query_num]
        topk_attn_logit, topk_index = torch.topk(attn_logit, k=self.topk, dim=1)
        
        r_index = topk_index.view(B*N, self.topk, 1, 1).expand(-1, -1, area_pix, self.embed_dim) # [B*N, topk, area_pix, embed_dim]
        topk_feature = torch.gather(feature_windos, dim=1, index=r_index) # [B*N, topk, area_pix, embed_dim]
        topk_feature = topk_feature.view(B*N, -1, self.embed_dim) # [B*N, topk*area_pix, embed_dim]
        _, topk_area_pix, _ = topk_feature.shape
        query_repeat = query.repeat(1, topk_area_pix, 1) # [B*N, topk*area_pix, embed_dim]
        tca_cross_attn_output, _ = self.tca_cross_attn(query_repeat, topk_feature, topk_feature) # [B*N, topk*area_pix, embed_dim]
        mutil_view_output = self.norm(tca_cross_attn_output + query_repeat) # B*N, H*W, embed_dim        
        output = mutil_view_output.view(B, N, topk_area_pix, -1).sum(dim=1) # B, H*W, embed_dim  
        return output
    
class Tcav1(nn.Module): # Topk cross attention
    def __init__(self, num_heads, embed_dim, config, query_num):
        super(Tcav1,self).__init__()
        self.config = config
        # self.bs = bs # hard code
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.win_h_num = self.config["win_h_num"]
        self.win_w_num = self.config["win_w_num"]
        self.topk = self.config["topk"]
        self.norm = nn.LayerNorm(self.embed_dim)
        self.dropout = nn.Dropout(0.1)
        self.tca_cross_attn = nn.MultiheadAttention(self.embed_dim, self.num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(self.embed_dim)
        self.query_num = query_num

    def forward(self, query,  single_feat, h, w, index, vis_feature=False, last_feature = False): 
        """
        query:[bs,query_num,embed_dim]
        single_feat: B, N , H, W , embed_dim
        h: imgs heigh
        w: imgs width
        index: temporal imges index
        """
        
        assert h % self.win_h_num == 0 and w % self.win_w_num == 0 
        # preprocess
        B, N, H, W, C = single_feat.shape
        single_feat = single_feat.reshape(B*N, H, W, C) 
        query = query.unsqueeze(1).repeat(1, N, 1, 1).view(B*N, self.query_num , -1) # bs, query_num, embed_dim -> bs, 1, query_num, embed_dim -> bs, N, query_num, embed_dim -> bs*N, query_num, embed_dim
        feature_windos = rearrange(single_feat, "n (j h) (i w) c -> n (j i) (h w) c", j=self.win_h_num, i=self.win_w_num) # bs*N, H, W, C -> bs*N, winds_num, wind_area_pix, embed_dim
        
        # detach attain index 
        _, winds_num, wind_area_pix, _ = feature_windos.shape 
        feature_win_mean = feature_windos.mean(2)  # bs*N, winds_num, wind_area_pix, embed_dim -> bs*N, winds_num, embed_dim
        feature_win_mean_detach = feature_win_mean.detach().unsqueeze(1).repeat(1, self.query_num, 1, 1) # bs*N, winds_num, embed_dim -> bs*N, 1, winds_num, embed_dim ->  bs*N, query_num, winds_num, embed_dim 
        query_detach = query.detach().unsqueeze(2).permute(0, 1, 3, 2) #  bs*N, query_num, embed_dim -> bs*N, query_num, 1, embed_dim
        attn_logit = feature_win_mean_detach @ query_detach #   bs*N, query_num, winds_num, embed_dim  *  bs*N, query_num, embed_dim, 1 ->  bs*N, query_num, winds_num, 1
        topk_attn_logit, topk_index = torch.topk(attn_logit, k=self.topk, dim=2) # bs*N, query_num, self.topk, 1,    bs*N, query_num, self.topk, 1
        r_index = topk_index.view(B*N,  self.query_num, self.topk, 1, 1).repeat(1, 1, 1, wind_area_pix, self.embed_dim) #  bs*N, query_num, self.topk, 1 -> bs*N, query_num, self.topk, 1, 1 -> bs*N, query_num, self.topk, wind_area_pix, embed_dim    
        
        # cross attentation
        gather_feature = feature_windos.unsqueeze(1).repeat(1, self.query_num, 1, 1, 1) # bs*N, winds_num, wind_area_pix, embed_dim ->  bs*N, 1, winds_num, wind_area_pix, embed_dim -> bs*N, query_num, winds_num, wind_area_pix, embed_dim
        topk_feature = torch.gather(gather_feature, dim=2, index=r_index) # bs*N, query_num, winds_num, wind_area_pix, embed_dim *  bs*N, query_num, self.topk, wind_area_pix, embed_dim -> bs*N, query_num, self.topk, wind_area_pix, embed_dim
        topk_feature = topk_feature.view(B*N, self.query_num, -1, self.embed_dim) # bs*N, query_num, self.topk, wind_area_pix, embed_dim -> bs*N, query_num, self.topk*wind_area_pix, embed_dim
        _, _, topk_area_pix, _ = topk_feature.shape
        query_repeat = query.unsqueeze(2).repeat(1, 1, topk_area_pix, 1) # bs*N, query_num, embed_dim -> bs*N, query_num, 1, embed_dim -> bs*N, query_num, topk_area_pix, embed_dim
        query_repeat_BN_num_query = query_repeat.view(B*N*self.query_num, topk_area_pix, self.embed_dim) # bs*N, query_num, topk_area_pix, embed_dim -> bs*N*query_num, topk_area_pix, embed_dim
        topk_feature_BN_num_query = topk_feature.view(B*N*self.query_num, topk_area_pix, self.embed_dim) # bs*N, query_num, topk_area_pix, embed_dim -> bs*N*query_num, topk_area_pix, embed_dim
        tca_cross_attn_output, _ = self.tca_cross_attn(query_repeat_BN_num_query, topk_feature_BN_num_query, topk_feature_BN_num_query) # bs*N*query_num, topk_area_pix, embed_dim * bs*N*query_num, topk_area_pix, embed_dim -> bs*N*query_num, topk_area_pix, embed_dim
        mutil_view_output = self.norm(tca_cross_attn_output.view(B*N, self.query_num, topk_area_pix, self.embed_dim)  + query_repeat) # bs*N, query_num, topk_area_pix, embed_dim
        output = mutil_view_output.view(B, N, self.query_num, topk_area_pix, self.embed_dim).sum(dim=1)  # bs*N, query_num, topk_area_pix, embed_dim ->  # bs, N, query_num, topk_area_pix, embed_dim -> bs, query_num, topk_area_pix, embed_dim
        return output # bs, query_num, topk_area_pix, embed_dim

from mmdet.models.utils.builder import TRANSFORMER
from mmcv.runner.base_module import BaseModule

class FeedForwardNetwork(nn.Module):
    def __init__(self, embed_dim, ffn_dim, dropout=0.1):
        super(FeedForwardNetwork, self).__init__()
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

@TRANSFORMER.register_module()
class TransformerBlock(nn.Module): # Topk cross attention
    def __init__(self, num_heads, embed_dims):
        super(TransformerBlock,self).__init__()
        self.embed_dim = embed_dims
        self.num_heads = num_heads
        self.ffn_dim = embed_dims*4
        self.mutiheadatten = nn.MultiheadAttention(embed_dims, num_heads, dropout=0.1, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        self.ffn = FeedForwardNetwork(embed_dims, self.ffn_dim, 0.1)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, qury, key, value):
        attn_output, _ = self.mutiheadatten(qury, key, value)
        qury = qury + self.dropout(attn_output)
        x = self.norm1(qury)
        ffn_output = self.ffn(x)
        x = x + self.dropout(ffn_output)
        x = self.norm2(x)
        return x


