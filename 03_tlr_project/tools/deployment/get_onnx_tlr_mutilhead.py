# Copyright (c) Hozon. All rights reserved.
import asyncio
from argparse import ArgumentParser

from mmdet.apis import init_detector
from mmcv import Config
import os
import torch
import onnx
import os
import onnxruntime
from onnxsim import simplify
from os import path as osp
import torch.nn.functional as F
import numpy as np
from einops import rearrange


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--config', default='/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/e2e_tlr_two_sensorv_mutil_head_sequence.py', help='Config file')
    parser.add_argument('--checkpoint', default='/nas_fsd3/wsy/code/Tlr_Sequence/train_model/tlr_e2e_sequence_base/latest.pth',help='Checkpoint file')
    parser.add_argument('--input-shape', default=(3, 480, 1440),help='Checkpoint file')
    parser.add_argument('--out-file', default='/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_mutilhead', help='Path to output file')
    parser.add_argument('--out-name', default='tlrmutilhead.onnx', help='Path to output file')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--score-thr', type=float, default=0.3, help='bbox score threshold')
    parser.add_argument(
        '--async-test',
        action='store_true',
        help='whether to set async options for async inference.')
    args = parser.parse_args()
    return args

class ModelNet(torch.nn.Module):
    def __init__(self,config_file, checkpoint_file, device, cfg, out_bin_path):
        super().__init__()
        self.device = device
        self.model = init_detector(config_file, checkpoint_file, device=device)
        self.cfg = cfg
        self.win_h_num = self.cfg.model.task_heads[1].E2eEncoder.spatial_atten_config['win_h_num']
        self.win_w_num = self.cfg.model.task_heads[1].E2eEncoder.spatial_atten_config['win_w_num']
        self.topk = self.cfg.model.task_heads[1].E2eEncoder.spatial_atten_config['topk']
        self.embed_dim = self.cfg.model.task_heads[1].E2eEncoder.embed_dim
        self.query_num = self.cfg.model.task_heads[1].E2eEncoder['num_query']
        self.query = self.model.task_heads[1].query_embed.weight
        self.dump(out_bin_path, self.query.unsqueeze(0))

    
    def dump(self, save_name, feature):
        if feature.requires_grad:
            save_feature = feature.detach().cpu().numpy().astype(np.float32)
        else:
            save_feature = feature.cpu().numpy().astype(np.float32)
        
        np.save(save_name+'.npy', save_feature)
        save_feature.tofile(save_name+'.bin')
        
    def Tca_onnx(self, query, vectors):
        vectors = vectors.permute(0, 2, 3, 1)
        feature_windos = rearrange(vectors, "n (j h) (i w) c -> n (j i) (h w) c", j=self.win_h_num, i=self.win_w_num)
        _, q2, area_pix, _ = feature_windos.shape # B*N, win_h_num*self.win_w_num, win_area, embed_dim
        feature_win_mean = feature_windos.mean(2) # B*N, win_h_num*self.win_w_num, embed_dim
        query = query.repeat(2, 1, 1) # B*N, query_num, embed_dim
        feature_win_mean_detach, query_detach = feature_win_mean, query
        attn_logit = feature_win_mean_detach @ query_detach.transpose(-2, -1) # [B*N, win_h_num*self.win_w_num, embed_dim] * [B*N, embed_dim, query_num] -> # [B*N, win_h_num*self.win_w_num, query_num]
        topk_attn_logit, topk_index = torch.topk(attn_logit, k=self.topk, dim=1)
        r_index = topk_index.view(2, self.topk, 1, 1).expand(-1, -1, area_pix, self.embed_dim) # [B*N, topk, area_pix, embed_dim]
        topk_feature = torch.gather(feature_windos, dim=1, index=r_index) # [B*N, topk, area_pix, embed_dim]
        topk_feature = topk_feature.view(2, -1, self.embed_dim) # [B*N, topk*area_pix, embed_dim]
        _, topk_area_pix, _ = topk_feature.shape
        query_repeat = query.repeat(1, topk_area_pix, 1) # [B*N, topk*area_pix, embed_dim]
        tca_cross_attn_output, _ = self.model.task_heads[0].E2eTlrEncoder.crossModule.tca_cross_attn(query_repeat, topk_feature, topk_feature) # [B*N, topk*area_pix, embed_dim]
        mutil_view_output = self.model.task_heads[0].E2eTlrEncoder.crossModule.norm(tca_cross_attn_output + query_repeat) # B*N, H*W, embed_dim        
        output = mutil_view_output.view(1, 2, topk_area_pix, -1).sum(dim=1) # B, H*W, embed_dim  
        
        return output

    def Tca_onnxv1(self, query, vectors):
        # 前处理数据
        vectors = vectors.permute(0, 2, 3, 1)
        feature_windos = rearrange(vectors, "n (j h) (i w) c -> n (j i) (h w) c", j=self.win_h_num, i=self.win_w_num)
        query = query.repeat(2, 1, 1) # B*N, query_num, embed_dim

        # detach attentation index 
        _, winds_num, wind_area_pix, _ = feature_windos.shape # B*N, win_h_num*self.win_w_num, win_area, embed_dim
        feature_win_mean = feature_windos.mean(2) # B*N, win_h_num*self.win_w_num, embed_dim
        feature_win_mean_detach = feature_win_mean.detach().unsqueeze(1).repeat(1, self.query_num, 1, 1) # bs*N, winds_num, embed_dim -> bs*N, 1, winds_num, embed_dim ->  bs*N, query_num, winds_num, embed_dim 
        query_detach = query.detach().unsqueeze(2).permute(0, 1, 3, 2) #  bs*N, query_num, embed_dim -> bs*N, query_num, 1, embed_dim
        attn_logit = feature_win_mean_detach @ query_detach #   bs*N, query_num, winds_num, embed_dim  *  bs*N, query_num, embed_dim, 1 ->  bs*N, query_num, winds_num, 1
        topk_attn_logit, topk_index = torch.topk(attn_logit, k=self.topk, dim=2) # bs*N, query_num, self.topk, 1,    bs*N, query_num, self.topk, 1
        r_index = topk_index.view(2,  self.query_num, self.topk, 1, 1).repeat(1, 1, 1, wind_area_pix, self.embed_dim) #  bs*N, query_num, self.topk, 1 -> bs*N, query_num, self.topk, 1, 1 -> bs*N, query_num, self.topk, wind_area_pix, embed_dim    

        # cross attentation
        gather_feature = feature_windos.unsqueeze(1).repeat(1, self.query_num, 1, 1, 1) # bs*N, winds_num, wind_area_pix, embed_dim ->  bs*N, 1, winds_num, wind_area_pix, embed_dim -> bs*N, query_num, winds_num, wind_area_pix, embed_dim
        topk_feature = torch.gather(gather_feature, dim=2, index=r_index) # bs*N, query_num, winds_num, wind_area_pix, embed_dim *  bs*N, query_num, self.topk, wind_area_pix, embed_dim -> bs*N, query_num, self.topk, wind_area_pix, embed_dim
        topk_feature = topk_feature.view(2, self.query_num, -1, self.embed_dim) # bs*N, query_num, self.topk, wind_area_pix, embed_dim -> bs*N, query_num, self.topk*wind_area_pix, embed_dim
        _, _, topk_area_pix, _ = topk_feature.shape
        query_repeat = query.unsqueeze(2).repeat(1, 1, topk_area_pix, 1) # bs*N, query_num, embed_dim -> bs*N, query_num, 1, embed_dim -> bs*N, query_num, topk_area_pix, embed_dim
        query_repeat_BN_num_query = query_repeat.view(2*self.query_num, topk_area_pix, self.embed_dim) # bs*N, query_num, topk_area_pix, embed_dim -> bs*N*query_num, topk_area_pix, embed_dim
        topk_feature_BN_num_query = topk_feature.view(2*self.query_num, topk_area_pix, self.embed_dim) # bs*N, query_num, topk_area_pix, embed_dim -> bs*N*query_num, topk_area_pix, embed_dim
        tca_cross_attn_output, _ = self.model.task_heads[1].E2eTlrEncoder.crossModule.tca_cross_attn(query_repeat_BN_num_query, topk_feature_BN_num_query, topk_feature_BN_num_query) # bs*N*query_num, topk_area_pix, embed_dim * bs*N*query_num, topk_area_pix, embed_dim -> bs*N*query_num, topk_area_pix, embed_dim
        mutil_view_output = self.model.task_heads[1].E2eTlrEncoder.crossModule.norm(tca_cross_attn_output.view(2, self.query_num, topk_area_pix, self.embed_dim)  + query_repeat) # bs*N, query_num, topk_area_pix, embed_dim
        output = mutil_view_output.view(1, 2, self.query_num, topk_area_pix, self.embed_dim).sum(dim=1)  # bs*N, query_num, topk_area_pix, embed_dim ->  # bs, N, query_num, topk_area_pix, embed_dim -> bs, query_num, topk_area_pix, embed_dim
        return output # bs, query_num, topk_area_pix, embed_dim
        
    def forward(self, x, pre_query, query):
        # backbone
        img_backbone_feats = self.model.backbone(x)
        # neck
        img_neck_feats = self.model.neck(img_backbone_feats)
        
        # tlr2d head
        tlr2d_task_out = self.model.task_heads[0](img_neck_feats)
        tlr2d_results =  self.model.task_heads[0].get_onnx_decode_bboxes(*tlr2d_task_out)

        # e2etlr head
        img_last_feat = img_neck_feats[-1]
        # down_conv 
        vectors = self.model.task_heads[1].down_conv(img_last_feat)
        # e2e encode
        # temporal attentation 
        temporal_output = self.model.task_heads[1].E2eTlrEncoder.temporalModule(query, pre_query)
        crossattn_output = self.Tca_onnxv1(temporal_output, vectors)   
        output = crossattn_output.mean(2)
        output = self.model.task_heads[1].E2eTlrEncoder.temporal_cross_mlp(output) + output
        encode_output = self.model.task_heads[1].E2eTlrEncoder.norm(output)
        agent_all_feature_bc = self.model.task_heads[1].decoder_mlp_query_bc(encode_output[:,0,:])
        agent_all_feature_other = self.model.task_heads[1].decoder_mlp_query_other(encode_output[:,1,:])
        bc_output = self.model.task_heads[1].bc_head(agent_all_feature_bc)
        ta_output = self.model.task_heads[1].ta_head(agent_all_feature_other)
        lf_output = self.model.task_heads[1].lf_head(agent_all_feature_other)
        st_output = self.model.task_heads[1].st_head(agent_all_feature_other)
        bc_pred = self.model.task_heads[1].bc_head_class(bc_output)
        ta_pred = self.model.task_heads[1].ta_head_class(ta_output)
        lf_pred = self.model.task_heads[1].lf_head_class(lf_output)
        st_pred = self.model.task_heads[1].st_head_class(st_output)   
        
        bc_pred = F.softmax(bc_pred, dim=1) 
        ta_pred = F.softmax(ta_pred, dim=1)
        lf_pred = F.softmax(lf_pred, dim=1) 
        st_pred = F.softmax(st_pred, dim=1) 

        outs = []
        Tlr_cls_scores, Tlr_cls_bboxes, Tlr_objectness, Tlr_shape, Tlr_color = tlr2d_results
        outs.append(torch.cat([Tlr_cls_scores, Tlr_cls_bboxes, Tlr_objectness.unsqueeze(-1), Tlr_shape, Tlr_color], dim=-1))
        
        e2etlr_results = torch.cat([bc_pred, ta_pred, lf_pred, st_pred], dim=-1)
        outs.append(e2etlr_results)
        outs.append(encode_output)
        return outs



def export_inference(model, input_feature, out_root, out_name):
    smoke_onnx_path = osp.join(out_root, out_name)
    torch.onnx.export(
        model,
        input_feature,
        smoke_onnx_path,
        export_params=True,
        opset_version=11,
        input_names=["image", "pre_query", 'query'],
        output_names = ["Tlr2d_output", "e2eTlr_output", "e2eTlr_hidden_output"],
        keep_initializers_as_inputs=True,
        do_constant_folding=True)
    print("pfe module export success: ", smoke_onnx_path)
    return smoke_onnx_path


def check_model(model_path):
    onnx_model = onnx.load(model_path)
    onnx.checker.check_model(onnx_model)


def main(args):
    # build the model from a config file and a checkpoint file
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                import sys
                cur_dir = os.getcwd()
                sys.path.append(cur_dir)
                plg_lib = importlib.import_module(_module_path)
                # plg_lib = importlib.import_module('projects.mmdet3d_plugin')
                #plg_lib = importlib.import_module('.mmdet3d_plugin', package = 'projects')
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

    out_root =  args.out_file
    os.makedirs(out_root, exist_ok=True)
    out_name = args.out_name
    out_bin_path = os.path.join(out_root, 'query')
    
    device='cuda'
    model = ModelNet(args.config, args.checkpoint, device=args.device, cfg=cfg, out_bin_path=out_bin_path).eval()
    model = model.to(device)

    input_shape = args.input_shape
    input_feature = torch.randn(2, *input_shape)   
    input_feature = input_feature.to(device)

    pre_state_feature = torch.zeros((1,2,cfg.model.task_heads[1].E2eEncoder.embed_dim)).to(device)
    query = model.query.unsqueeze(0)
    smoke_onnx_path = export_inference(model, (input_feature, pre_state_feature, query), out_root, out_name)
    #check model
    check_model(smoke_onnx_path)
    onnx_model = onnx.load(smoke_onnx_path)
    model_simp, check = simplify(onnx_model)
    output_simplify_path = osp.join(out_root, 'simplify' + out_name)
    onnx.save(model_simp, output_simplify_path)
    assert check, "Simplified ONNX model could not be validated"


if __name__ == '__main__':
    args = parse_args()
    main(args)
