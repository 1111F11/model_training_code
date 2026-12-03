import os
import cv2
import mmcv
import json
from tqdm import tqdm
import torch
import torch.nn.functional as F
from mmcv.runner import load_checkpoint
from mmdet.core import get_classes
from mmdet.models import build_detector
import warnings
from pathlib import Path
from tlr_tools.tlr_map import *
from tlr_tools.tlr_tools_utils import *
from argparse import ArgumentParser
from einops import rearrange

def parse_args():
    parser = ArgumentParser()
    args = parser.parse_args()
    return args

def init_detector(config, checkpoint=None, device='cuda:0', cfg_options=None):
    if isinstance(config, (str, Path)):
        config = mmcv.Config.fromfile(config)
    elif not isinstance(config, mmcv.Config):
        raise TypeError('config must be a filename or Config object, '
                        f'but got {type(config)}')
    if cfg_options is not None:
        config.merge_from_dict(cfg_options)
    if 'pretrained' in config.model:
        config.model.pretrained = None
    
    if hasattr(config, 'plugin'):
        if config.plugin:
            import importlib
            if hasattr(config, 'plugin_dir'):
                plugin_dir = config.plugin_dir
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
                _module_dir = os.path.dirname(config.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)    
    
    elif 'init_cfg' in config.model.backbone:
        config.model.backbone.init_cfg = None
    config.model.train_cfg = None
    model = build_detector(config.model, test_cfg=config.get('test_cfg'))
    if checkpoint is not None:
        checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
        if 'CLASSES' in checkpoint.get('meta', {}):
            model.CLASSES = checkpoint['meta']['CLASSES']
        else:
            warnings.simplefilter('once')
            warnings.warn('Class names are not saved in the checkpoint\'s '
                          'meta data, use COCO classes by default.')
            model.CLASSES = get_classes('coco')
    model.cfg = config  # save the config in the model for convenience
    model.to(device)
    model.eval()

    if device == 'npu':
        from mmcv.device.npu import NPUDataParallel
        model = NPUDataParallel(model)
        model.cfg = config

    return model
    
class ModelNet(torch.nn.Module):
    def __init__(self, config_file, checkpoint_file, resize_region, device):
        super().__init__()
        self.device = device
        self.model = init_detector(config_file, checkpoint_file, device=device)
        self.cfg = mmcv.Config.fromfile(config_file)
        self.query = self.model.task_heads[1].query_embed.weight.reshape(1, 2, 256)
        self.pre_query = self.query
        self.win_h_num = self.cfg.model.task_heads[1].E2eEncoder.spatial_atten_config['win_h_num']
        self.win_w_num = self.cfg.model.task_heads[1].E2eEncoder.spatial_atten_config['win_w_num']
        self.topk = self.cfg.model.task_heads[1].E2eEncoder.spatial_atten_config['topk']
        self.embed_dim = self.cfg.model.task_heads[1].E2eEncoder.embed_dim
        self.query_num = self.cfg.model.task_heads[1].E2eEncoder['num_query']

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

    def forward(self, img, pre_query=None):
        B, T, N, C, H, W = img.size()
        img = img.view(B * T * N, C, H, W)
        features = self.model.extract_feat(img)
        results = dict()

        ### e2etlr head ###
        sizeinfo = [B, T, N]
        last_feature = features[-1]
        vectors = self.model.task_heads[1].down_conv(last_feature)
        
        ### e2e encode ###
        #### temporal attentation ###
        temporal_output = self.model.task_heads[1].E2eTlrEncoder.temporalModule(self.query, pre_query)
        crossattn_output = self.Tca_onnxv1(temporal_output, vectors)   
        output = crossattn_output.mean(2)
        output = self.model.task_heads[1].E2eTlrEncoder.temporal_cross_mlp(output) + output
        encode_output = self.model.task_heads[1].E2eTlrEncoder.norm(output)

        ### e2e decode ###
        agent_all_feature_bc = self.model.task_heads[1].decoder_mlp_query_bc(encode_output[:,0,:])
        agent_all_feature_other = self.model.task_heads[1].decoder_mlp_query_other(encode_output[:,1,:])
        bc_output = self.model.task_heads[1].bc_head(agent_all_feature_bc)
        ta_output = self.model.task_heads[1].ta_head(agent_all_feature_other)
        lf_output = self.model.task_heads[1].lf_head(agent_all_feature_other)
        st_output = self.model.task_heads[1].st_head(agent_all_feature_other)
        ri_output = self.model.task_heads[1].ri_head(agent_all_feature_other)

        bc_pred = self.model.task_heads[1].bc_head_class(bc_output)
        ta_pred = self.model.task_heads[1].ta_head_class(ta_output)
        lf_pred = self.model.task_heads[1].lf_head_class(lf_output)
        st_pred = self.model.task_heads[1].st_head_class(st_output)   
        ri_pred = self.model.task_heads[1].ri_head_class(ri_output) 

        bc_pred = F.softmax(bc_pred, dim=1) 
        ta_pred = F.softmax(ta_pred, dim=1)
        lf_pred = F.softmax(lf_pred, dim=1) 
        st_pred = F.softmax(st_pred, dim=1)
        ri_pred = F.sigmoid(ri_pred)
        e2etlr_results = torch.cat([bc_pred, ta_pred, lf_pred, st_pred, ri_pred], dim=-1)
        results[self.model.task_heads[1].task_name] = e2etlr_results
        return results, encode_output
    
def inference_frame(data_infos, model, args):  
    ### build dataset ###
    e2etlr_json_dataset = E2etlrJsonDataset(args, data_infos)
    e2etlr_data_loader = DataLoader(e2etlr_json_dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    query_weight = np.fromfile(args.query_weight_path, dtype=np.float32).reshape(1,2,256)
    pre_query = torch.tensor(query_weight).reshape(1, 2, 256).to(args.device)

    ### inference model and vis images ###
    with torch.no_grad():
        for datas in tqdm(e2etlr_data_loader, total=len(e2etlr_data_loader)):
            imgs, imgs_paths, _ = datas
            imgs = imgs.to(args.device)
            results, pre_query = model(imgs, pre_query)        
            eletlr_pred_results = results['e2etlr'].detach().cpu().numpy()
        
            ### e2etlr result decode and vis images ###
            for index in range(imgs.shape[0]):
                broadcategory_output = eletlr_pred_results[index][:2]
                turn_around_output = eletlr_pred_results[index][2:5]
                left_output = eletlr_pred_results[index][5:8]
                straight_output = eletlr_pred_results[index][8:11]
                right_output = eletlr_pred_results[index][11:]

                bc_pred_labels = np.argmax(broadcategory_output, axis = -1)
                ta_pred_labels = np.argmax(turn_around_output, axis = -1)
                lf_pred_labels = np.argmax(left_output, axis = -1)
                st_pred_labels = np.argmax(straight_output, axis = -1)
                ri_pred_labels = np.argmax(right_output, axis = -1)

                bc_pred_name = broadcategory_num2name[bc_pred_labels.item()]
                ta_pred_name = turn_around_num2name[ta_pred_labels.item()]
                lf_pred_name = left_num2name[lf_pred_labels.item()]
                st_pred_name = straight_num2name[st_pred_labels.item()]
                ri_pred_name = right_num2name[ri_pred_labels.item()]

                right_score = np.max(right_output, axis = -1)
                if right_score < args.e2etlrrighthreshold:
                    ri_pred_name = 'ignore'

                img_txt_infos = []
                text_info = e2e_type_names[0] +'_score: '+ str("{:.4f}".format(broadcategory_output[0].item())) + " , " +  str("{:.4f}".format(broadcategory_output[1].item()))   + "  " + \
                            bc_pred_name
                img_txt_infos.append(text_info)
                text_info = e2e_type_names[1] +'_score: '+ str("{:.4f}".format(turn_around_output[0].item())) + " , " +  str("{:.4f}".format(turn_around_output[1].item()))   + "  " + \
                                str("{:.4f}".format(turn_around_output[2].item())) + " , " + ta_pred_name
                img_txt_infos.append(text_info)
                text_info = e2e_type_names[2] +'_score: '+ str("{:.4f}".format(left_output[0].item())) + " , " +  str("{:.4f}".format(left_output[1].item()))   + "  " + \
                                str("{:.4f}".format(left_output[2].item())) + " , " + lf_pred_name
                img_txt_infos.append(text_info)
                text_info = e2e_type_names[3] +'_score: '+ str("{:.4f}".format(straight_output[0].item())) + " , " +  str("{:.4f}".format(straight_output[1].item()))   + "  " + \
                                str("{:.4f}".format(straight_output[2].item())) + " , " + st_pred_name
                img_txt_infos.append(text_info)
                text_info = e2e_type_names[4] +'_score: '+ str("{:.4f}".format(right_output[0].item())) + " , " +  str("{:.4f}".format(right_output[1].item()))   + "  " + \
                                str("{:.4f}".format(right_output[2].item())) + " , " + ri_pred_name
                img_txt_infos.append(text_info)

                ### vis images ####
                front_img = cv2.imread(imgs_paths['front_img_path'][index])
                fishfront_img = cv2.imread(imgs_paths['fishfront_img_path'][index])
                save_image = cv2.hconcat([front_img, fishfront_img])
                cv2.putText(save_image, img_txt_infos[0], (200,1800), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 0, 255), 4)
                cv2.putText(save_image, img_txt_infos[1], (200,2000), cv2.FONT_HERSHEY_SIMPLEX, 3,  (0, 255, 0), 4)
                cv2.putText(save_image, img_txt_infos[2], (4000,1600), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 0, 0), 4)
                cv2.putText(save_image, img_txt_infos[3], (4000,1800), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 255, 0), 4)
                cv2.putText(save_image, img_txt_infos[4], (4000,2000), cv2.FONT_HERSHEY_SIMPLEX, 3,  (255, 255, 0), 4)
                image_save_path = os.path.join(args.save_path, os.path.basename(imgs_paths['front_img_path'][index]))
                cv2.imwrite(image_save_path, save_image)       
             
def listfile(args, model):
    ### load data json ###
    with open(args.json_path, 'r') as json_file:
        json_infos = json.load(json_file)

    ### prepare data json ###
    data_infos = []
    num_len = len(json_infos)
    for index in range(num_len - args.extract_frame_model[-1]):
        if index % args.vis_step_num != 0 and index != 0:
            continue
        sequnce_images = json_infos[index:index + args.extract_frame_model[1]]
        data_info = dict()
        data_info['seqimgs'] = []
        data_info['seqlabels'] = []
        data_info['seqimgsname'] = sequnce_images[-1]['image_71']
        for i in range(args.extract_frame_model[1]):
            image_71_path = os.path.join(args.data_root, 'front_narrow', sequnce_images[i]['image_71'])
            image_73_path = os.path.join(args.data_root, 'front_wide', sequnce_images[i]['image_73'])
            data_info['seqimgs'].append([image_71_path, image_73_path])
        data_infos.append(data_info)
 
    ### inference ###
    inference_frame(data_infos, model, args)

if __name__ == "__main__":
    ### make args ###
    args = parse_args()

    ### set input data info ###
    args.data_root = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/badcase/badcase_label/day/day3.29/EP41-ORIN-0S01-00G_FULL_MCAP_02.16.18_20240318-133830_12.mcap'
    json_name = 'match_result.json'
    # json_name = 'label_data_tlr_orin/model_data_distribution_small.json'
    args.json_path = os.path.join(args.data_root, json_name)

    ### set model info ###
    args.config_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/projects_2d/configs/Tlr/Hozon_tlr_mutilhead_sequence.py"
    args.checkpoint_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/train_model/tlr_sequence_base_1.26/epoch_50.pth"
    args.query_weight_path = '/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_mutilhead_sequence_1.6/query.bin'

    ### set output info ###
    save_path = "/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/badcase/history"
    save_folder_name = "EP41-ORIN-0S01-00G_FULL_MCAP_02.16.18_20240318-133830_12.mcap"
    args.save_path = os.path.join(save_path, save_folder_name)
    os.makedirs(args.save_path, exist_ok=True)
    
    ### set other info ###
    args.crop_region = [[0, 960, 480, 3360], [360, 1000, 960, 2880]]
    args.resize_region = [1920, 640]
    args.vis_type_names = ['broadcategory', 'turn_around', 'left', 'straight']
    args.extract_frame_model = ['interval_continuous_frame_extraction', 1] # 这里要设置为1
    args.vis_step_num = 3
    args.num_workers = 30
    args.e2etlrrighthreshold = 0.85
    args.device = 'cuda'
    
    model = ModelNet(args.config_path, args.checkpoint_path, args.resize_region, device=args.device).eval()

    ### run ###
    listfile(args, model)
