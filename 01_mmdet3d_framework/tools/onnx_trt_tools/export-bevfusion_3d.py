# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv

from mmdet3d.apis import inference_multi_modality_detector, init_model
from mmdet3d.registry import VISUALIZERS
from torch import nn
import torch
import onnx
from onnxsim import simplify
import tools.onnx_trt_tools.exptool as exptool
import numpy as np
import torch.nn.functional as F
def to_numpy_float32(tensor):
    return tensor.detach().cpu().numpy().astype(np.float32) if tensor.requires_grad else tensor.cpu().numpy().astype(np.float32)

def parse_args():
    parser = ArgumentParser()
    # parser.add_argument('pcd', help='Point cloud file')
    # parser.add_argument('img', help='image file')
    # parser.add_argument('ann', help='ann file')
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
    parser.add_argument('save_root', help='Checkpoint file')
    parser.add_argument(  
        '--device', default='cuda:0', help='Device used for inference')  #cuda:0
    parser.add_argument(
        '--cam-type',
        type=str,
        default='CAM_FRONT',
        help='choose camera type to inference')
    args = parser.parse_args()
    return args


class SubclassCameraModule(nn.Module):
    def __init__(self, model):
        super(SubclassCameraModule, self).__init__()
        self.model = model

    def forward(self, img):
        B, N, C, H, W = img.size()
        img = img.view(B * N, C, H, W).contiguous()
        x = self.model.img_backbone(img)
        x = self.model.img_neck(x)

        if not isinstance(x, torch.Tensor):
            x = x[0]
        
        BN, C, H, W = x.size()
        x = x.view(B, int(BN / B), C, H, W)

        def get_cam_feats(self, x):
            B, N, C, fH, fW = x.shape

            x = x.view(B * N, C, fH, fW)

            x = self.depthnet(x)
            depth = x[:, :self.D].softmax(dim=1)
            # x = depth.unsqueeze(1) * x[:, self.D:(self.D + self.C)].unsqueeze(2)
            feat  = x[:, self.D : (self.D + self.C)].permute(0, 2, 3, 1)

            # x = x.view(B, N, self.C, self.D, fH, fW)
            # x = x.permute(0, 1, 3, 4, 5, 2)
            return feat,depth
        return get_cam_feats(self.model.view_transform, x)
    
class SubclasslidarModule(nn.Module):
    def __init__(self, model):
        super(SubclasslidarModule, self).__init__()
        self.model = model

    def forward(self, feats,coords,batch_size):
        x = self.model.pts_middle_encoder(feats, coords, batch_size)
        return x

class SubclassFuser(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.parent = parent

    def forward(self, features):
        if self.parent.fusion_layer is not None:
            x = self.parent.fusion_layer(features)
        else:
            assert len(features) == 1, features
            x = features[0]

        x = self.parent.pts_backbone(x)
        x = self.parent.pts_neck(x)
        return x

class SubclassHeadBBox(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.parent = parent

        # ["batch_score", "batch_rot", "batch_dim", "batch_center", "batch_height", "batch_vel"]
        self.classes_eye  = nn.Parameter(torch.eye(parent.bbox_head.num_classes).float())

    # @staticmethod
    # @auto_fp16(apply_to=("inputs", "classes_eye"))
    def head_forward(self, inputs, classes_eye):
        """Forward function for CenterPoint.
        Args:
            inputs (torch.Tensor): Input feature map with the shape of
                [B, 512, 128(H), 128(W)]. (consistent with L748)
        Returns:
            list[dict]: Output results for tasks.
        """
        batch_size = int(inputs.shape[0])
        lidar_feat = self.parent.bbox_head.shared_conv(inputs)

        #################################
        # image to BEV
        #################################
        lidar_feat_flatten = lidar_feat.view(
            batch_size, int(lidar_feat.shape[1]), -1
        )  # [BS, C, H*W]
        bev_pos = self.parent.bbox_head.bev_pos.to(lidar_feat.dtype).repeat(batch_size, 1, 1).to(lidar_feat.device)

        #################################
        # image guided query initialization
        #################################
        dense_heatmap = self.parent.bbox_head.heatmap_head(lidar_feat)
        heatmap = dense_heatmap.detach().sigmoid()
        padding = self.parent.bbox_head.nms_kernel_size // 2
        local_max = torch.zeros_like(heatmap)
        # equals to nms radius = voxel_size * out_size_factor * kenel_size
        local_max_inner = F.max_pool2d(
            heatmap, kernel_size=self.parent.bbox_head.nms_kernel_size, stride=1, padding=0
        )
        local_max[:, :, padding:(-padding), padding:(-padding)] = local_max_inner
        ## for Pedestrian & Traffic_cone in nuScenes
        if self.parent.bbox_head.test_cfg["dataset"] == "nuScenes":
            # local_max[
            #     :,
            #     8,
            # ] = F.max_pool2d(heatmap[:, 8], kernel_size=1, stride=1, padding=0)
            # local_max[
            #     :,
            #     9,
            # ] = F.max_pool2d(heatmap[:, 9], kernel_size=1, stride=1, padding=0)
            local_max[:, 8] = heatmap[:, 8]
            local_max[:, 9] = heatmap[:, 9]
        elif self.parent.bbox_head.test_cfg["dataset"] == "Waymo":  # for Pedestrian & Cyclist in Waymo
            # local_max[
            #     :,
            #     1,
            # ] = F.max_pool2d(heatmap[:, 1], kernel_size=1, stride=1, padding=0)
            # local_max[
            #     :,
            #     2,
            # ] = F.max_pool2d(heatmap[:, 2], kernel_size=1, stride=1, padding=0)
            local_max[:, 1] = heatmap[:, 1]
            local_max[:, 2] = heatmap[:, 2]
        heatmap = heatmap * (heatmap == local_max)
        heatmap = heatmap.view(batch_size, int(heatmap.shape[1]), -1)

        # top #num_proposals among all classes
        # top_proposals = heatmap.view(batch_size, -1).argsort(dim=-1, descending=True)[
        #     ..., : self.num_proposals
        # ]
        top_proposals = heatmap.view(batch_size, -1).topk(k=self.parent.bbox_head.num_proposals, dim=-1, largest=True)[1]
        top_proposals_class = top_proposals // int(heatmap.shape[-1])
        top_proposals_index = top_proposals % int(heatmap.shape[-1])
        query_feat = lidar_feat_flatten.gather(
            index=top_proposals_index[:, None, :].expand(
                -1, lidar_feat_flatten.shape[1], -1
            ),
            dim=-1,
        )
        self.parent.bbox_head.query_labels = top_proposals_class

        # add category embedding
        # self.one_hot = F.one_hot(top_proposals_class, num_classes=self.num_classes).permute(
        #     0, 2, 1
        # ).half()
        self.parent.bbox_head.one_hot = classes_eye.index_select(0, top_proposals_class.view(-1))[None].permute(
            0, 2, 1
        )
        query_cat_encoding = self.parent.bbox_head.class_encoding(self.parent.bbox_head.one_hot)
        query_feat += query_cat_encoding

        query_pos = bev_pos.gather(
            index=top_proposals_index[:, None, :]
            .permute(0, 2, 1)
            .expand(-1, -1, bev_pos.shape[-1]),
            dim=1,
        )

        #################################
        # transformer decoder layer (LiDAR feature as K,V)
        #################################
        ret_dicts = []
        for i in range(self.parent.bbox_head.num_decoder_layers):
            prefix = "last_" if (i == self.parent.bbox_head.num_decoder_layers - 1) else f"{i}head_"

            # Transformer Decoder Layer
            # :param query: B C Pq    :param query_pos: B Pq 3/6
            ####################dzf######################
            query_feat = self.parent.bbox_head.decoder[i](
                query_feat, 
                key=lidar_feat_flatten, 
                query_pos=query_pos, 
                key_pos=bev_pos
            )
            ####################dzf######################

            # Prediction
            res_layer = self.parent.bbox_head.prediction_heads[i](query_feat)
            res_layer["center"] = res_layer["center"] + query_pos.permute(0, 2, 1)
            first_res_layer = res_layer
            ret_dicts.append(res_layer)

            # for next level positional embedding
            query_pos = res_layer["center"].detach().clone().permute(0, 2, 1)

        #################################
        # transformer decoder layer (img feature as K,V)
        #################################
        ret_dicts[0]["query_heatmap_score"] = heatmap.gather(
            index=top_proposals_index[:, None, :].expand(-1, self.parent.bbox_head.num_classes, -1),
            dim=-1,
        )  # [bs, num_classes, num_proposals]
        ret_dicts[0]["dense_heatmap"] = dense_heatmap

        if self.parent.bbox_head.auxiliary is False:
            # only return the results of last decoder layer
            return ret_dicts[-1]

        # return all the layer's results for auxiliary superivison
        new_res = {}
        for key in ret_dicts[0].keys():
            if key not in ["dense_heatmap", "dense_heatmap_old", "query_heatmap_score"]:
                new_res[key] = torch.cat(
                    [ret_dict[key] for ret_dict in ret_dicts], dim=-1
                )
            else:
                new_res[key] = ret_dicts[0][key]
        return new_res
 
    def get_bboxes(self, preds_dict):
        """Generate bboxes from bbox head predictions.
        Args:
            preds_dicts (tuple[list[dict]]): Prediction results.
        Returns:
            list[list[dict]]: Decoded bbox, scores and labels for each layer & each batch
        """
        # batch_score = preds_dict["heatmap"][..., -self.num_proposals :].sigmoid()
        batch_score = preds_dict["heatmap"].sigmoid()
        # if self.loss_iou.loss_weight != 0:
        #    batch_score = torch.sqrt(batch_score * preds_dict['iou'][..., -self.num_proposals:].sigmoid())
        one_hot = F.one_hot(
            self.parent.bbox_head.query_labels, 
            num_classes=self.parent.bbox_head.num_classes).permute(0, 2, 1)
        batch_score = batch_score * preds_dict["query_heatmap_score"] * one_hot
        # batch_center = preds_dict["center"][..., -self.num_proposals :]
        # batch_height = preds_dict["height"][..., -self.num_proposals :]
        # batch_dim = preds_dict["dim"][..., -self.num_proposals :]
        # batch_rot = preds_dict["rot"][..., -self.num_proposals :]
        # batch_vel = None
        # if "vel" in preds_dict:
        #     batch_vel = preds_dict["vel"][..., -self.num_proposals :]
        batch_center = preds_dict["center"]
        batch_height = preds_dict["height"]
        batch_dim = preds_dict["dim"]
        batch_rot = preds_dict["rot"]
        batch_vel = None
        if "vel" in preds_dict:
            batch_vel = preds_dict["vel"]

        return [batch_score, batch_rot, batch_dim, batch_center, batch_height, batch_vel]

    def forward(self, x):
            if self.parent.with_bbox_head: 
                pred_dict = self.head_forward(x, self.classes_eye)
                return self.get_bboxes(pred_dict)
            

def main(args):
    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)

    # # test a single image and point cloud sample
    # data = inference_multi_modality_detector(model, args.pcd, args.img, args.ann, args.cam_type)
    # B, N, C, H, W = data['inputs']['img'].unsqueeze(dim=0).size()
    # img = data['inputs']['imgs']
    save_root=args.save_root
    img=torch.randn(1, 7, 3, 480, 800).cuda() 
    img_feat_downsample = torch.zeros(1, 80, 360, 360).cuda()

    voxels = torch.zeros(1, 5).cuda()
    coors  = torch.zeros(1, 4).int().cuda()
    batch_size = 1

    camera_features = torch.randn(1, 80, 180, 180).cuda()
    lidar_features  = torch.randn(1, 256, 180, 180).cuda()

    head_input =torch.randn(1, 512, 180, 180).cuda()

    camera_infer = SubclassCameraModule(model).eval()
    downsample_model = model.view_transform.downsample.eval()
    fuser_model = SubclassFuser(model).cuda().eval()
    headbbox_model = SubclassHeadBBox(model).cuda().eval()


    with torch.no_grad():
        #【1】转camera_backbone
        camera_backbone_onnx = f"{save_root}/camera.backbone.onnx"
        torch.onnx.export(
                camera_infer,
                (img),
                camera_backbone_onnx,
                input_names=["img"],
                output_names=["camera_feature","camera_depth_weights"],
                opset_version=11,
                do_constant_folding=True,
            )
        onnx_orig = onnx.load(camera_backbone_onnx)
        onnx_simp, check = simplify(onnx_orig)
        assert check, "Simplified ONNX model could not be validated"
        onnx.save(onnx_simp, camera_backbone_onnx)
        print(f"🚀 The export is completed. ONNX save as {camera_backbone_onnx} 🤗, Have a nice day~")

        #【2】转camera_vtransform
        camera_vtransform_onnx = f"{save_root}/camera.vtransform.onnx"
        torch.onnx.export(
            downsample_model,
            img_feat_downsample,
            camera_vtransform_onnx,
            input_names=["feat_in"],
            output_names=["feat_out"],
            opset_version=11,
            do_constant_folding=True,
        )
        print(f"🚀 The export is completed. ONNX save as {camera_vtransform_onnx} 🤗, Have a nice day~")

        #【3】转lidar_backbone
        lidar_backbone_onnx = f"{save_root}/lidar.backbone.xyz.onnx"
        exptool.export_onnx(model.pts_middle_encoder, voxels, coors, batch_size, 0, lidar_backbone_onnx)    
        print(f"🚀 The export is completed. ONNX save as {lidar_backbone_onnx} 🤗, Have a nice day~")

        #【4】转fuser
        fuser_onnx_path = f"{save_root}/fuser.onnx"
        torch.onnx.export(fuser_model, [camera_features, lidar_features], fuser_onnx_path, opset_version=11, 
            input_names=["camera", "lidar"],
            output_names=["middle"],
        )
        print(f"🚀 The export is completed. ONNX save as {fuser_onnx_path} 🤗, Have a nice day~")


        #【5】转boxhead
        boxhead_onnx_path = f"{save_root}/head.bbox.onnx"
        torch.onnx.export(headbbox_model, head_input, boxhead_onnx_path, opset_version=11,
            # verbose=True,
            do_constant_folding=False,       
            input_names=["middle"],
            output_names=["score", "rot", "dim", "reg", "height", "vel"],
        )
       
        onnx_orig = onnx.load(boxhead_onnx_path)
        onnx_simp, check = simplify(onnx_orig)
        assert check, "Simplified ONNX model could not be validated"
        onnx.save(onnx_simp, boxhead_onnx_path)
        print(f"🚀 The export is completed. ONNX save as {boxhead_onnx_path} 🤗, Have a nice day~")

           
    # img_bin=to_numpy_float32(img)
    # img_bin= img_bin.astype(np.float32)
    # img_bin_path= f"{save_root}/input_img.bin"
    # img_bin.tofile(img_bin_path)

if __name__ == '__main__':
    args = parse_args()
    main(args)
