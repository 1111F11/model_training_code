# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv
import numpy as np
from mmdet3d.apis import inference_multi_modality_detector, init_model
from mmdet3d.registry import VISUALIZERS
from torch import nn
from torch.nn import functional as F
import torch
import onnx
from onnx import numpy_helper, helper
from onnxsim import simplify

def parse_args():
    parser = ArgumentParser()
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

def convert_input_nhwc_nchw(model):
    batch_dim = 1
    dim_list = [dim_val.dim_value for dim_val in model.graph.input[0].type.tensor_type.shape.dim]
    dim_list.insert(0, batch_dim)
    dim_list = np.array(dim_list)[[0, 3, 1, 2]]

    input_node = onnx.helper.make_tensor_value_info(model.graph.input[0].name, onnx.TensorProto.FLOAT,
                                                    dim_list.tolist())

    model.graph.input.remove(model.graph.input[0])
    model.graph.input.insert(0, input_node)

    dim_list = [dim_val.dim_value for dim_val in model.graph.output[0].type.tensor_type.shape.dim]
    dim_list.insert(0, batch_dim)
    dim_list.insert(2, 1)
    dim_list = np.array(dim_list)[[0, 3, 1, 2]]

    out_node = onnx.helper.make_tensor_value_info(model.graph.output[0].name, onnx.TensorProto.FLOAT,
                                                    dim_list.tolist())
    model.graph.output.pop()
    model.graph.output.append(out_node)

def check_dim(dim1, dim2):
    if len(dim1) != len(dim2):
        return False
    for i in range(len(dim1)):
        if dim1[i] != dim2[1]:
            return False
    return True

def convert_input_shape(weight_name, dims, model):
    for node in model.graph.input:
        if node.name == weight_name:
            dim_list = [dim_val.dim_value for dim_val in node.type.tensor_type.shape.dim]
            if check_dim(dim_list, dims) is False:
                input_node = onnx.helper.make_tensor_value_info(
                    node.name, node.type.tensor_type.elem_type, dims)
                model.graph.input.remove(node)
                model.graph.input.append(input_node)

def matmul_to_conv2d(node, init_dict, model):
    weight_name = node.input[1]
    weight_tensor = init_dict[weight_name]
    weight = numpy_helper.to_array(weight_tensor)
    weight = np.expand_dims(weight.transpose(1, 0), [2, 3])
    weight_tensor = numpy_helper.from_array(weight, name=weight_name)
    init_dict[weight_name] = weight_tensor
    dims = list(weight.shape)
    convert_input_shape(weight_name, dims, model)

def reducemax_to_maxpool(node, model):
    node = helper.make_node(op_type="MaxPool", inputs=node.input, \
                            outputs=node.output, name=node.name, \
                            ceil_mode=0, kernel_shape=[1, 20], \
                            pads=[0, 0, 0, 0], strides=[1, 1])
    model.graph.node.append(node)

def convert_tile(node, init_dict):
    arr_name = node.input[1]
    arr = np.array([1, 1, 1, 20], np.int64)
    tensor = numpy_helper.from_array(arr, name=arr_name)
    init_dict[arr_name] = tensor

def change_all_name_for_pfe(model):
    for initializer_node in model.graph.initializer:
        initializer_node.name = initializer_node.name + "_pfe"
    for input_node in model.graph.input:
        input_node.name = input_node.name + "_pfe"
    for output_node in model.graph.output:
        output_node.name = output_node.name + "_pfe"
    for node in model.graph.node:
        for i in range(len(node.input)):
            node.input[i] = node.input[i] + "_pfe"
        for i in range(len(node.output)):
            node.output[i] = node.output[i] + "_pfe"

def pfe_convert(pfe_simplify_model_path, pfe_model_save_path):
    # modify pfe model
    model = onnx.load(pfe_simplify_model_path)
    init_dict = {}
    for init_node in model.graph.initializer:
        init_dict[init_node.name] = init_node

    # delete nodes
    delete_dict = {}
    for node in model.graph.node:
        if node.op_type in {"Transpose", "Expand", "Squeeze"}:
            delete_dict[node.output[0]] = node

    val_len = len(model.graph.value_info)
    for idx in range(val_len):
        model.graph.value_info.pop()

    # delete_init
    init_len = len(model.graph.initializer)
    for i in range(init_len):
        model.graph.initializer.pop()

    convert_input_nhwc_nchw(model)

    rm_list = []
    pfe_out_maxpool_name = ""
    for node in model.graph.node:
        # convert MatMul to Conv2D
        if node.op_type == "MatMul":
            node.op_type = "Conv"
            matmul_to_conv2d(node, init_dict, model)
            node.attribute.append(onnx.helper.make_attribute("dilations", [1, 1]))
            node.attribute.append(onnx.helper.make_attribute("group", 1))
            node.attribute.append(onnx.helper.make_attribute("kernel_shape", [1, 1]))
            node.attribute.append(onnx.helper.make_attribute("pads", [0, 0, 0, 0]))
            node.attribute.append(onnx.helper.make_attribute("strides", [1, 1]))

        if node.input[0] in delete_dict.keys():
            node.input[0] = delete_dict[node.input[0]].input[0]

        # convert ReduceMax to maxpool
        if node.op_type == "ReduceMax":
            rm_list.append(node)
            reducemax_to_maxpool(node, model)
            pfe_out_maxpool_name = node.output[0]
        if node.op_type == "Tile":
            convert_tile(node, init_dict)
        if node.op_type == "Concat":
            node.attribute[0].i = 1
    for node in model.graph.output:
        if node.name in delete_dict.keys():
            node.name = delete_dict[node.name].input[0]

    for name, tensor in init_dict.items():
        model.graph.initializer.append(tensor)

    for keys, node in delete_dict.items():
        model.graph.node.remove(node)

    for node in rm_list:
        model.graph.node.remove(node)

    # change_pfe_node_name(model)
    change_all_name_for_pfe(model)
    pfe_out_maxpool_name = pfe_out_maxpool_name+"_pfe"

    onnx.save(model, pfe_model_save_path)

    return pfe_out_maxpool_name

def make_scatterND(model, 
                   rpn_input_shape, 
                   indices_shape, 
                   pfe_out_maxpool_name, 
                   batch_size, 
                   rpv_input_conv_name, 
                   check_correct,
                   num_voxel):
        output_shape = [batch_size, rpn_input_shape[2] * rpn_input_shape[3], rpn_input_shape[1]]
        squeeze_node_1 = helper.make_node(op_type="Squeeze", inputs=[pfe_out_maxpool_name], \
                                        outputs=['pfe_squeeze_1'], name="pfe_Squeeze_1", \
                                        axes=[3])
        squeeze_node_2 = helper.make_node(op_type="Squeeze", inputs=['pfe_squeeze_1'], \
                                        outputs=['pfe_squeeze_2'], name="pfe_Squeeze_2", \
                                        axes=[0])
        transpose_node_1 = helper.make_node(op_type="Transpose", inputs=['pfe_squeeze_2', ], \
                                            outputs=['pfe_transpose_1'], name="pfe_Transpose_1", \
                                            perm=[1, 0])

        # if check_correct:
        coors_in_ten = helper.make_tensor_value_info("coors", onnx.TensorProto.INT64, [num_voxel, 1])
        scatter_node = helper.make_node(op_type="ScatterND",
                                        inputs=['scatter_data', 'coors', 'pfe_transpose_1'], \
                                        outputs=['scatter_1'], name="ScatterND_1")

        transpose_node_2 = helper.make_node(op_type="Transpose", inputs=['scatter_1', ], \
                                            outputs=['pfe_transpose_2'], \
                                            name="pfe_Transpose_2", perm=[1, 0])
        reshape_node = helper.make_node(op_type="Reshape", inputs=["pfe_transpose_2", "pfe_reshape_shape"], \
                                        outputs=[rpv_input_conv_name], name="pfe_reshape_1")

        data_shape = [rpn_input_shape[2] * rpn_input_shape[3], rpn_input_shape[1]]
        # data_shape = [batch_size, rpn_input_shape[2] * rpn_input_shape[3], rpn_input_shape[1]]
        data = np.zeros(data_shape, dtype=np.float32)
        data_tensor = numpy_helper.from_array(data, name="scatter_data")
        model.graph.initializer.append(data_tensor)

        reshape_shape = np.array(rpn_input_shape, dtype=np.int64)
        reshape_tensor = numpy_helper.from_array(reshape_shape, name="pfe_reshape_shape")
        model.graph.initializer.append(reshape_tensor)

        model.graph.input.append(coors_in_ten)
        model.graph.node.append(squeeze_node_1)
        model.graph.node.append(squeeze_node_2)
        model.graph.node.append(transpose_node_1)
        model.graph.node.append(transpose_node_2)

        model.graph.node.append(scatter_node)
        model.graph.node.append(reshape_node)

def merge_models(pfe_model_path,
                 rpv_model_path,
                 final_model_path,
                 batch_size,
                 rpv_input_conv_name,
                 pfe_out_maxpool_name,
                 rpv_input_shape,
                 indices_shape,
                 check_correct,
                 num_voxel):

    pfe_model = onnx.load(pfe_model_path)
    rpv_model = onnx.load(rpv_model_path)
    for node in pfe_model.graph.node:
        node.name = "pfe_" + node.name

    # merge nodes, outputs and initializers
    
    pfe_model.graph.node.extend(rpv_model.graph.node)
    pfe_model.graph.output.pop()
    pfe_model.graph.output.extend(rpv_model.graph.output)
    pfe_model.graph.initializer.extend(rpv_model.graph.initializer)

    for input_node in rpv_model.graph.input:
        if input_node.name == rpv_input_conv_name:
            rpv_model.graph.input.remove(input_node)
    pfe_model.graph.input.extend(rpv_model.graph.input)

    make_scatterND(pfe_model, 
                   rpv_input_shape, 
                   indices_shape, 
                   pfe_out_maxpool_name, 
                   batch_size, 
                   rpv_input_conv_name,
                   check_correct,
                   num_voxel)

    onnx.save(pfe_model, final_model_path)
    print("save model to: ", final_model_path)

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


class SubclassPfnModule(torch.nn.Module):
    def __init__(self, pp_model):
        super(SubclassPfnModule, self).__init__()
        self.pp_model = pp_model

    def forward(self, features):
        for pfn in self.pp_model.pts_voxel_encoder.pfn_layers:
            features = pfn(features)

        features = features.squeeze()

        return features


class SubclassLiderModule(torch.nn.Module):
    def __init__(self, pp_model, traget_out_x):
        super(SubclassLiderModule, self, ).__init__()
        self.model = pp_model
        self.output_shape = pp_model.cfg.model.pts_middle_encoder.output_shape
        self.in_channels = pp_model.cfg.model.pts_middle_encoder.in_channels
        self.pts_bbox_head = pp_model.pts_bbox_head
        self.ny = self.output_shape[0]
        self.nx = self.output_shape[1]
        self.traget_out_x = traget_out_x

    def forward(self, feats):
        # PointNet
        #voxel_features_new = self.PointNet(gather_features)
        #voxel_features_new = voxel_features_new.squeeze()
        x = self.model.pts_backbone(feats)
        x = x[2]
        if x.shape[3] != self.traget_out_x:
            pad_size = self.traget_out_x - x.shape[3]
            x = F.pad(x, (pad_size, 0, 0, 0), 'constant', 0.0)
        return x
        

# class SubclassLiderModule(nn.Module):
#     def __init__(self, model):
#         super(SubclassLiderModule, self).__init__()
#         self.model = model

#     def forward(self, voxels, num_points, coors):
#         voxel_features = self.model.pts_voxel_encoder(voxels,
#                                                 num_points,
#                                                 coors)
#         x = self.model.pts_middle_encoder(voxel_features, coors, 1)
#         x = self.model.pts_backbone(x)
#         return x[2]
            

class SubclassFusionHeadModule(nn.Module):
    def __init__(self, model):
        super(SubclassFusionHeadModule, self).__init__()
        self.model = model

    def forward(self, img_feat, lidar_feat):
        features = []
        features.append(img_feat)
        features.append(lidar_feat)
        x = self.model.fusion_layer(features)
        x = self.model.fusion_backbone(x)
        x = self.model.pts_neck(x)
        preds_dict = self.model.pts_bbox_head(x)
        return self.get_boxes(preds_dict)

    def get_boxes(self, preds_dicts):
        reg = []
        height = []
        dim = []
        rot = []
        vel = []
        heatmap = []
        for task_id, preds_dict in enumerate(preds_dicts):
            heatmap.append(preds_dict[0]['heatmap'])
            reg.append(preds_dict[0]['reg'])
            height.append(preds_dict[0]['height'])
            dim.append(preds_dict[0]['dim'])
            rot.append(preds_dict[0]['rot'])

            if 'vel' in preds_dict[0]:
                vel.append(preds_dict[0]['vel'])

        heatmap = torch.cat(heatmap, dim=1)
        reg = torch.cat(reg, dim=1)
        height = torch.cat(height, dim=1)
        dim = torch.cat(dim, dim=1)
        rot = torch.cat(rot, dim=1)
        vel = torch.cat(vel, dim=1)

        return heatmap, reg, height, dim, rot, vel


def main(args):
    # build the model from a config file and a checkpoint file
    model = init_model(args.config, args.checkpoint, device=args.device)

    # initialize parameter
    save_root=args.save_root
    img_h = 480
    img_w = 800
    num_voxel = 20000
    num_voxel_per_pillar = 20
    num_features = 4
    num_cameras = 7
    nx = 1440#1024
    ny = 512
    fusion_x_size = 180
    fusion_y_size = 64

    # generate input
    img = torch.randn(1, num_cameras, 3, img_h, img_w).cuda()
    voxels = torch.zeros(num_voxel, num_voxel_per_pillar, num_features+6).cuda()
    #voxels = torch.zeros(1, num_features+6, num_voxel, num_voxel_per_pillar).cuda()
    #num_points = torch.zeros(num_voxel).cuda()
    coors = torch.zeros(num_voxel, 4).cuda()
    coors_rpv = coors[:,2] * nx + coors[:,3] # input 2
    coors_rpv = coors_rpv.to(torch.int64)

    img_feat_downsample = torch.zeros(1, 80, fusion_y_size*2, fusion_x_size*2).cuda()
    img_fusion_feat = torch.zeros(1, 80, fusion_y_size, fusion_x_size).cuda()
    lidar_feat = torch.zeros(1, 64, ny, nx).cuda()
    lidar_fusion_feat = torch.zeros(1, 256, fusion_y_size, fusion_x_size).cuda()

    # get infer model
    camera_infer = SubclassCameraModule(model).eval()
    pfn_infer = SubclassPfnModule(model)
    lidar_infer = SubclassLiderModule(model, fusion_x_size).eval()
    head_infer = SubclassFusionHeadModule(model).eval()

    downsample_model = model.view_transform.downsample
    downsample_model.eval()

    camera_backbone_onnx = f"{save_root}/camera.backbone.onnx"
    torch.onnx.export(camera_infer, (img),
                      camera_backbone_onnx,  
                      input_names=["img"],
                      output_names=["camera_feature","camera_depth_weights"],
                      opset_version=11,
                      do_constant_folding=True,
                    )

    camera_vtransform_onnx = f"{save_root}/camera.vtransform.onnx"
    torch.onnx.export(
            downsample_model,
            img_feat_downsample,
            camera_vtransform_onnx,
            input_names=["img_feat_downsample"],
            output_names=["feat_out"],
            opset_version=11,
            do_constant_folding=True,
        )

    lidar_pfn_onnx = f"{save_root}/lidar.pfn.onnx"
    torch.onnx.export(pfn_infer, (voxels), lidar_pfn_onnx, 
            input_names=["voxels"],
            output_names=["pfe_1"],
            opset_version=11,
            do_constant_folding=True,
        )
    pfe_out_maxpool_name = pfe_convert(lidar_pfn_onnx, lidar_pfn_onnx)

    lidar_backbone_onnx = f"{save_root}/lidar.backbone.onnx"
    torch.onnx.export(lidar_infer, (lidar_feat), lidar_backbone_onnx, 
            input_names=["lidar_backbone_feats"],
            output_names=["lidar_feature"],
            opset_version=11,
            do_constant_folding=True,
        )

    fusion_head_onnx = f"{save_root}/fusion_head.onnx"
    torch.onnx.export(head_infer, (img_fusion_feat, lidar_fusion_feat), fusion_head_onnx,
            input_names=["img_fusion_feat", "lidar_fusion_feat"],
            output_names=["heatmap", "reg", "height", "dim", "rot", "vel"],
            opset_version=11,
            do_constant_folding=True, 
        )

    lidar_backbone_pfn_onnx = f"{save_root}/lidar.backbone.pfn.onnx"
    merge_models(lidar_pfn_onnx,
                 lidar_backbone_onnx,
                 lidar_backbone_pfn_onnx,
                 batch_size=1,
                 rpv_input_conv_name="lidar_backbone_feats",
                 pfe_out_maxpool_name=pfe_out_maxpool_name,
                 rpv_input_shape=[1, 64, ny, nx],
                 indices_shape=[1, coors.shape[0], 2],
                 check_correct=False,
                 num_voxel=num_voxel)

    img = img.detach().cpu().numpy()
    voxels = voxels.detach().cpu().numpy()
    #num_points = num_points.detach().cpu().numpy()
    coors = coors.detach().cpu().numpy()
    coors_rpv = coors_rpv.detach().cpu().numpy()
    img_feat_downsample = img_feat_downsample.detach().cpu().numpy()
    img_fusion_feat = img_fusion_feat.detach().cpu().numpy()
    lidar_fusion_feat = lidar_fusion_feat.detach().cpu().numpy()

    img.tofile(f"{save_root}/img_input.bin")
    voxels.tofile(f"{save_root}/voxels.bin")
    #num_points.tofile(f"{save_root}/num_points.bin")
    coors.tofile(f"{save_root}/coors.bin")
    coors_rpv.tofile(f"{save_root}/coors_rpv.bin")
    img_feat_downsample.tofile(f"{save_root}/img_feat_downsample.bin")
    img_fusion_feat.tofile(f"{save_root}/img_fusion_feat.bin")
    lidar_fusion_feat.tofile(f"{save_root}/lidar_fusion_feat.bin")


if __name__ == '__main__':
    args = parse_args()
    main(args)
