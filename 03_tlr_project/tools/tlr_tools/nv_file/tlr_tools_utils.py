import os
import json
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import mmcv
from mmdet.datasets.pipelines import Compose

### normal_onnx_tlr_evalution ###
turn_around_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ignore' : -1}
left_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ignore' : -1}
straight_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ignore' : -1}
right_name2num = {'green' : 0, 'yellow' : 1, 'red' : 2, 'ignore' : -1}
turn_around_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
left_num2nam = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
straight_num2nam = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
right_num2nam = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
broadcategory_num2name = { 0 : 'unempty', 1 : 'empty'}
turn_around_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}

def interval_continuous_frame_extraction(json_infos, extract_frame_model):
    step_frame = extract_frame_model[1]
    sequence_lists = []
    for json_index, json_info in enumerate(json_infos):
        json_values = list(json_info.items())[0][1]
        seqlabels = json_info['label_info']
        same_sequence_num = len(json_values)
        start_index = 0
        same_sequncen_imgs = []
        while start_index < same_sequence_num:
            same_sequncen_imgs.append(json_values[start_index])
            if len(same_sequncen_imgs) == step_frame:
                sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
                same_sequncen_imgs = []
                sequence_lists.append(sequence_all_data)
            start_index += 1
        if len(same_sequncen_imgs) == step_frame:
            sequence_all_data = dict(seqimgs = same_sequncen_imgs, seqlabels = seqlabels)
            sequence_lists.append(sequence_all_data)                
    return sequence_lists

def load_single_json_annotations(sequence_lists, data_root):
    data_infos = []
    for sequence_list in sequence_lists:
        image7173_paths = []
        seqimgsname = sequence_list['seqimgs'][0]['json_name']
        seqlabelnames = sequence_list['seqlabels']
        if seqlabelnames == "empty":
            seqlabel_loadscene = 1
            seqlabel_light = [-1, -1, -1, -1]
            # seqlabel_light = [-1, -1, -1]
        else:
            seqlabel_loadscene = 0
            seqlabel_light = [turn_around_name2num[seqlabelnames[0]], left_name2num[seqlabelnames[1]],
                straight_name2num[seqlabelnames[2]], right_name2num[seqlabelnames[3]]]
            # seqlabel_light = [turn_around_name2num[seqlabelnames[0]], left_name2num[seqlabelnames[1]], straight_name2num[seqlabelnames[2]]]
        
        for image_info in sequence_list['seqimgs']:
            json_name = image_info['json_name']
            image_71_name = image_info['image_71']
            image_73_name = image_info['image_73']
            image7173_paths.append([os.path.join(data_root, 'camera-71', image_71_name), os.path.join(data_root, 'camera-73', image_73_name)])
        data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2], seqlabel_light[3]]))
        # data_infos.append(dict(seqimgs=image7173_paths, seqimgsname = seqimgsname, seqlabels=[seqlabel_loadscene, seqlabel_light[0], seqlabel_light[1], seqlabel_light[2]]))
    return data_infos

class E2etlrDataset(Dataset):
    def __init__(self, args):
        self.args = args
        self.data_infos = self.e2e_data_prepare(args)

    def e2e_data_prepare(self, args):
        ### load data ###
        data_infos = []
        with open(args.e2e_data_json_path, 'r') as fjson:
            json_infos = json.load(fjson)
        data_paths = json_infos['eval_mdoel']
        
        for data_path in data_paths:
            ann_file = os.path.join(args.e2e_data_root, data_path[0], data_path[1])
            with open(ann_file, 'r') as f:
                single_json_infos = json.load(f)
            if args.extract_frame_model[0] != 'interval_continuous_frame_extraction':
                print('e2e model is not interval_continuous_frame_extraction')
                exit
            sequence_lists = interval_continuous_frame_extraction(single_json_infos, args.extract_frame_model)
            data_info = load_single_json_annotations(sequence_lists, os.path.join(args.e2e_data_root, data_path[0]))
            data_infos.extend(data_info)
        return data_infos

    def data_process(self, image_lists, crop_region, resize_region, mean, std):
        keep_image_lists = []
        keep_model_input_lists = []
        for image_list in image_lists:
            image_71 = cv2.imread(image_list[0])
            image_73 = cv2.imread(image_list[1])
            crop_image_71 = image_71[crop_region[0][0]:crop_region[0][1], crop_region[0][2]:crop_region[0][3], :]
            crop_image_73 = image_73[crop_region[1][0]:crop_region[1][1], crop_region[1][2]:crop_region[1][3], :]
            crop_image_71 = (crop_image_71 - mean) / std
            crop_image_73 = (crop_image_73 - mean) / std
            crop_image_71 = crop_image_71.astype(np.float32)
            crop_image_73 = crop_image_73.astype(np.float32)
            resize_image_71 = cv2.resize(crop_image_71, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
            resize_image_73 = cv2.resize(crop_image_73, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
            concatenated_images = np.concatenate((resize_image_71, resize_image_73), axis=0)  # 在列（宽度方向）上拼接
            keep_model_input_lists.append(concatenated_images)
            keep_image_lists.append([image_71, image_73])
        return keep_model_input_lists, keep_image_lists
        
    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, index):
        data_info = self.data_infos[index]
        seqimgs = data_info['seqimgs']
        seqlabels = data_info['seqlabels']
        seqimgsname = data_info['seqimgsname'].replace('.json', '.jpg')
        keep_model_input_lists, keep_image_lists = self.data_process(seqimgs, self.args.crop_region, self.args.resize_region, self.args.mean, self.args.std)
        return keep_model_input_lists, keep_image_lists, seqlabels, seqimgsname

class Tlr2dDataset(Dataset):
    def __init__(self, args):
        self.args = args
        self.data_infos = self.tlr2d_data_prepare(args)
    
    def analyze_data_info(self, train_data_info, data_root):
        json_path = os.path.join(data_root, train_data_info)
        with open(json_path, 'r') as file:
            label_infos = json.load(file)
            Tl_lights = label_infos['Traffic_light']
            image_h = label_infos['ImageHeight']
            image_w = label_infos['ImageWidth']
            keep_labels = []
            for value in Tl_lights:
                bbox = value["bbox"]
                category = value["category"] - 1 
                bbox[0] = max(bbox[0], 0)
                bbox[1] = max(bbox[1], 0)
                bbox[2] = min(bbox[2], image_w)
                bbox[3] = min(bbox[3], image_h)
                keep_labels.append([bbox[0], bbox[1], bbox[2], bbox[3], category])
        return keep_labels

    def tlr2d_data_prepare(self, args):
        ### prepare image data ###
        data_infos = []
        val_data_json_path = os.path.join(args.tlr2d_data_root, args.tlr2d_data_json_name)
        with open(val_data_json_path, 'r') as file:
            val_data_infos = json.load(file)
        for val_data_info in  val_data_infos:
            image_path = os.path.join(args.tlr2d_data_root, val_data_info).replace('black_label_json', 'black_image').replace('.json','.jpg')
            label_info = self.analyze_data_info(val_data_info, args.tlr2d_data_root)
            data_infos.append({"filename": image_path, "label_infos": label_info})
        data_sequences = []
        for i in range(0, len(data_infos), 2):
            if i + 1 < len(data_infos):
                # 取出两个数字作为一组
                data_info_1 = data_infos[i]
                data_info_2 = data_infos[i + 1]
                data_sequences.append([data_info_1, data_info_2])
        return data_sequences

    def data_precess(self, image_path, crop_regions, resize_region, mean, std):
        if 'camera-71' in image_path:
            crop_region = crop_regions[0]
        else:
            crop_region = crop_regions[1]
        image = cv2.imread(image_path)
        crop_image = image[crop_region[0]:crop_region[1], crop_region[2]:crop_region[3], :]
        crop_image = (crop_image - mean) / std
        crop_image = crop_image.astype(np.float32)
        resize_image = cv2.resize(crop_image, resize_region).reshape(1,resize_region[1], resize_region[0], 3).transpose(0, 3, 1, 2)
        crop_offset = [crop_region[2], crop_region[0], crop_region[2], crop_region[0]]
        scale = [resize_region[0] / (crop_region[3] - crop_region[2]),
                resize_region[1] / (crop_region[1] - crop_region[0]),
                resize_region[0] / (crop_region[3] - crop_region[2]),
                resize_region[1] / (crop_region[1] - crop_region[0]),
                ]
        return resize_image, image, scale, crop_offset

    def get_tlr2d_ann_info(self, label_infos):
        gt_bboxes = []
        gt_labels = [] 
        gt_colors = []
        gt_shapes = []
        for label_info in label_infos:
            gt_bboxes.append(label_info[:4])
            gt_labels.append(label_info[4])
            if label_info[4] < 7:
                gt_shapes.append(label_info[4])
                gt_colors.append(0.0)
            elif label_info[4] > 13:
                gt_shapes.append(label_info[4] - 14)
                gt_colors.append(2.0)
            else:
                gt_shapes.append(label_info[4] - 7)
                gt_colors.append(1.0)
        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.float32)
            gt_colors = np.array(gt_colors, dtype=np.float32)
            gt_shapes = np.array(gt_shapes, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.zeros((0, 21), dtype=np.float32)
            gt_colors = np.zeros((0, 3), dtype=np.float32)
            gt_shapes = np.zeros((0, 7), dtype=np.float32)
        return dict(
            gt_bboxes = gt_bboxes,
            gt_labels = gt_labels,
            gt_colors = gt_colors,
            gt_shapes = gt_shapes)
        
    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, index):
        data_sequence = self.data_infos[index]
        process_images = []
        ori_images = []
        scales = []
        offsets = []
        Tlr2d_annotations = []
        for data_value in data_sequence:
            ### image data processing ###
            image_path = data_value['filename']
            process_image, ori_image, scale, offset = self.data_precess(image_path, self.args.crop_region, self.args.resize_region, self.args.mean, self.args.std)
            process_images.append(process_image)
            ori_images.append(ori_image)
            scales.append(scale)
            offsets.append(offset)

            ### data label reformat ###
            annotation = self.get_tlr2d_ann_info(data_value['label_infos'])
            Tlr2d_annotation = dict()
            Tlr2d_annotation['bboxes'] = annotation['gt_bboxes'] # 3,4
            if len(Tlr2d_annotation['bboxes']) == 0:
                Tlr2d_annotation['labels'] = np.zeros((0, 3), dtype=np.float32)
            else:
                labels = annotation['gt_labels'].reshape(-1, 1)
                gt_colors = annotation['gt_colors'].reshape(-1, 1)
                gt_shapes = annotation['gt_shapes'].reshape(-1, 1)
                Tlr2d_annotation['labels'] = np.concatenate((labels, gt_colors, gt_shapes), axis=1)
            Tlr2d_annotations.append(Tlr2d_annotation)
            
        imgs = np.concatenate(process_images)
        return imgs, ori_images, scales, offsets, Tlr2d_annotations, image_path

### inference_vis_tlr_e2e_from_json.py ###
class E2etlrJsonDataset(Dataset):
    def __init__(self, args, data_infos):
        self.args = args
        cfg = mmcv.Config.fromfile(args.config_path)
        frame_num = args.extract_frame_model[-1]
        cfg.E2etlr_test_pipeline[0]['Frame_View_nums'][0] = frame_num
        self.test_pipeline = Compose(cfg.E2etlr_test_pipeline)
        self.data_infos = data_infos
     
    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, index):
        data_info = self.data_infos[index]
        img_info = {}
        img_info['seqimgs'] = data_info['seqimgs']
        img_info['seqimgsname'] = data_info['seqimgsname'].replace('.json', 'jpg')
        data = dict(img_info=img_info, ann_info = [])
        processed_data = self.test_pipeline(data)
        img_paths = dict()
        img_paths['front_img_path'] = data_info['seqimgs'][-1][0]
        img_paths['fishfront_img_path'] = data_info['seqimgs'][-1][1]

        return processed_data['img'], img_paths, np.array(data_info['seqlabels'])

### normal_trt_tlr_evalution.py ###
import tensorrt as trt
from typing import List
from typing import Dict
import torch
import sys
import pycuda.autoinit
import pycuda.driver as cuda


def _npdtype2str(dtype):
    if dtype == np.float32:
        return "float32"
    elif dtype == np.float16:
        return "float16"
    elif dtype == np.int32:
        return "int32"
    elif dtype == np.int8:
        return "int8"
    else:
        raise InvalidArguments("Unsupported dtype: {}".format(dtype))

class TensorInfo:
    def __init__(self, name: str, shape: List[int], dtype: str):
        self.name = name
        self.shape = shape
        self.dtype = dtype

def _is_equal(tensor_infos, tensor_dict):
    if len(tensor_dict.keys()) == len(tensor_infos):
        for tensor_info in tensor_infos:
            name = tensor_info.name
            if name not in tensor_dict:
                return False
            if _npdtype2str(tensor_dict[name].dtype) != tensor_info.dtype:
                return False
            if tuple(tensor_dict[name].shape) != tuple(tensor_info.shape):
                return False
        return True
    else:
        return False

class TRTExecutor:
    def __init__(self, fpath, logger=None):
        self.logger = logger if logger is not None else trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(fpath, "rb") as fd:
            engine_bytes = fd.read()
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is not None:
            self.context = self.engine.create_execution_context()
        else:
            raise RuntimeError("Invalid engine file: ", fpath)
        # parse input and output tensor
        outputs = []
        input_infos = []
        output_infos = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                shape = self.engine.get_tensor_shape(name)
                dtype = self.engine.get_tensor_dtype(name)
                tensor_info = TensorInfo(name=name,
                                         shape=shape,
                                         dtype=TRTExecutor._trtdtype2str(dtype))
                input_infos.append(tensor_info)
            elif self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self.engine.get_tensor_shape(name))
                dtype = TRTExecutor._trtdtype2str(self.engine.get_tensor_dtype(name))
                tensor_info = TensorInfo(name=name, shape=shape, dtype=dtype)
                output_infos.append(tensor_info)
                torch_tensor = torch.empty(shape, dtype=TRTExecutor._str2torchdtype(dtype)).cuda()
                outputs.append(torch_tensor)
            else:
                raise InvalidArguments("Unsupported tensor mode, expected in [INPUT|OUTPUT]")
        self._input_infos = input_infos
        self._output_infos = output_infos
        self._outputs = outputs

    def __call__(self, input_dict):
        inputs = []
        bindings = []
        for input_info in self._input_infos:
            torch_tensor = input_dict[input_info.name].cuda()
            inputs.append(torch_tensor)
            bindings.append(int(torch_tensor.data_ptr()))
        for output in self._outputs:
            bindings.append(int(output.data_ptr()))
        self.context.execute_v2(bindings)
        return {oinfo.name: ovalue.contiguous() for oinfo, ovalue in zip(self._output_infos, self._outputs)}
        
    @property
    def input_infos(self):
        return self._input_infos

    @property
    def output_infos(self):
        return self._output_infos

    @staticmethod
    def _str2torchdtype(dtype):
        if dtype == "float32":
            return torch.float32
        elif dtype =="float16":
            return torch.float16
        elif dtype == "int32":
            return torch.int32
        elif dtype == "int8":
            return torch.int8
        else:
            raise ValueError("Unsupported dtype: {}".format(dtype))

    @staticmethod
    def _trtdtype2str(dtype):
        if dtype == trt.tensorrt.DataType.FLOAT:
            return "float32"
        elif dtype == trt.tensorrt.DataType.HALF:
            return "float16"
        elif dtype == trt.tensorrt.DataType.INT32:
            return "int32"
        elif dtype == trt.tensorrt.DataType.INT8:
            return "int8"
        else:
            raise InvalidArguments("Unsupported dtype: {}".format(dtype))

class HostDeviceMem(object):
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem

    def __str__(self):
        return "Host:\n" + str(self.host) + "\nDevice:\n" + str(self.device)

    def __repr__(self):
        return self.__str__()
    
class TRTExecutorv1:
    def __init__(self, fpath, logger=None):
        self.logger = logger if logger is not None else trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(fpath, "rb") as fd:
            engine_bytes = fd.read()
        engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        self.inputs, self.outputs, self.bindings, self.stream, self.outputshape, self.outputname = self.allocate_buffers(engine)
        self.context = engine.create_execution_context()

    def do_inference_v2(self, context, bindings, inputs, outputs, stream):
        # Transfer input data to the GPU.
        [cuda.memcpy_htod_async(inp.device, inp.host, stream) for inp in inputs]
        # Run inference.
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        # Transfer predictions back from the GPU.
        [cuda.memcpy_dtoh_async(out.host, out.device, stream) for out in outputs]
        # Synchronize the stream
        stream.synchronize()
        # Return only the host outputs.
        return [out.host for out in outputs]

    def allocate_buffers(self, engine):
        inputs = []
        outputs = []
        output_names = []
        bindings = []
        outputshape = []
        stream = cuda.Stream()
        for index, binding in enumerate(engine):
            name = engine.get_tensor_name(index)
            size = trt.volume(engine.get_binding_shape(binding)) * engine.max_batch_size
            print("binding shape: ", engine.get_binding_shape(binding))
            dtype = trt.nptype(engine.get_binding_dtype(binding))
            # Allocate host and device buffers
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            # Append the device buffer to device bindings.
            bindings.append(int(device_mem))
            # Append to the appropriate list.
            if engine.binding_is_input(binding):
                inputs.append(HostDeviceMem(host_mem, device_mem))
            else:
                outputs.append(HostDeviceMem(host_mem, device_mem))
                output_names.append(name)
                outputshape.append(engine.get_binding_shape(binding))

        return inputs, outputs, bindings, stream, outputshape, output_names


    def __call__(self, image, pre_query, query):
        self.inputs[0].host = image.data
        self.inputs[1].host = pre_query.data
        self.inputs[2].host = query.data
        trt_outputs = self.do_inference_v2(self.context, bindings=self.bindings, inputs=self.inputs, outputs=self.outputs, stream = self.stream)
        results = {}    
        for index, trt_output in enumerate(trt_outputs):
            results[self.outputname[index]] = trt_output.reshape(self.outputshape[index])
        return results
