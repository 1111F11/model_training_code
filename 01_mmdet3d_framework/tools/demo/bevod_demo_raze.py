# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser
from mmcv import Config
import os
from mmdet3d.apis import convert_SyncBN
from mmdet3d.models import build_model
from mmcv.runner import load_checkpoint
# from mmdet3d.apis import init_model
from tools.demo.inference import inference_detector, prepare_data
from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v2 import parse_args, HozonData
# from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v3 import parse_args, HozonData
from projects.mmdet3d_plugin.utils.visual.show_detection import show_proj_det_result_meshlab,show_proj_det_result_meshlab2
import numpy as np
import mmcv
import datetime
from pathlib import Path
import torch
from tools.visual.vis_bev_general import VisualBev
from amct_pytorch.tensor_decompose import decompose_network
from onnx_utils import BEVODWrapper, get_input_data
import amct_pytorch as amct
from train_raze import print_model_node_param
from mmcv.runner import wrap_fp16_model
def main():
    parser = ArgumentParser()
    parser.add_argument('root_dir', help='image_folder')
    parser.add_argument('date_folder', help='image_folder')
    # parser.add_argument('ann', help='ann file')
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--show-score-thr', type=float, default=0.2, help='bbox score threshold')
    parser.add_argument(
        '--raze_mode', type=str, default='None', help='dir to save results')
    parser.add_argument(
        '--show-dir', type=str, default='demo', help='dir to save results')
    parser.add_argument(
        '--param-name', type=str, default='demo', help='dir to save results')
    parser.add_argument(
        '--mode', type=str, default='mono3d_bev', help='bev or mono3d')
    parser.add_argument(
        '--nviews', type=int, default=7, help='bev or mono3d')
    parser.add_argument(
        '--scale_factor', type=int, default=2, help='bev or mono3d')
    parser.add_argument(
        '--scale_factor_img', type=int, default=2, help='bev or mono3d')
    parser.add_argument(
        '--canva_size', type=tuple, default=(2000,2000), help='bev or mono3d')
    parser.add_argument(
        '--show_range', type=tuple, default=(30,30), help='bev or mono3d')
    parser.add_argument(
        '--interval', type=int, default=10, help='bev or mono3d')
    parser.add_argument(
        '--show',
        action='store_true',
        help='show online visualization results')
    parser.add_argument(
        '--vis-bev',
        action='store_true',
        help='show online visualization results')
    parser.add_argument(
        '--draw-gt',
        action='store_true',
        help='show groundtruth')
    parser.add_argument(
        '--draw-pred',
        action='store_true',
        help='show groundtruth')
    parser.add_argument(
        '--show-lidar',
        action='store_true',
        help='show groundtruth')
    parser.add_argument(
        '--show-sigle-view',
        action='store_true',
        help='show online visualization results')
    parser.add_argument(
        '--snapshot',
        action='store_true',
        help='whether to save online visualization results')
    args = parser.parse_args()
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
                print("_module_path_",_module_path)   
                #plg_lib = importlib.import_module(_module_path)
                import sys
                sys.path.append(os.path.abspath('.'))
                plg_lib = importlib.import_module(_module_path)
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

    # build the model from a config file and a checkpoint file
    model = init_model(args)
    # test a seq images
    # for test data, no anno folder
    # hozon_data = HozonData(args.root_dir, args.date_folder, filter_folder=None, is_test=True, 
    #             filter_mode='None', param_type='SensorCalibration', param_name=args.param_name, data_folder='data', 
    #             intrinsic_scale=(0.5, 0.5, 0, 0), nviews=args.nviews, anno_folder_seq=None)
    # for train_val data, has anno folder 
    hozon_data = HozonData(args.root_dir, args.date_folder, filter_folder=None, is_test=False, 
                filter_mode='occlude', param_type='SensorCalibration', param_name=args.param_name, data_folder='data', 
                intrinsic_scale=(0.5, 0.5, 0, 0), nviews=args.nviews, anno_folder_seq=None)
    # list of lidar2img[4x4], lidar2cam[4x4], intrinsics[4x4]
    # T1 = datetime.datetime.now()
    define_config(args, cfg)
    visual_bev = VisualBev(config=args, is_load=False, cam_sort=hozon_data.cam_sort_type,use_raw_shape=False)
    for i in range(len(hozon_data.image_path_list)):
        # input camera sort: ['23','27','25', '33','26', '28']
        image_paths = hozon_data.get_sort_image_paths(i)
        imgs = []
        for name in image_paths:
            if name == 'None':
                img = np.zeros((1080,1920,3), np.uint8)
            else:
                img = mmcv.imread(name)
            imgs.append(img)
        imgs = np.stack(imgs, axis=-1)
        # imgs shape is [1080,1920,3,6]
        # filename is list of image name
        filename = image_paths
        # step1: need images and filename
        T1 = datetime.datetime.now()
        mm_inputs = _demo_mm_inputs(imgs, filename)
        
        
        # step2: need mm_inputs and parames
        # def inference_detector(model, img, lidar2img_rts, lidar2cam_rts, cam_intrinsics, mode='mono3d_bev'):
        log_dir = Path(args.show_dir,'log')
        log_dir.mkdir(parents=True, exist_ok=True)
        lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists = hozon_data.get_sort_lidar2cam_img()
        lidar2img_rts = torch.stack([torch.from_numpy(lidar2img_rt) for lidar2img_rt in lidar2img_rts])
        data = prepare_data(model, lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists)
        
        result, data_new = inference_detector(model, mm_inputs, data, mode=args.mode,
                                          save_log_path=str(log_dir), save_log=False)
        if args.draw_gt:
            _demo_mm_gt(hozon_data,i, data_new)
        # print(result)
        T2 = datetime.datetime.now()
        Path(args.show_dir).mkdir(exist_ok=True, parents=True)
        # step3: show result box to image
        if args.mode == 'bev':
            show_proj_det_result_meshlab2(
                    data_new,
                    result,
                    visual_bev,
                    hozon_data.get_lidar_path(i))
        elif args.mode == 'mono3d':
            show_mulitview_mono_det_result_meshlab( data_new,
                                                    result,
                                                    args.show_dir,
                                                    score_thr=0.0,
                                                    show=False,
                                                    show_gt=False,
                                                    voxel_size=None, 
                                                    point_cloud_range=None)
        # T2 = datetime.datetime.now()
        print("--------s-----", T2-T1)

def init_model(args):
    """Initialize a model from config file, which could be a 3D detector or a
    3D segmentor.

    Args:
        config (str or :obj:`mmcv.Config`): Config file path or the config
            object.
        checkpoint (str, optional): Checkpoint path. If left as None, the model
            will not load any weights.
        device (str): Device to use.

    Returns:
        nn.Module: The constructed detector.
    """
    config = args.config
    checkpoint = args.checkpoint

    if isinstance(config, str):
        config = mmcv.Config.fromfile(config)
    elif not isinstance(config, mmcv.Config):
        raise TypeError('config must be a filename or Config object, '
                        f'but got {type(config)}')
    config.model.pretrained = None
    convert_SyncBN(config.model)
    config.model.train_cfg = None
    model = build_model(config.model, test_cfg=config.get('test_cfg'))
    fp16_cfg = config.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    device='cuda'
    checkpoint1 = 'work_dirs/bevod_3_r50_gridmask_c5_1280x800_h8_l6_q900_nocp_hozon_20230130_distort_7v_maskFalse_class7_range100_v4_bs96/epoch_300.pth'

    checkpoint1 = load_checkpoint(model, checkpoint1, map_location='cpu')
    if 'CLASSES' in checkpoint1['meta']:
        model.CLASSES = checkpoint1['meta']['CLASSES']
    else:
        model.CLASSES = config.class_names
    if 'PALETTE' in checkpoint1['meta']:  # 3D Segmentor
        model.PALETTE = checkpoint1['meta']['PALETTE']

    if args.raze_mode == 'decompose':
        model, changes = decompose_network(model=model, decompose_info_path=f"{args.checkpoint}/../decompose_info.json")  # 执行张量分解
    elif args.raze_mode == 'prune':
        print("############# prune mode: ##############")
        record_file = f"{checkpoint}/../record.txt"
        print_model_node_param(model)
        ############## this is prune test start ################
        device = 'cpu'
        model.to(device)
        bevod_model = BEVODWrapper(model)
        data, img_tensor, lidar2img_tensors =  get_input_data(config, device)
        bevod_model.set_data(data)
        input_data = tuple([img_tensor])
        bevod_model.set_trans_onnx(True)
        print('==> AMCT step1: restore_prune_retrain_model..')
        print(config.prune_config)
        prune_model = amct.restore_prune_retrain_model(
            bevod_model, input_data, config.prune_config, record_file)
        prune_model.set_trans_onnx(False)
        print("############# after prune config: ##############")
        print_model_node_param(model)
        model = prune_model.org_model #/home/lengjing/Documents/code/dl_framework/work_dirs/bevod_3_r50_gridmask_c5_1280x800_h8_l6_q900_nocp_hozon_20230130_distort_7v_maskFalse_class7_range100_v4_bs96_decompose_prune/decompose_info.json
    elif args.raze_mode == 'decompose_prune':#'/home/lengjing/Documents/code/dl_framework/work_dirs/bevod_3_r50_gridmask_c5_1280x800_h8_l6_q900_nocp_hozon_20230130_distort_7v_maskFalse_class7_range100_v4_bs96_decompose_prune/epoch_60.pth/../decompose_info.json'
        model, changes = decompose_network(model=model, decompose_info_path=f"{args.checkpoint}/../decompose_info.json")  # 执行张量分解
        #################
        print("############# prune mode: ##############")
        record_file = f"{args.checkpoint}/../record.txt"
        print_model_node_param(model)
        ############## this is prune test start ################
        device = 'cpu'
        model.to(device)
        bevod_model = BEVODWrapper(model)
        data, img_tensor, lidar2img_tensors =  get_input_data(config, device)
        bevod_model.set_data(data)
        input_data = tuple([img_tensor])
        bevod_model.set_trans_onnx(True)
        print('==> AMCT step1: restore_prune_retrain_model..')
        print(config.prune_config)
        prune_model = amct.restore_prune_retrain_model(
            bevod_model, input_data, config.prune_config, record_file)
        prune_model.set_trans_onnx(False)
        print("############# after prune config: ##############")
        print_model_node_param(model)
        model = prune_model.org_model
    elif args.raze_mode == 'prune_decompose':
        print("############# prune mode: ##############")
        record_file = f"{args.checkpoint}/../record.txt"
        print_model_node_param(model)
        ############## this is prune test start ################
        device = 'cpu'
        model.to(device)
        bevod_model = BEVODWrapper(model)
        data, img_tensor, lidar2img_tensors =  get_input_data(config, device)
        bevod_model.set_data(data)
        input_data = tuple([img_tensor])
        bevod_model.set_trans_onnx(True)
        print('==> AMCT step1: restore_prune_retrain_model..')
        print(config.prune_config)
        prune_model = amct.restore_prune_retrain_model(
            bevod_model, input_data, config.prune_config, record_file)
        prune_model.set_trans_onnx(False)
        print("############# after prune config: ##############")
        print_model_node_param(model)
        model = prune_model.org_model
        ###############################################################
        model, changes = decompose_network(model=model, decompose_info_path=f"{args.checkpoint}/../decompose_info.json")  # 执行张量分解
        
    if checkpoint is not None:
        checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
        if 'CLASSES' in checkpoint['meta']:
            model.CLASSES = checkpoint['meta']['CLASSES']
        else:
            model.CLASSES = config.class_names
        if 'PALETTE' in checkpoint['meta']:  # 3D Segmentor
            model.PALETTE = checkpoint['meta']['PALETTE']
    model.cfg = config  # save the config in the model for convenience
    # torch.cuda.set_device(device)
    model.to(device)
    model.eval()
    return model

def define_config(args, cfg):
    args.draw_pred = args.draw_pred
    args.show_lidar = args.show_lidar
    args.format = 'image'
    args.vis_thresh = args.show_score_thr
    args.save_path = args.show_dir
    args.dataset_type = 'hozon'
    # args.show_range = (cfg.point_cloud_range[3], cfg.point_cloud_range[4]) 
    args.show_range = (30, 30)
    # args.interval = cfg.voxel_size[0]
    args.interval = 1.0

def _demo_mm_inputs(img,filename):  # yapf: disable
    """Create a superset of inputs needed to run test or train batches.

    Args:
        input_shape (tuple):
            input batch dimensions

        num_items (List[int]):
            specifies the number of boxes in each batch item

        num_classes (int):
            number of different labels a box might have
    """
    mm_inputs=dict()
    mm_inputs['img_filename'] = filename
    mm_inputs['filename']=filename
    mm_inputs['img'] = [img[..., i] for i in range(img.shape[-1])] # list of (900 x 1600 x 3)
    mm_inputs['img_shape'] = img.shape
    mm_inputs['ori_shape'] = img.shape
    # Set initial values for default meta_keys
    mm_inputs['pad_shape'] = img.shape
    mm_inputs['scale_factor'] = 1.0
    num_channels = 1 if len(img.shape) < 3 else img.shape[2]
    mm_inputs['img_norm_cfg'] = dict(
        mean=np.zeros(num_channels, dtype=np.float32),
        std=np.ones(num_channels, dtype=np.float32),
        to_rgb=False) 

    return mm_inputs

def _demo_mm_gt(data, idx, mm_inputs):
    boxes = data.get_boxes(idx)
    boxes_token = [b.token for b in boxes]
    annotations = data.get_annotations(idx)
    locs = np.array([b.center for b in boxes]).reshape(-1, 3) #x,y,z
    if len(boxes) == 0:
        dims = np.zeros((0,3))
    else:
        dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)

    rots = np.array([b.orientation.yaw_pitch_roll[0]
                        for b in boxes]).reshape(-1, 1)
    velocity = np.array(
        [(0.0,0.0) for anno in annotations])
    valid_flag = np.array(
        [(anno['num_lidar_pts']) > 0
            for anno in annotations],
        dtype=bool).reshape(-1)
    names = [b.name for b in boxes]
    gt_names_3d = np.array(names)
    #gt_boxes is : (x,y,z, l, w, h)
    gt_boxes = np.concatenate([locs, dims[:, [1, 0, 2]], rots], axis=1)
    assert len(gt_boxes) == len(
        annotations), f'{len(gt_boxes)}, {len(annotations)}'
    gt_labels_3d = []
    for cat in gt_names_3d:
        if cat in data.CLASSES:
            gt_labels_3d.append(data.CLASSES.index(cat))
        else:
            gt_labels_3d.append(-1)
        # assert cat in self.CLASSES
    gt_labels_3d = np.array(gt_labels_3d)
    mm_inputs['gt_bboxes_3d'] = gt_boxes
    mm_inputs['gt_labels_3d'] = gt_labels_3d
    mm_inputs['global_id'] = boxes_token



if __name__ == '__main__':
    main()
