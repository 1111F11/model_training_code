# Copyright (c) OpenMMLab. All rights reserved.
import argparse
from fileinput import filename
import os
import os.path as osp
from pathlib import Path
import time
import warnings

import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

# from mmdet.apis import multi_gpu_test, single_gpu_test

from mmdet.datasets import (build_dataloader, build_dataset,
                            replace_ImageToTensor)
from mmdet.models import build_detector
from copy import deepcopy
from mmdet.datasets.pipelines import Compose
from mmcv.parallel import collate, scatter
import numpy as np
from tqdm import tqdm
def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--work-dir',
        help='the directory to save the file containing evaluation metrics')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where painted images will be saved')
    parser.add_argument(
        '--root_dir', help='directory where painted images will be saved')
    parser.add_argument(
        '--src_folder', help='directory where painted images will be saved')
    parser.add_argument(
        '--result_dir', help='directory where painted images will be saved')
    parser.add_argument(
        '--show-score-thr',
        type=float,
        default=0.3,
        help='score threshold (default: 0.3)')
    parser.add_argument(
        '--filter-score-thr',
        type=float,
        default=0.3,
        help='score threshold (default: 0.3)')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both '
            'specified, --options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args

def load_img_pack(filename, to_float32=True):  # yapf: disable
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
    img = mmcv.imread(filename)
    if to_float32:
        img = img.astype(np.float32)

    mm_inputs['filename'] = filename
    mm_inputs['ori_filename'] = filename
    mm_inputs['img'] = img
    mm_inputs['img_shape'] = img.shape
    mm_inputs['ori_shape'] = img.shape
    mm_inputs['img_fields'] = ['img']

    return mm_inputs


def visualize_bbox(args, model, data, result,PALETTE,batch_size=1):
    if args.show or args.show_dir:
        if batch_size == 1 and isinstance(data['img'][0], torch.Tensor):
            img_tensor = data['img'][0]
        else:
            img_tensor = data['img'][0].data[0]
        img_metas = data['img_metas'][0]
        # imgs = tensor2imgs(img_tensor, **img_metas[0]['img_norm_cfg'])
        imgs = []
        # use origin image
        for img_meta in img_metas:
            imgs.append(mmcv.imread(img_meta['filename']))
        
        assert len(imgs) == len(img_metas)

        for i, (img, img_meta) in enumerate(zip(imgs, img_metas)):
            # h, w, _ = img_meta['img_shape']
            # img_show = img[:h, :w, :]

            # ori_h, ori_w = img_meta['ori_shape'][:-1]
            # img_show = mmcv.imresize(img_show, (ori_w, ori_h))
            img_show = img
            if args.show_dir:
                out_file = osp.join(args.show_dir, img_meta['ori_filename'].split('/')[-1])
            else:
                out_file = None

            model.CLASSES=('licenseplate', 'face')
            model.show_result(
                img_show,
                result[i],
                bbox_color=PALETTE,
                text_color=PALETTE,
                mask_color=PALETTE,
                show=args.show,
                out_file=out_file,
                score_thr=args.show_score_thr,
                thickness=5)      


def prepare_dataset(cfg, model, mm_inputs):
    
    # cfg = model.test_cfg
    device = next(model.parameters()).device  # model device
    # build the data pipeline
    test_pipeline = deepcopy(cfg.test_pipeline)
    test_pipeline = Compose(test_pipeline)
    # box_type_3d, box_mode_3d = get_box_type(cfg.data.test.box_type_3d)
    data = dict()
        # filename=filename,
        # ori_filename=filename)
    data.update(mm_inputs)
   
    data = test_pipeline(data)

    data = collate([data], samples_per_gpu=1)
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        # data = scatter(data, [device.index])[0]
        data = scatter(data, [device.index])[0]
    else:
        # this is a workaround to avoid the bug of MMDataParallel
        data['img_metas'] = data['img_metas'][0].data
        data['img'] = data['img'][0].data
    
    return data

    


def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from plguin/xx, registry will be updated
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

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # model = MMDataParallel(model, device_ids=[0])
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    # step 1 : load and prepare dataset
    root_dir = args.root_dir
    src_folder = args.src_folder
    args.show_dir = os.path.join(args.show_dir, args.src_folder)

    model.eval()
    PALETTE = (0,0,255)    
    filenames = sorted(list(Path(root_dir, src_folder).iterdir()))
    result_dir = args.result_dir
    results=[]
    result_dict=dict(
        images=[],
        anotations=[]
    )
    id=0
    mapping_id = {
    '21': 'front_narraw',
    '23': 'front_wide',
    '25': 'front_left',
    '26': 'back_left',
    '27': 'front_right',
    '28': 'back_right',
    '33': 'back',
    }
    mapping_id_inverse=dict([val,key] for key,val in mapping_id.items())
    filter_score=args.filter_score_thr
    PALETTE = (220, 20, 60)
    for i in tqdm(range(len(filenames))):
        filename=filenames[i]
        mm_inputs = load_img_pack(str(filename), to_float32=True)
        data = prepare_dataset(cfg, model, mm_inputs)
        
        with torch.no_grad():
            # step 2 : inference
            result = model(return_loss=False, rescale=True, **data) 
            # step 3 : visualize bbox
            visualize_bbox(args, model, data, result, PALETTE)

            filename_=str(filename).split('/')[-1]
            # image_id = filename_.split('.')[0].split('_',2)[-1]
            # camera_id = mapping_id_inverse[filename_.rsplit('_',3)[0]]
            # image_id = camera_id+'_' +image_id
            image_id = i

            image_dict=dict(
                file_name=filename_,
                height=mm_inputs['img_shape'][0],
                width=mm_inputs['img_shape'][1],
                id=image_id
            )
            result_dict['images'].append(image_dict)
            for category_id, result in enumerate(result[0]):
                for res in result:
                    if res[4] > filter_score:
                        lt_x, lt_y, rb_x, rb_y = list(np.float64(res))[:4]
                        box_coord= [lt_x,lt_y, rb_x-lt_x, rb_y-lt_y]
                        anno_dict=dict(
                            image_id=image_id,
                            bbox=box_coord,
                            category_id=category_id,
                            id=id
                        )
                        id = id+1
                        result_dict['anotations'].append(anno_dict)
            
           
    dump_result(result_dir, src_folder, result_dict)

def dump_result(result_dir, src_folder, result_dict):
    import json
    Path(result_dir).mkdir(parents=True, exist_ok=True)
    json_txt = result_dir + '/' + src_folder + '.json'

    with open(json_txt, 'w') as f:
            f.write(json.dumps(result_dict, indent=2))



if __name__ == '__main__':
    main()
