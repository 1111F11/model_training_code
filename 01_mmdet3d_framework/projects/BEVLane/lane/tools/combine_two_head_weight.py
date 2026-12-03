
from argparse import ArgumentParser

from mmdet3d.apis import inference_multi_modality_detector, init_model
from torch import nn
import torch
import mmengine
from mmengine.runner.checkpoint import save_checkpoint, load_checkpoint
class WeightCombine(object):
    def __init__(self) -> None:
        pass

    def combine_weight(self, lane_model, box_model, combine_model):
        for key, value in lane_model['state_dict'].items():
            if 'lane_head' in key:
                combine_model['state_dict'][key] = lane_model['state_dict'][key]
            else:
                combine_model['state_dict'][key] = box_model['state_dict'][key]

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


def main(args):
    # build the model from a config file and a checkpoint file
    device = 'cuda:0'
    weght_combine = WeightCombine()
    # model = init_model(args.config, args.checkpoint, device=args.device)
    config_lane = 'projects/BEVLane/configs/bevfusion_lidar_cam/bevfusion_lidar-cam_lane_base/bevfusion_lidar-cam_lane_nusc_fullatten_voxel0075_base_noboxhead.py'
    checkpoint_lane = 'work_dirs/bevfusion_lidar-cam_lane_nusc_fullatten_voxel0075_base_nohead/epoch_17.pth'
    config_box = 'projects/BEVLane/configs/bevfusion_lidar_cam/bevfusion_lidar-cam_lane_base_step3/bevfusion_lidar-cam_lane_base_step2_boxhead.py'
    checkpoint_box = 'work_dirs/bevfusion_lidar-cam_lane_base_step2_boxhead/epoch_3.pth'
    config_all = 'projects/BEVLane/configs/bevfusion_lidar_cam/bevfusion_lidar-cam_lane_base_step3/bevfusion_lidar-cam_lane_base_step3_twohead.py'
    checkpoint_all = 'work_dirs/bevfusion_lidar-cam_lane_base_step3_twohead/epoch_1.pth'
    # model_lane = init_model(config_lane, checkpoint_lane, device=device)
    # model_box = init_model(config_box, checkpoint_box, device=device)
    # model_all = init_model(config_all, checkpoint_all, device=device)
    model_lane = torch.load(checkpoint_lane)
    model_box = torch.load(checkpoint_box)
    model_all = torch.load(checkpoint_all)
    # weght_combine.show_weight(model_lane)
    # weght_combine.combine_weight(model_lane, model_box, model_all)
    # save_checkpoint(model_all, 'combine.pth')

    # test
    model_all = init_model(config_all, 'combine.pth', device=device)

if __name__ == '__main__':
    args = parse_args()
    main(args)