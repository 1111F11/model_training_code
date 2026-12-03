import numpy as np 
import mmengine 
import torch 
import os 

def _swap_ema_state_dict(checkpoint):
    """Swap the state dict values of model with ema_model."""
    model_state = checkpoint['state_dict']
    ema_state = checkpoint['ema_state_dict']
    for k in ema_state:
        if k[:7] == 'module.':
            tmp = ema_state[k]
            ema_state[k] = model_state[k[7:]]
            model_state[k[7:]] = tmp

path = 'work_dirs/lidar_centerhead_lanehead_occhead_lidar_camera_0119/iter_17000.pth'
ckpt = torch.load(path)
print(ckpt.keys())

_swap_ema_state_dict(ckpt)

new_path = os.path.splitext(path)[0] + '_noema.pth'
torch.save(ckpt, new_path)

# path = 'modelzoo/lidar_centerhead_lanehead_occhead_lidar_camera_0119/backbone_class16_20240520.pth'
# ckpt = torch.load(path)
# max_value_map = {}
# for key, param in ckpt['state_dict'].items():
#     if 'weight' in key or 'bias' in key:
#         max_value = torch.max(torch.abs(param)).item()
#         if max_value > 5:
#             print(key, max_value)
#         max_value_map[key] = max_value

# sorted_dict = sorted(max_value_map.items(), key=lambda item: item[1])
# print(sorted_dict[-1])

# pkl = mmengine.load('data/merged_lane_occ_objclass16/train_0506/slice_data/object/0/0.pkl')
# data = pkl['data']
# for key, item in data.items():
#     if isinstance(item, dict):
#         print(key)
#         print(item)
#     else:
#         print(f'{key}: {item}')
#     print('---\n')


# ckpt1 = torch.load('work_dirs/lidar_centerhead_lanehead_occhead_lidar_camera_0119/iter_1000.pth')
# ckpt2 = torch.load('work_dirs/lidar_centerhead_lanehead_occhead_lidar_camera_0119/iter_3000.pth')

# for key in ckpt1['state_dict']:
#     ckpt1w = ckpt1['state_dict'][key]
#     ckpt2w = ckpt2['state_dict'][key]
#     diff = torch.max(torch.abs((ckpt1w - ckpt2w)))
#     if diff == 0:
#         print(key, diff)
