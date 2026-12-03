import os 
import torch
from collections import deque

workspaceFolder = 'work_dirs/lidar_centerhead_lanehead_occhead_lidar_camera_0119'

iter_list = list(range(10000, 16000, 1000))
ckpt_paths = [f'iter_{x}.pth' for x in iter_list]

window_size = len(ckpt_paths)
assert window_size <= len(ckpt_paths)
ckpt_queue = deque(maxlen=window_size)
final_ckpt = {}

for path in ckpt_paths:
    path = os.path.join(workspaceFolder, path)
    assert os.path.exists(path)
    print('loading:', path)
    ckpt = torch.load(path)
    if len(ckpt_queue) == 0:
        final_ckpt.update(ckpt)
        ckpt_queue.append(ckpt)
    else:
        if len(ckpt_queue) >= window_size:
            removed_state = ckpt_queue[0]['state_dict']
            for key, value in final_ckpt['state_dict'].items():
                final_ckpt['state_dict'][key] = (value * window_size - removed_state[key] + ckpt['state_dict'][key]) / window_size
            ckpt_queue.append(ckpt)
        else:
            for key, value in final_ckpt['state_dict'].items():
                final_ckpt['state_dict'][key] = (value * len(ckpt_queue) + ckpt['state_dict'][key]) / (len(ckpt_queue) + 1)
            ckpt_queue.append(ckpt)
     
    if len(ckpt_queue) >= window_size:
        filename = os.path.splitext(os.path.basename(path))[0]
        torch.save(final_ckpt, os.path.join(workspaceFolder, filename + "_swa.pth"))
        

