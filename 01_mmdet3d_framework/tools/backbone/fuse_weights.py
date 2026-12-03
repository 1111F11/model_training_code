import torch
import time

final_ckpt = torch.load('work_dirs/lidar_centerhead_lanehead_occhead_lidar_camera_0119/pretrain/iter_16000.pth')
final_ckpt_state = final_ckpt['state_dict']

ckpt2 = torch.load('work_dirs/lidar_centerhead_lanehead_occhead_lidar_camera_0119/pretrain/iter_15000_swa.pth')
ckpt2_state = ckpt2['state_dict']

alpha = 0.5
for key, value in final_ckpt_state.items():
    if key in ckpt2_state:
        final_ckpt_state[key] = alpha *final_ckpt_state[key] + ckpt2_state[key].to(value.device) * ( 1- alpha)

file_prefix = time.strftime('%Y%m%d_%H%M', time.localtime())
filepath = 'work_dirs/lidar_centerhead_lanehead_occhead_lidar_camera_0119/fused_{}.pth'.format(file_prefix)
torch.save(final_ckpt, filepath)
print('saving to:', filepath)

