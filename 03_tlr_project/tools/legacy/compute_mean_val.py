import os
import torch
import imageio
import numpy as np
import cv2
 

root_path = '/root/wsy/workspace/TSR/dl-framework-2d/data/TSR_CLEAN_CROP73@2023-5-29-18-49/train/images'
filename = os.listdir(root_path)
 
startt = 0
CNum = 906   # 挑选多少图片进行计算
imgs=[]
for i in range(startt, startt+CNum):
    if 'camera-73' in filename[i]:
        continue
    img_path = os.path.join(root_path, filename[i])
    img = cv2.imread(img_path)
    img = img[:, :, :, np.newaxis]
    imgs.append(torch.Tensor(img))
    print(i)
 
torch_imgs = torch.cat(imgs, dim=3)
 
means, stdevs = [], []
for i in range(3):
    pixels = torch_imgs[:, :, i, :]  # 拉成一行
    means.append(torch.mean(pixels))
    stdevs.append(torch.std(pixels))
 
# cv2 读取的图像格式为BGR，PIL/Skimage读取到的都是RGB不用转
# means.reverse()  # BGR --> RGB
# stdevs.reverse()
 
print("normMean = {}".format(means))
print("normStd = {}".format(stdevs))
