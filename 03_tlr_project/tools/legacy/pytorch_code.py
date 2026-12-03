import torch
import numpy as np
import cv2
## 获取tensor中大于0的index 将A中的index 赋值
# corners_flag_targets = torch.zeros(4,5, dtype=torch.float32)
# responsible_corners = torch.tensor([[-1,-1,-1,2,2],[3,3,-1,-1,-1]],dtype=torch.float32)
# print(corners_flag_targets)
# cc = torch.tensor([1,2])
# mask = (torch.gt(responsible_corners,0) *1).to(torch.float32) # 大于
# corners_flag_targets[cc] = mask
# print(responsible_corners)

# print(corners_flag_targets)

# ####

# cc = torch.zeros([2,2,34])
# print(cc.shape)


def imnormalize_(img, mean, std, to_rgb=True):
    """Inplace normalize an image with mean and std.

    Args:
        img (ndarray): Image to be normalized.
        mean (ndarray): The mean to be used for normalize.
        std (ndarray): The std to be used for normalize.
        to_rgb (bool): Whether to convert to rgb.

    Returns:
        ndarray: The normalized image.
    """
    # cv2 inplace normalization does not accept uint8
    assert img.dtype != np.uint8
    mean = np.float64(mean.reshape(1, -1))
    stdinv = 1 / np.float64(std.reshape(1, -1))
    if to_rgb:
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB, img)  # inplace
    cv2.subtract(img, mean, img)  # inplace
    cv2.multiply(img, stdinv, img)  # inplace
    return img

img =torch.tensor([103.53, 116.28, 123.675])
mean= torch.tensor([103.53, 116.28, 123.675])
std=torch.tensor([1, 1, 1])
imnormalize_(img,mean,std)