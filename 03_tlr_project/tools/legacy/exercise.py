# import cv2
# import numpy as np
# import mmcv
# seqimgs = []
# img = np.ones((3,4,3))
# for j in range(3):
#     imgs = []
#     for i in range(2):
#         imgs.append(img*i)
#     imgs = np.stack([value for value in imgs],axis=0)
#     seqimgs.append(imgs)
# seqimgs = np.stack(seqimgs, axis=0)   

# # print(seqimgs)  
# print(seqimgs.shape)
# seqimgs = seqimgs.astype(np.float32)
# # print(seqimgs.shape)
# T,N,H,W,C = seqimgs.shape
# reshape_imgs = seqimgs.reshape(T*N, H, W, C)
# print(reshape_imgs.shape)

# aaaaa = []
# for i in range(T*N):
#     single_img, w_scale, h_scale = mmcv.imresize(
#                     reshape_imgs[i],
#                     (2,3),
#                     return_scale=True,
#                     interpolation='bilinear',
#                     backend='cv2')
#     print(single_img.shape)
#     aaaaa.append(single_img)
# aaaaa = np.stack(aaaaa, axis=0).reshape(T,N,2,3,C)  
# print(aaaaa) 
# print(aaaaa.shape)


# # image, w_scale, h_scale = mmcv.imresize(
# #                     seqimgs,
# #                     (20,30),
# #                     return_scale=True,
# #                     interpolation='bilinear',
# #                     backend='cv2')
# # print(image.shape)
# # ccc = cv2.resize(seqimgs,(20,30))
# class HozonFsdTlrResize():
#     def __init__(self, img_scale):
#         self.img_scale = img_scale
        
#     def __call__(self, results):
#         seq_imgs = results['ori_imgs']
#         T,N,H,W,C = seqimgs.shape
#         reshape_seq_imgs = seqimgs.reshape(T*N, H, W, C)
#         seq_resize_tmp_imgs = []
#         for i in range(T*N):
#             resize_img, w_scale, h_scale = mmcv.imresize(
#                     reshape_seq_imgs[i],
#                     self.img_scale,
#                     return_scale=True,
#                     interpolation=self.interpolation,
#                     backend=self.backend)
#             seq_resize_tmp_imgs.append(resize_img)
            
#         seq_resize_imgs = np.stack(seq_resize_tmp_imgs, axis=0).reshape(T, N, self.img_scale[0], self.img_scale[1], C)  
#         results['imgs'] = seq_resize_imgs

#         scale_factor = np.array([w_scale, h_scale, w_scale, h_scale], dtype=np.float32)
#         results['img_shape'] = resize_img.shape
#         results['scale_factor'] = scale_factor
        
#         return results


# import torch

# # 创建一个示例的 query 张量
# query = torch.tensor([[1], [2]])

# # 查看原始 query 张量的形状
# print("原始 query 张量的形状:", query.shape)
# print(query)
# # 输出: 原始 query 张量的形状: torch.Size([2, 1])

# # 在维度1上插入一个新的维度
# query = query.unsqueeze(1)
# # 查看添加新维度后的形状
# print("添加新维度后的形状:", query.shape)
# # 输出: 添加新维度后的形状: torch.Size([2, 1, 1])
# print(query)

# # 在维度1上重复3次
# N = 3
# query = query.repeat(1, N,  1)
# # query = query.repeat(N, 1, 1, 1)

# # 查看重复 N 次后的形状
# print("重复 N 次后的形状:", query.shape)
# print(query)

# 输出: 重复 N 次后的形状: torch.Size([2, 3, 1, 1])
max_epochs = 80
lr_decay_step= 5
step_value = list(range(lr_decay_step, max_epochs, lr_decay_step))
print(step_value)