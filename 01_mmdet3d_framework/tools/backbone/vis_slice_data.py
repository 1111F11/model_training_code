import time
import mmengine
import numpy as np 
import mmcv 

pkl = mmengine.load('data/merged_lane_occ_objclass16/train_0506/slice_data/lane/0/0.pkl')
data = pkl['data']
print(data.keys())

# file = 'data/occ_data/anno_occ_obj_720x256_25d/perception-data-label/manfu_data/bevlane/manfu_bevlane_20240220/ORIN_v2209203202/produce_20240131/highway_data_20231101/EP41-ORIN-0S04-00G_20240102_200828/EP41-ORIN-0S04-00G_EP41_ORIN_02.08.07_1121_20231101-010935_59.mcap/label_file/1698801029100278784_25d.npy'

# data = np.load(file)
# print(data.shape)

# img = mmcv.imread('data/hozon/data/molar_bevlane_20230921/2023-09-20/tlr_v/batch_5/EP40-PVS-42_EP40_MDC_0930_1215_2023-07-19-20-53-47_88.bag/label_file/1689800034688737024/camera-71-1689800034.700000048.resize.jpg')
# print(img.shape)
