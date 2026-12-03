import mmcv
import cv2
from crop_resize_img import resize,crop_to_samesize
import os
root_dir = '/home/lengjing/Documents/code/dl_framework/data/test/data/20221212_82_7v/1/7V/'
filename = 'front_wide_3514_1670833641_833333195'
img = cv2.imread(root_dir + '/' + filename + '.org.jpg')
# scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')
# cv2.imwrite(root_dir + '/' + filename + '.resize.jpg', scaled_img)

result_folder = './'
scale_x=0.8
scale_y=0.8
# origin_w=int((img.shape[1]*scale_x-1920)/2)
origin_w=900
origin_h=400
crop_size=(1080,1920)
img_resize = resize(img,scale_x,scale_y)
# img_crop = crop_to_samesize(img_resize, origin_h=origin_h, origin_w=origin_w)
img_crop = img[origin_h:origin_h+crop_size[0], origin_w:origin_w+crop_size[1],...]
mmcv.imwrite(img_resize, os.path.join(filename + '_resize.jpg'))
mmcv.imwrite(img_crop, os.path.join(filename + '_crop.jpg'))