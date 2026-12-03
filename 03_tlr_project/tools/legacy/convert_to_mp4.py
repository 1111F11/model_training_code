import cv2
from pathlib import Path
root_dir='/home/lengjing/Documents/code/dl-framework-2d/visual_result/centernet_resnet18_140e_1920x512_demo/epoch_100.pth_0.4_org'
exp_name='2022_0621_for_obstacle_front_narraw'
folder = root_dir + '/' + exp_name
out_video = root_dir + '/' + exp_name+ '/' + exp_name + '.mp4'
folder_list = sorted(list(Path(folder).iterdir()))
image=cv2.imread(str(folder_list[0]))
# cv2.imshow("new window", image)   
image_info=image.shape
height=image_info[0]
width=image_info[1]
size=(height,width)
# print(size)
fps=10

video = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height)) #创建视频流对象-格式一
for file_name in folder_list:
    image=cv2.imread(str(file_name))
    video.write(image)  # 向视频文件写入一帧--只有图像，没有声音
cv2.waitKey()