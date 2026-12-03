import cv2
import os


folders_root = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/badcase/history/night_4'
save_path = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/video/night_4'
os.makedirs(save_path, exist_ok=True)

frame_rate = 6  # 帧率（每秒帧数）
choice_folder = ['tlr_sequence_remove_layer_fp16_5frame_resetonnx_mode_simplifytlrsequence', ]
for index, image_folder in enumerate(os.listdir(folders_root)):
    # if image_folder not in choice_folder:
    #     continue

    print(image_folder)
    video_name = os.path.join(save_path, image_folder + '.mp4')

    image_folder_path =  os.path.join(folders_root, image_folder, 'e2e_vis_img_results')
    # 获取图像文件列表
    image_list = sorted(os.listdir(image_folder_path))
    images = [img for img in image_list if img.endswith(".jpg")]
    frame = cv2.imread(os.path.join(image_folder_path, images[0]))
    height, width, layers = frame.shape

    if index == 0:
        # 使用OpenCV VideoWriter创建视频对象
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 视频编码器
        video = cv2.VideoWriter(video_name, fourcc, frame_rate, (width, height))

    # 将图像添加到视频中
    for image in images:
        img = cv2.imread(os.path.join(image_folder_path, image))
        video.write(img)

# 释放视频对象
video.release()

print(f"视频已保存为 {video_name}")
