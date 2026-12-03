from fileinput import filename
import mmcv
from pathlib import Path
from tools.visual.show_utils import draw_camera_bbox3d_on_img
import cv2
import numpy as np
import matplotlib.pyplot as plt

def save_img_bevlane(raw_pts,
                     raw_img,
                     lidar2img_rt,
                     keyward='',
                     max_distance=120,
                     thickness=-1):
    """Project the 3D points cloud on 2D image.

    Args:
        points (numpy.array): 3D points cloud (x, y, z) to visualize.
        raw_img (numpy.array): The numpy array of image.
        lidar2img_rt (numpy.array, shape=[4, 4]): The projection matrix
            according to the camera intrinsic parameters.
        max_distance (float, optional): the max distance of the points cloud.
            Default: 70.
        thickness (int, optional): The thickness of 2D points. Default: -1.
    """
    save_dir='visual/bevlane'
    img = raw_img.copy()
    points_list = raw_pts.copy()
    for points in points_list:
        if len(points.shape) == 1:  # for bezier
            points = points.reshape(-1, 3)
        elif points.shape[1] == 2:  # for point
            points = np.hstack([points, np.zeros(len(points)).reshape(-1, 1)])
        num_points = points.shape[0]
        pts_4d = np.concatenate([points[:, :3], np.ones((num_points, 1))], axis=-1)
        pts_2d = pts_4d @ lidar2img_rt.T

        # cam_points is Tensor of Nx4 whose last column is 1
        # transform camera coordinate to image coordinate
        pts_2d[:, 2] = np.clip(pts_2d[:, 2], a_min=1e-5, a_max=99999)
        pts_2d[:, 0] /= pts_2d[:, 2]
        pts_2d[:, 1] /= pts_2d[:, 2]

        fov_inds = ((pts_2d[:, 0] < img.shape[1])
                    & (pts_2d[:, 0] >= 0)
                    & (pts_2d[:, 1] < img.shape[0])
                    & (pts_2d[:, 1] >= 0))

        imgfov_pts_2d = pts_2d[fov_inds, :3]  # u, v, d

        cmap = plt.cm.get_cmap('hsv', 256)
        cmap = np.array([cmap(i) for i in range(256)])[:, :3] * 255
        for i in range(imgfov_pts_2d.shape[0]):
            depth = imgfov_pts_2d[i, 2]
            color = cmap[np.clip(int(max_distance * 10 / depth), 0, 255), :]
            cv2.circle(
                img,
                center=(int(np.round(imgfov_pts_2d[i, 0])),
                        int(np.round(imgfov_pts_2d[i, 1]))),
                radius=1,
                color=tuple(color),
                thickness=thickness,
            )
    mmcv.imwrite(img, f'{save_dir}/project_pts_img-{keyward}.jpg')

def save_img(results, folder):
    # dir='/media/lengjing/data/model/mmdetection3d/work_dirs/lift_spat3d_efficent_BDA/data_pipeline'
    # dir='/root/code/dl_framework/work_dirs/data_pipeline/lift_spat3d_efficent_BDA'
    save_dir='/home/lengjing/Documents/code/dl_framework/input_data'
	# save_dir='/root/code/input_data'
    # save_dir = results['save_dir']
    Path(save_dir, folder).mkdir(parents=True, exist_ok=True)
    for i, (img, filename) in enumerate(zip(results['img'], results['filename'])):
        name = filename.split('/')[-1]
        mmcv.imwrite(img, save_dir+'/'+ folder + '/' + name)
        if 'gt_depth' in results:
            mmcv.imwrite(results['gt_depth'][i], dir+'/'+ folder + '/' + name.split('.')[0] + '_depth.png')

def save_img_mono3d(results, folder):
    # dir='/media/lengjing/data/model/mmdetection3d/work_dirs/lift_spat3d_efficent_BDA/data_pipeline'
    # dir='/root/code/dl_framework/work_dirs/data_pipeline/lift_spat3d_efficent_BDA'
    save_dir='/home/lengjing/Documents/code/dl_framework/input_data'
    # save_dir = results['save_dir']
    Path(save_dir, folder).mkdir(parents=True, exist_ok=True)
    if isinstance(results['filename'], list):
        for i in range(len(results['filename'])):
            name = results['filename'][i].split('/')[-1]
            # show box
            bboxes3d = results['gt_bboxes_3d']
            # show_img = draw_camera_bbox3d_on_img(bboxes3d, results['img'], results['cam2img'])
            show_img = draw_camera_bbox3d_on_img(bboxes3d, results['img'][i], results['lidar2img'][i])
            cv2.imwrite(save_dir+'/'+ folder + '/' + name, show_img)
    else:
        name = results['filename'].split('/')[-1]
        # show box
        bboxes3d = results['gt_bboxes_3d']
        # show_img = draw_camera_bbox3d_on_img(bboxes3d, results['img'], results['cam2img'])
        show_img = draw_camera_bbox3d_on_img(bboxes3d, results['img'], results['lidar2img'])
        cv2.imwrite(save_dir+'/'+ folder + '/' + name, show_img)