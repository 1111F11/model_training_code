# Copyright (c) Phigent Robotics. All rights reserved.
import argparse
import json
import pickle
import cv2
import numpy as np
import os
from pyquaternion.quaternion import Quaternion
from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes as LB
import open3d as o3d
from tqdm import tqdm
import mmcv
def check_point_in_img(points, height, width):
    valid = np.logical_and(points[:, 0] >= 0, points[:, 1] >= 0)
    valid = np.logical_and(valid,
                           np.logical_and(points[:, 0] < width,
                                          points[:, 1] < height))
    return valid


def depth2color(depth):
    gray = max(0, min((depth + 2.5) / 3.0, 1.0))
    max_lumi = 200
    colors = np.array([[max_lumi, 0, max_lumi], [max_lumi, 0, 0],
                       [max_lumi, max_lumi, 0], [0, max_lumi, 0],
                       [0, max_lumi, max_lumi], [0, 0, max_lumi]],
                      dtype=np.float32)
    if gray == 1:
        return tuple(colors[-1].tolist())
    num_rank = len(colors)-1
    rank = np.floor(gray*num_rank).astype(np.int)
    diff = (gray-rank/num_rank)*num_rank
    return tuple((colors[rank]+(colors[rank+1]-colors[rank])*diff).tolist())


def lidar2img(points_lidar, camrera_info):
    points_lidar_homogeneous = \
        np.concatenate([points_lidar,
                        np.ones((points_lidar.shape[0], 1),
                                dtype=points_lidar.dtype)], axis=1)
    camera2lidar = np.eye(4, dtype=np.float32)
    lidar2camera = np.eye(4, dtype=np.float32)
    if 'sensor2lidar_rotation' in camrera_info:
        camera2lidar[:3, :3] = camrera_info['sensor2lidar_rotation']
        camera2lidar[:3, 3] = camrera_info['sensor2lidar_translation']
        lidar2camera = np.linalg.inv(camera2lidar)
    elif 'lidar2sensor_rotation' in camrera_info:
        lidar2camera[:3, :3] = camrera_info['lidar2sensor_rotation']
        lidar2camera[:3, 3] = camrera_info['lidar2sensor_translation']
    else:
        assert "No support"
    points_camera_homogeneous = points_lidar_homogeneous @ lidar2camera.T
    points_camera = points_camera_homogeneous[:, :3]
    valid = np.ones((points_camera.shape[0]),dtype=bool)
    valid = np.logical_and(points_camera[:, -1] > 0.5, valid)
    points_camera = points_camera / points_camera[:, 2:3]
    camera2img = camrera_info['cam_intrinsic']
    points_img = points_camera @ camera2img.T
    points_img = points_img[:, :2]
    return points_img, valid


def get_lidar2global(infos):
    lidar2ego = np.eye(4, dtype=np.float32)
    lidar2ego[:3, :3] = Quaternion(infos['lidar2ego_rotation']).rotation_matrix
    lidar2ego[:3, 3] = infos['lidar2ego_translation']
    ego2global = np.eye(4, dtype=np.float32)
    ego2global[:3, :3] = Quaternion(infos['ego2global_rotation']).rotation_matrix
    ego2global[:3, 3] = infos['ego2global_translation']
    return ego2global @ lidar2ego

def convert_to_img_coord(position_lidar, show_range, scale, use_inverse=True):
    range_x = show_range[0]
    range_y = show_range[1]
    coord_img = position_lidar.copy()
    if use_inverse:
        coord_img[..., 0] = -position_lidar[..., 1]
        coord_img[..., 1] = -position_lidar[..., 0]
    else:
        coord_img = position_lidar
        
    coord_img[...,0] = (coord_img[...,0] + range_y/2.0) * scale[1]
    coord_img[...,1] = (coord_img[...,1] + range_x/2.0) * scale[0]
    return coord_img

def meshgrid(interval, scale, canvas, show_range):#meter
    # canvas_coord = convert_to_img_coord(canvas)
    range_x = show_range[0]
    range_y = show_range[1]
    # interval_img = (interval + range_x/2.0) * scale
    # range_x = canvas.shape[1]
    # x = np.arange((-range_x+interval)/2, (range_x+interval)/2, interval)
    # y = np.arange((-range_y+interval)/2, (range_y+interval)/2, interval)
    x = np.arange(-range_x/2, range_x/2, interval)
    y = np.arange(-range_y/2, range_y/2, interval)
    x += interval/2
    y += interval/2
    xx1, yy1 = np.meshgrid(x, y)  # 转换成二维的矩阵坐标
    # convert to image coor
    coord_grid = np.stack([xx1, yy1], axis=-1) #(H,W,2)
    coord_img = convert_to_img_coord(coord_grid, show_range, scale).astype(np.int)
    for i in range(coord_img.shape[0]):
        start_coord = coord_img[i][0]
        end_coord = coord_img[i][-1]
        cv2.line(canvas, start_coord, end_coord, color=(255,255,255), thickness=1)
        
    for j in range(coord_img.shape[1]):
        start_coord = coord_img[0][j]
        end_coord = coord_img[-1][j]
        cv2.line(canvas, start_coord, end_coord, color=(255,255,255), thickness=1)
    cv2.imwrite('test_canvas.jpg', canvas)
    return canvas

def parse_args():
    parser = argparse.ArgumentParser(description='Visualize the predicted '
                                                 'result of nuScenes')
    parser.add_argument('res',
                        help='Path to the predicted result in json format')
    parser.add_argument('--show-range',
                        nargs='+',
                        type=int,
                        # default=50,
                        help='Range of visualization in BEV')
    parser.add_argument('--canva-size',
                        nargs='+',
                        type=int,
                        # default=1000,
                        help='Size of canva in pixel')
    parser.add_argument('--vis-frames',
                        type=int,
                        default=500,
                        help='Number of frames for visualization')
    parser.add_argument('--scale-factor',
                        type=float,
                        default=4,
                        help='Trade-off between image-view and bev in size of '
                             'the visualized canvas')
    parser.add_argument('--vis-thred',
                        type=float,
                        default=0.3,
                        help='Threshold the predicted results')
    parser.add_argument('--draw-gt', action='store_true')
    parser.add_argument('--version',
                        type=str,
                        default='val',
                        help='Version of nuScenes dataset')
    parser.add_argument('--root_path',
                        type=str,
                        default='./data/nuscenes',
                        help='Path to nuScenes dataset')
    parser.add_argument('--save_path',
                        type=str,
                        default='./vis',
                        help='Path to save visualization results')
    parser.add_argument(
        '--format',
        type=str,
        default='video',
        choices=['video', 'image'],
        help='The desired format of the visualization result')
    parser.add_argument('--fps',
                        type=int,
                        default=20,
                        help='Frame rate of video')
    parser.add_argument('--video-prefix',
                        type=str,
                        default='vis',
                        help='name of video')
    parser.add_argument('--pkl_path',
                        type=str,
                        default='./data/nuscenes',
                        help='Path to nuScenes dataset')
    parser.add_argument('--dataset_type',
                        type=str,
                        default='nusc',
                        help='Path to nuScenes dataset')
    parser.add_argument('--interval',
                        type=int,
                        default='10',
                        help='Path to nuScenes dataset')
    args = parser.parse_args()
    return args


color_map = {0: (255, 255, 0),
             1: (0, 255, 255)}

def main():
    args = parse_args()
    # load predicted results
    res = json.load(open(args.res, 'r'))
    # load dataset information
    # info_path = args.root_path + '/nuscenes_infos_%s.pkl' % args.version
    info_path = args.pkl_path
    dataset = pickle.load(open(info_path, 'rb'))
    # prepare save path and medium
    vis_dir = args.save_path
    if not os.path.exists(vis_dir):
        os.makedirs(vis_dir)
    print('saving visualized result to %s' % vis_dir)
    scale_factor = args.scale_factor
    canva_size = np.array(args.canva_size).astype(int)
    show_range = np.array(args.show_range).astype(int)
    scale = np.array([canva_size[0] / show_range[0], canva_size[1] / show_range[1]]) # (x,y)
    if args.dataset_type == 'nusc':
        views = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
        img_shape = (1600,900)
    elif args.dataset_type == 'hozon':
        views =  ['front_left', 'front_wide', 'front_right', 'back_left', 'back', 'back_right']
        img_shape = (1920,1080)
    else:
        assert "No Support dataset_type"
    if args.format == 'video':
        # fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vout = cv2.VideoWriter(os.path.join(vis_dir,
                                            '%s.mp4' % args.video_prefix),
                               fourcc, args.fps, (int(img_shape[0] / scale_factor * 3),
                                            int(img_shape[1] / scale_factor * 2 +
                                                canva_size[1])))

    draw_boxes_indexes_bev = [(0, 1), (1, 2), (2, 3), (3, 0)]
    draw_boxes_indexes_img_view = [(0, 1), (1, 2), (2, 3), (3, 0),
                                   (4, 5), (5, 6), (6, 7), (7, 4),
                                   (0, 4), (1, 5), (2, 6), (3, 7)]
    
    print('start visualizing results')
    
    for infos in mmcv.track_iter_progress(dataset['infos'][:min(args.vis_frames,
                                                      len(dataset['infos']))]):
        # if cnt % 100 == 0:
        #     print('%d/%d' % (cnt, min(args.vis_frames, len(dataset['infos']))))
        # collect instances
        pred_res = res['results'][infos['token']]
        pred_boxes = [pred_res[rid]['translation'] + pred_res[rid]['size'] +
                      [-Quaternion(pred_res[rid]['rotation']).yaw_pitch_roll[0]
                       - np.pi / 2] for rid in range(len(pred_res))]
        if len(pred_boxes) == 0:
            corners_lidar = np.zeros((0, 3), dtype=np.float32)
        else:
            pred_boxes = np.array(pred_boxes, dtype=np.float32)
            boxes = LB(pred_boxes, origin=(0.5, 0.5, 0.5))
            if args.dataset_type == "nusc":
                corners_global = boxes.corners.numpy().reshape(-1, 3)
                corners_global = np.concatenate(
                    [corners_global, np.ones([corners_global.shape[0], 1])], axis=1)
                l2g = get_lidar2global(infos)
                corners_lidar = corners_global @ np.linalg.inv(l2g).T
            elif args.dataset_type == "hozon":
                corners_lidar = boxes.corners.numpy().reshape(-1,3)
            corners_lidar = corners_lidar[:, :3]
        pred_flag = np.ones((corners_lidar.shape[0]//8,), dtype=np.bool)
        scores = [pred_res[rid]['detection_score'] for rid in
                  range(len(pred_res))]
        
        ######### valid box
        valid_ids = np.array(np.where(np.array(scores) > args.vis_thred)[0])
        scores = np.array(scores)[valid_ids].tolist()
        valid_corners= []
        for valid_id in valid_ids:
            valid_corners.append(corners_lidar[valid_id*8:(valid_id+1)*8])
        # corners_lidar = corners_lidar[:(valid_ids[-1]+1)*8,:]
        corners_lidar = np.array(valid_corners).reshape(-1,3)
        pred_flag = pred_flag[valid_ids]
        # valid_ids = np.array(np.where(scores> args.vis_thred))[0]
        # valid_corners_lidar = corners_lidar[:(valid_ids[-1]+1)*8,:]

        if args.draw_gt:
            corners_lidar_gt = \
                LB(infos['gt_boxes'],
                   origin=(0.5, 0.5, 0.5)).corners.numpy().reshape(-1, 3)
            corners_lidar = np.concatenate([corners_lidar, corners_lidar_gt], axis=0)
            gt_flag = np.ones((corners_lidar_gt.shape[0] // 8), dtype=np.bool)
            pred_flag = np.concatenate([pred_flag, np.logical_not(gt_flag)],
                                       axis=0)
            scores = scores+[0 for _ in range(infos['gt_boxes'].shape[0])]
            
        scores = np.array(scores, dtype=np.float32)
        sort_ids = np.argsort(scores)
        
        
        # image view
        imgs = []
        for view in views:
            img = cv2.imread(infos['cams'][view]['data_path'])
            # draw instances
            
            corners_img, valid = lidar2img(corners_lidar, infos['cams'][view])
            valid = np.logical_and(valid,
                                check_point_in_img(corners_img,
                                                    img.shape[0],
                                                    img.shape[1]))
            valid = valid.reshape(-1, 8)
            corners_img = corners_img.reshape(-1, 8, 2).astype(np.int)
            for aid in range(valid.shape[0]):
                for index in draw_boxes_indexes_img_view:
                    if valid[aid,index[0]] and valid[aid, index[1]]:
                        cv2.line(img,
                                corners_img[aid, index[0]],
                                corners_img[aid, index[1]],
                                color=color_map[int(pred_flag[aid])],
                                thickness=4)
            imgs.append(img)

        # bird-eye-view
        canvas = np.zeros((int(canva_size[0]), int(canva_size[1]), 3), dtype=np.uint8)

        # canvas = meshgrid(args.interval, scale, canvas, show_range)

        # draw lidar points
        if args.dataset_type == 'nusc':
            lidar_points = np.fromfile(infos['lidar_path'], dtype=np.float32)
            lidar_points_ = lidar_points.reshape(-1, 5)[:,:3]
        elif args.dataset_type == 'hozon':
            pcd = o3d.io.read_point_cloud(infos['lidar_path'])
            lidar_points_ = np.asarray(pcd.points)
        lidar_points = lidar_points_.copy()
         ## convert x,y
        lidar_points = convert_to_img_coord(lidar_points, show_range, scale).astype(np.int)
        for p in lidar_points:
            if check_point_in_img(p.reshape(1,3),
                                  canvas.shape[0],
                                  canvas.shape[1])[0]:
                color = depth2color(p[2])
                cv2.circle(canvas, (int(p[0]), int(p[1])),
                           radius=0, color=color, thickness=1)

        # draw instances
        corners_lidar_ = corners_lidar.reshape(-1, 8, 3)

        # corners_lidar[:, :, 1] = -corners_lidar_[:, :, 1]
        ## convert x,y
        corners_lidar = corners_lidar_.copy()

        corners_lidar[:, :, 0] = -corners_lidar_[:, :, 1]
        corners_lidar[:, :, 1] = -corners_lidar_[:, :, 0]
        
        bottom_corners_bev = corners_lidar[:, [0, 3, 7, 4], :2]
        # bottom_corners_bev = (bottom_corners_bev + show_range) / \
        #                      show_range / 2.0 * canva_size
        bottom_corners_bev = convert_to_img_coord(bottom_corners_bev, show_range, scale, use_inverse=False)
        # bottom_corners_bev = (bottom_corners_bev + show_range/2.0) * scale
        bottom_corners_bev = np.round(bottom_corners_bev).astype(np.int32)
        center_bev = corners_lidar[:, [0, 3, 7, 4], :2].mean(axis=1)
        head_bev = corners_lidar[:, [0, 4], :2].mean(axis=1)
        # canter_canvas = (center_bev + show_range) / show_range / 2.0 * \
        #                 canva_size
        # canter_canvas = (center_bev + show_range/2.0) * scale
        canter_canvas = convert_to_img_coord(center_bev, show_range, scale, use_inverse=False)
        center_canvas = canter_canvas.astype(np.int32)
        # head_canvas = (head_bev + show_range) / show_range / 2.0 * canva_size
        # head_canvas = (head_bev + show_range/2.0) * scale
        head_canvas = convert_to_img_coord(head_bev, show_range, scale, use_inverse=False)
        head_canvas = head_canvas.astype(np.int32)

        for rid in sort_ids:
            score = scores[rid]
            if score < args.vis_thred and pred_flag[rid]:
                continue
            score = min(score*2.0, 1.0) if pred_flag[rid] else 1.0
            color = color_map[int(pred_flag[rid])]
            for index in draw_boxes_indexes_bev:
                cv2.line(canvas,
                         bottom_corners_bev[rid, index[0]],
                         bottom_corners_bev[rid, index[1]],
                         [color[0] * score,
                          color[1] * score,
                          color[2] * score],
                         thickness=3)
            cv2.line(canvas, center_canvas[rid], head_canvas[rid],
                     [color[0] * score, color[1] * score, color[2] * score],
                     3, lineType=8)

        # fuse image-view and bev
        empyt_fill_rows=0#100
        img = np.zeros((img_shape[1] * 2 + empyt_fill_rows, int(img_shape[0] * 3 + canva_size[1] * scale_factor), 3),
                       dtype=np.uint8)
        img[:img_shape[1], :img_shape[0]*3, :] = np.concatenate(imgs[:3], axis=1)
        img_back = np.concatenate([imgs[3][:, ::-1, :],
                                   imgs[4][:, ::-1, :],
                                   imgs[5][:, ::-1, :]], axis=1)
        # img[img_shape[1] + canva_size * scale_factor:, :, :] = img_back
        img[img_shape[1]:2*img_shape[1], :img_shape[0]*3, :] = img_back
        img = cv2.resize(img, (int(img_shape[0] / scale_factor * 3 + canva_size[1]),
                               int(img_shape[1] / scale_factor * 2 +empyt_fill_rows)))
        # cv2.imwrite(os.path.join(vis_dir, '_tmp%s.jpg' % infos['token']), img)
        # cv2.imwrite(os.path.join(vis_dir, '_tmp2%s.jpg' % infos['token']), canvas)
        # h_begin = int((img_shape[1] * 2 / scale_factor + empyt_fill_rows - canva_size[0]) // 2)
        h_begin = 0
        w_begin = int(img_shape[0] / scale_factor * 3)
        img[h_begin:h_begin+canva_size[0],w_begin:, :] = canvas
        if args.format == 'image':
            cv2.imwrite(os.path.join(vis_dir, '%s.jpg' % infos['token']), img)
        elif args.format == 'video':
            vout.write(img)
    # if args.format == 'video':
    #     vout.release()


if __name__=='__main__':
    main()