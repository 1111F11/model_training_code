import cv2
import argparse
import numpy as np
import math
from typing import List, Tuple, Union
from shapely.geometry import MultiPoint, box
from pyquaternion import Quaternion
def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def check_point_in_img(points, height, width):
    valid = np.logical_and(points[:, 0] >= 0, points[:, 1] >= 0)
    valid = np.logical_and(valid,
                           np.logical_and(points[:, 0] < width,
                                          points[:, 1] < height))
    return valid

def show_lidar_points_in_bev(lidar_points, show_range, canva_size, canvas):
    lidar_points[:, :2] = (lidar_points[:, :2] + show_range) / \
                        show_range / 2.0 * canva_size # show_range*(canva_size/(2*show_range))
    
    for p in lidar_points:
        if check_point_in_img(p.reshape(1,3),
                            canvas.shape[1],
                            canvas.shape[0])[0]:
            color = depth2color(p[2])
            cv2.circle(canvas, (int(p[0]), int(p[1])),
                    radius=2, color=color, thickness=2)
    return canvas

def lidar2img_coord(lidar_coord, show_range, canva_size):
    '''
    input:lidar_coord: (...,2), lidar coord ,(x forward, y left, z up, origin in center)
    show_range: (x_min, y_min, x_max, y_max), lidar coord, (x forward, y left, z up, origin in center)
    canva_size: image size
    return
    img_coord: image coordinate, (x right, y down, origin in left top)
    '''
    img_coord = lidar_coord.copy()
    img_coord[..., 0] = -lidar_coord[..., 1]
    img_coord[..., 1] = lidar_coord[..., 0]
    img_coord[..., 0] = (img_coord[..., 0] - show_range[1]) / \
                        (show_range[3] - show_range[1]) * canva_size[0] # show_range*(canva_size/(2*show_range))
    img_coord[..., 1] = (show_range[2] - img_coord[..., 1]) / \
                        (show_range[2] - show_range[0]) * canva_size[1]
    return img_coord
                        
def show_lidar_points_in_bev2(lidar_points, show_range, canva_size, canvas):
    # lidar_points[:, 0] = (lidar_points[:, 0] - show_range[1]) / \
    #                     (show_range[3] - show_range[1]) * canva_size[0] # show_range*(canva_size/(2*show_range))
    # lidar_points[:, 1] = (show_range[2]-lidar_points[:, 1]) / \
    #                     (show_range[2] - show_range[0]) * canva_size[1]
    lidar_points = lidar2img_coord(lidar_points, show_range, canva_size)
    for p in lidar_points:
        if check_point_in_img(p.reshape(1,3),
                            canvas.shape[0],
                            canvas.shape[1])[0]:
            
            color = depth2color(p[2])
            cv2.circle(canvas, (int(p[0]), int(p[1])),
                    radius=2, color=color, thickness=2)
            # cv2.circle(canvas, (int(p[0]), int(p[1])),
            #         radius=50, color=(255,0,0), thickness=10)
    return canvas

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
    rank = np.floor(gray*num_rank).astype(np.int32)
    diff = (gray-rank/num_rank)*num_rank
    return tuple((colors[rank]+(colors[rank+1]-colors[rank])*diff).tolist())


def lidar2img(points_lidar, lidar2cam, cam_dist, cam_intrinsic, camera_model, img_aug_matrix=[]):
    points_lidar_homogeneous = \
        np.concatenate([points_lidar,
                        np.ones((points_lidar.shape[0], 1),
                                dtype=points_lidar.dtype)], axis=1)
   
    # points_camera_homogeneous = points_lidar_homogeneous @ lidar2cam.T
    points_camera_homogeneous = (lidar2cam @ points_lidar_homogeneous.T).T
    points_camera = points_camera_homogeneous[:, :3]
    valid = np.ones((points_camera.shape[0]),dtype=bool)
    valid = np.logical_and(points_camera[:, -1] > 0.0, valid)
    # camera_model='null'
    points_img = add_distortion(camera_model, points_camera,cam_intrinsic, cam_dist)
    if len(img_aug_matrix) != 0:
        post_rots = img_aug_matrix[:2, :2]
        post_trans = img_aug_matrix[:2, 3]
        points_img = np.matmul(post_rots, points_img.T).T + post_trans
    # points_camera = points_camera / points_camera[:, 2:3] 
    # camera2img = camrera_info['cam_intrinsic']
    # points_img = points_camera @ camera2img.T
    # points_img = points_img[:, :2]
    return points_img, valid

def lidar2img2(points_lidar, lidar2cam, cam_dist, cam_intrinsic, camera_model):
    points_lidar_homogeneous = \
        np.concatenate([points_lidar,
                        np.ones((points_lidar.shape[0], 1),
                                dtype=points_lidar.dtype)], axis=1)
   
    # points_camera_homogeneous = points_lidar_homogeneous @ lidar2cam.T
    points_camera_homogeneous = (lidar2cam @ points_lidar_homogeneous.T).T
    points_img = points_camera_homogeneous[:, :2]
    valid = np.ones((points_img.shape[0]),dtype=bool)
    # valid = np.logical_and(points_camera[:, -1] > 0.0, valid)
    # camera_model='null'
    # points_img = add_distortion(camera_model, points_camera,cam_intrinsic, cam_dist)
    # points_camera = points_camera / points_camera[:, 2:3] 
    # camera2img = camrera_info['cam_intrinsic']
    # points_img = points_camera @ camera2img.T
    # points_img = points_img[:, :2]
    return points_img, valid

def add_distortion(camera_model, point, intrinsic_mat, K):
    #camera_model:只有front_wide是鱼眼模型, point: 点云 (N,2),  intrinsic_mat 内参 (3,3), K 畸变系数 （d,1)
    pt2d = (point / point[:, 2:3])[:,:2] #(N,2)
    r2 = np.sum(pt2d*pt2d, axis=1) #(N)
    if camera_model == 'fisheye':
        r = np.sqrt(r2)
        theta = np.where(point[:,2]>0, np.arctan(r), np.pi - np.arctan(r))
        theta = np.where(point[:,2]==0, math.pi / 2, theta)
        theta_d = theta + K[0] * np.power(theta, 3) + K[1] * np.power(theta, 5) +  \
                    K[2] * np.power(theta, 7) +  K[3] * np.power(theta, 9)
        pt2d_distort = np.stack(((theta_d / r) * pt2d[:,0] * intrinsic_mat[0][0] + intrinsic_mat[0][2],
                            (theta_d / r) * pt2d[:,1] * intrinsic_mat[1][1] + intrinsic_mat[1][2]),axis=1)
    elif camera_model == 'pinhole':
        pt2d_distort = np.zeros((point.shape[0],2))
        if len(K) == 8:
            radial_ratio = (1 + K[0] * r2 + K[1] * np.power(r2, 2) +  K[4] * np.power(r2, 3)) / \
                            (1 + K[5] * r2 + K[6] * np.power(r2, 2) + K[7] * np.power(r2, 3))
        elif len(K) == 4:
            radial_ratio = 1 + K[0] * r2 + K[1] * np.power(r2, 2)
        pt2d_distort[:,0] = pt2d[:,0] * radial_ratio + 2 * K[2] * pt2d[:,0] * pt2d[:,1] + \
                            K[3] * (r2 + 2 * np.power(pt2d[:,0], 2))
        pt2d_distort[:,1] = pt2d[:,1] * radial_ratio + K[2] * (r2 + 2 * np.power(pt2d[:,1], 2)) + \
                            2 * K[3] * pt2d[:,0] * pt2d[:,1]
        pt2d_distort[:,0] = pt2d_distort[:,0] * intrinsic_mat[0][0] +  intrinsic_mat[0][2]
        pt2d_distort[:,1] = pt2d_distort[:,1] * intrinsic_mat[1][1] +  intrinsic_mat[1][2]
    elif camera_model == 'null':
        # 下面是不加畸变, 可以用于查看畸变参数是否正确
        pt2d_distort = np.stack((pt2d[:,0] * intrinsic_mat[0][0] + intrinsic_mat[0][2], 
                            pt2d[:,1] * intrinsic_mat[1][1] + intrinsic_mat[1][2]), axis=1)
    else:
        print('{} is unknown camera model'.format(camera_model))

    return pt2d_distort

def get_lidar2global(infos):
    lidar2ego = np.eye(4, dtype=np.float32)
    lidar2ego[:3, :3] = Quaternion(infos['lidar2ego_rotation']).rotation_matrix
    lidar2ego[:3, 3] = infos['lidar2ego_translation']
    ego2global = np.eye(4, dtype=np.float32)
    ego2global[:3, :3] = Quaternion(infos['ego2global_rotation']).rotation_matrix
    ego2global[:3, 3] = infos['ego2global_translation']
    return ego2global @ lidar2ego

def drawline(img,pt1,pt2,color,thickness=1,style='dotted',gap=20): 
    dist =((pt1[0]-pt2[0])**2+(pt1[1]-pt2[1])**2)**.5 
    pts= [] 
    for i in np.arange(0,dist,gap): 
        r=i/dist 
        x=int((pt1[0]*(1-r)+pt2[0]*r)+.5) 
        y=int((pt1[1]*(1-r)+pt2[1]*r)+.5) 
        p = (x,y) 
        pts.append(p) 
 
    if style=='dotted': 
        for i in range(0,len(pts),2): 
            cv2.line(img,pts[i],pts[i+1],color, thickness) 
    else: 
        s=pts[0] 
        e=pts[0] 
        i=0 
        for p in pts: 
            s=e 
            e=p 
            if i%2==1: 
                cv2.line(img,s,e,color,thickness) 
            i+=1

def meshgrid(interval, scale, canvas, show_range):#meter
    # canvas_coord = convert_to_img_coord(canvas)
    range_x = show_range[0]
    range_y = show_range[1]
    # interval_img = (interval + range_x/2.0) * scale
    # range_x = canvas.shape[1]
    # x = np.arange((-range_x+interval)/2, (range_x+interval)/2, interval)
    # y = np.arange((-range_y+interval)/2, (range_y+interval)/2, interval)
    x = np.arange(-range_x, range_x+interval, interval,dtype=np.float64)
    y = np.arange(-range_y, range_y+interval, interval,dtype=np.float64)
    # x += interval
    # y += interval
    xx1, yy1 = np.meshgrid(x, y)  # 转换成二维的矩阵坐标
    # convert to image coor
    coord_grid = np.stack([xx1, yy1], axis=-1) #(H,W,2)
    coord_img = convert_to_img_coord(coord_grid, show_range, scale,use_inverse=False).astype(np.int32)
    for i in range(coord_img.shape[0]):
        start_coord = coord_img[i][0]-1
        end_coord = coord_img[i][-1]-1
        cv2.line(canvas, start_coord, end_coord, color=(255,255,255), thickness=1)
        # drawline(canvas, start_coord, end_coord, color=(255,255,255), thickness=1, gap=25)
    for j in range(coord_img.shape[1]):
        start_coord = coord_img[0][j]-1
        end_coord = coord_img[-1][j]-1
        cv2.line(canvas, start_coord, end_coord, color=(255,255,255), thickness=1)
        # drawline(canvas, start_coord, end_coord, color=(255,255,255), thickness=1, gap=25)
    # cv2.imwrite('test_canvas.jpg', canvas)
    return canvas

def draw_scale_meter(interval, scale, canvas, show_range, draw_self_car=True):#meter
    range_x = show_range[0]
    range_y = show_range[1]
    x = np.arange(-range_x, range_x+interval, interval,dtype=np.float64)
    y = np.arange(-range_y, range_y+interval, interval,dtype=np.float64)
    xx1, yy1 = np.meshgrid(x, y)  # 转换成二维的矩阵坐标
    # convert to image coor
    coord_grid = np.stack([xx1, yy1], axis=-1) #(H,W,2)
    coord_img = convert_to_img_coord(coord_grid, show_range, scale,use_inverse=False).astype(np.int32)
    # draw line
    fontcolor=(255,255,255)
    fontscale=0.5   
    fontthickness=2
    for j in range(0,coord_img.shape[1]):
        coord = coord_img[1][j]
        coord_txt = '{}'.format(int(-range_x + j* interval))
        cv2.putText(canvas, coord_txt, coord, cv2.FONT_HERSHEY_SIMPLEX, fontscale, fontcolor, thickness=fontthickness)
    cv2.line(canvas, coord_img[1][0], coord_img[1][-1], color=(255,255,255), thickness=3)
    for i in range(0,coord_img.shape[0]):
        coord = coord_img[i][-2]
        coord_txt = '{}'.format(int(-range_y + i* interval))
        cv2.putText(canvas, coord_txt, coord, cv2.FONT_HERSHEY_SIMPLEX, fontscale, fontcolor, thickness=fontthickness)
    cv2.line(canvas, coord_img[0][-2], coord_img[-1][-2], color=(255,255,255), thickness=3)
    if draw_self_car:
        center_points = np.array([(-1,0), (1,-3.5)])  # (N,2)，(x,y)4980/1980/1450mm
        center_points_img = convert_to_img_coord(center_points, show_range, scale,use_inverse=False).astype(np.int32)
        cv2.rectangle(canvas,center_points_img[0],center_points_img[1],(255,0,0),-1)
        cv2.rectangle(canvas,center_points_img[0],center_points_img[1],(255,255,255),3)

        center_line = np.array([(0,-2.5),(0,-3.5)])
        center_line_img = convert_to_img_coord(center_line, show_range, scale,use_inverse=False).astype(np.int32)
        cv2.line(canvas, center_line_img[0], center_line_img[1], (0,0,255),3)
    # cv2.imwrite('test_canvas.jpg', canvas)
    return canvas

def draw_scale_meter2(interval, canvas, canvas_size, show_range, draw_self_car=True, 
                      draw_mesh=True,car_size=(2,3.5), draw_lane=False):
    #car_size:(w,h)
    x = np.arange(show_range[0], show_range[2]+interval, interval,dtype=np.float64)
    y = np.arange(show_range[1], show_range[3]+interval, interval,dtype=np.float64)
    xx1, yy1 = np.meshgrid(x, y)  # 转换成二维的矩阵坐标
    # convert to image coor
    coord_grid = np.stack([xx1, yy1], axis=-1) #(H,W,2)
    # coord_img = convert_to_img_coord(coord_grid, show_range, scale,use_inverse=False).astype(np.int32)
    coord_img = lidar2img_coord(coord_grid, show_range, canvas_size).astype(np.int32)#(61,61,2)
    # draw line
    fontcolor=(255,255,255)
    fontscale=2  
    fontthickness=2
    # draw scale
    color = (255,255,255)
    # color = (0,0,0)
    for j in range(0,coord_img.shape[1],10):
        coord = coord_img[4][j]
        coord_txt = '{}'.format(int(show_range[0] + j* interval))
        cv2.putText(canvas, coord_txt, coord, cv2.FONT_HERSHEY_SIMPLEX, fontscale, color, thickness=fontthickness)
        cv2.line(canvas, coord_img[-1][j], coord_img[0][j], color=color, thickness=3)
        
    for i in range(0,coord_img.shape[0], 10):
        coord = coord_img[i][-4]
        coord_txt = '{}'.format(int(show_range[1] + i* interval))
        cv2.putText(canvas, coord_txt, coord, cv2.FONT_HERSHEY_SIMPLEX, fontscale, color, thickness=fontthickness)
        cv2.line(canvas, coord_img[i][0], coord_img[i][-1], color=color, thickness=3)    
    # draw mesh
    if draw_mesh:
        for j in range(0,coord_img.shape[1]):
            start_coord = coord_img[0][j]-1
            end_coord = coord_img[-1][j]-1
            cv2.line(canvas, start_coord, end_coord, color=color, thickness=1)
        for i in range(0,coord_img.shape[0]):
            start_coord = coord_img[i][0]-1
            end_coord = coord_img[i][-1]-1
            cv2.line(canvas, start_coord, end_coord, color=color, thickness=1)
    if draw_lane:
        lane_width = 3.1
        first_lane_point = np.array([
            (show_range[0], lane_width/2), (show_range[2], lane_width/2),
            (show_range[0], -lane_width/2), (show_range[2], -lane_width/2)])
        second_lane_point = np.array([
            (show_range[0], lane_width/2+lane_width), (show_range[2], lane_width/2+lane_width),
            (show_range[0], -lane_width/2-lane_width), (show_range[2], -lane_width/2-lane_width)])
        first_lane_img  = lidar2img_coord(first_lane_point, show_range, canvas_size).astype(np.int32)
        second_lane_img  = lidar2img_coord(second_lane_point, show_range, canvas_size).astype(np.int32)
        
        cv2.line(canvas, first_lane_img[0], first_lane_img[1], (0,0,255),3)
        cv2.line(canvas, first_lane_img[2], first_lane_img[3], (0,0,255),3)
        cv2.line(canvas, second_lane_img[0], second_lane_img[1], (0,0,255),3)
        cv2.line(canvas, second_lane_img[2], second_lane_img[3], (0,0,255),3)
        
    if draw_self_car:
        car_box_point = np.array([(car_size[1],car_size[0]/2), (0,-car_size[0]/2)])  # (N,2)，(x,y), 4980/1980/1450mm
        car_box_img = lidar2img_coord(car_box_point, show_range, canvas_size).astype(np.int32)
        # center_points_img = convert_to_img_coord(center_points, show_range, scale,use_inverse=False).astype(np.int32)
        cv2.rectangle(canvas,car_box_img[0],car_box_img[1],(255,0,0),-1)
        cv2.rectangle(canvas,car_box_img[0],car_box_img[1],color,3)

        center_line = np.array([(car_size[1],0),(car_size[1]/2,0)])
        # center_line_img = convert_to_img_coord(center_line, show_range, scale,use_inverse=False).astype(np.int32)
        center_line_img = lidar2img_coord(center_line, show_range, canvas_size).astype(np.int32)
        cv2.line(canvas, center_line_img[0], center_line_img[1], (0,0,255),3)
    # cv2.imwrite('test_canvas.jpg', canvas)
    return canvas

def convert_to_img_coord(position_lidar, show_range, scale, use_inverse=True):
    range_x = show_range[0]
    range_y = show_range[1]
    coord_img = position_lidar.copy()
    if use_inverse:
        coord_img[..., 0] = -position_lidar[..., 1]
        coord_img[..., 1] = -position_lidar[..., 0]
    else:
        coord_img = position_lidar
    #lidar_points[:, :2] = (lidar_points[:, :2] + show_range) / \
                            #   show_range / 2.0 * canva_size
    coord_img[...,0] = (coord_img[...,0] + range_y) * scale[1]
    coord_img[...,1] = (coord_img[...,1] + range_x) * scale[0]
    return coord_img

def show_points_in_bev(reference_points, filename):
    lidar_points = reference_points
    show_range = (50,50)
    canva_size = (1000,1000)
    canvas = np.zeros((int(canva_size[0]), int(canva_size[1]), 3), dtype=np.uint8)
    scale = np.array([canva_size[0] / (2*show_range[0]), canva_size[1] / (2*show_range[1])])
    canvas = draw_scale_meter(10, scale, canvas, show_range)
    canvas = show_lidar_points_in_bev(lidar_points, show_range, canva_size, canvas)
    cv2.imwrite(filename, canvas)

def post_process_coords(
    corner_coords: List, imsize: Tuple[int, int] = (1600, 900)
) -> Union[Tuple[float, float, float, float], None]:
    """Get the intersection of the convex hull of the reprojected bbox corners
    and the image canvas, return None if no intersection.

    Args:
        corner_coords (list[int]): Corner coordinates of reprojected
            bounding box.
        imsize (tuple[int]): Size of the image canvas.

    Return:
        tuple [float]: Intersection of the convex hull of the 2D box
            corners and the image canvas.
    """
    polygon_from_2d_box = MultiPoint(corner_coords).convex_hull
    img_canvas = box(0, 0, imsize[0], imsize[1])

    if polygon_from_2d_box.intersects(img_canvas):
        img_intersection = polygon_from_2d_box.intersection(img_canvas)
        intersection_coords = np.array(
            [coord for coord in img_intersection.exterior.coords])

        min_x = min(intersection_coords[:, 0])
        min_y = min(intersection_coords[:, 1])
        max_x = max(intersection_coords[:, 0])
        max_y = max(intersection_coords[:, 1])

        return min_x, min_y, max_x, max_y
    else:
        return None