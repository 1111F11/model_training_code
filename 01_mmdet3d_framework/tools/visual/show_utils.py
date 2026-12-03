import cv2
import math
import numpy as np
import copy
import torch


#####=========bev fusion ========
def init_bev(x_offset=250, y_offset = 250, scale=10, bev_size=500, dis_interval=5, thickness=2): 
    image_bev = np.zeros((bev_size[0], bev_size[1], 3), np.uint8)
    for i in range(1, 20):                 
        cv2.circle(image_bev, (x_offset, y_offset), int(scale * i * dis_interval), (255, 255, 255), thickness)
    return  image_bev


def rotate_point(x, y, center_x, center_y, theta):
    x = x - center_x
    y = y - center_y
    nx = int(center_x + x * math.cos(theta) - y * math.sin(theta))
    ny = int(center_y + x * math.sin(theta) + y * math.cos(theta))
    return nx, ny

def  draw_bev_rect(image, rect, box_color, dir_color,thickness=2):
    center_x = rect[0]
    center_y = rect[1]
    w = rect[2]
    h = rect[3]
    theta = rect[4]
    x1 = center_x - 0.5 * w 
    x2 = center_x + 0.5 * w 
    y1 = center_y - 0.5 * h 
    y2 = center_y + 0.5 * h 

    point_list = []
    point_list.append(rotate_point(x1, y1, center_x, center_y, theta))
    point_list.append(rotate_point(x1, y2, center_x, center_y, theta))
    point_list.append(rotate_point(x2, y2, center_x, center_y, theta))
    point_list.append(rotate_point(x2, y1, center_x, center_y, theta))

    # red = (0, 0, 200)

    cv2.line(image, point_list[0], point_list[1], box_color, thickness)
    cv2.line(image, point_list[1], point_list[2], box_color, thickness)
    cv2.line(image, point_list[2], point_list[3], box_color, thickness)
    cv2.line(image, point_list[3], point_list[0], dir_color, thickness)
    


def draw_bev(image_bev, bev_boxs, box_color,dir_color, class_bboxes_gt=None, point_cloud_range=[0,0],scale=10):
    # x3d, z3d, l3d, w3d, ry3d
    if class_bboxes_gt is not None:
        mask = (class_bboxes_gt != -1)
        bev_boxs_choose = bev_boxs[mask]
    else:
        bev_boxs_choose = bev_boxs
    
    bev_boxs_choose_ = []
    for bev_box in bev_boxs_choose:
        # if (bev_box[0] > point_cloud_range[0]) and  (bev_box[0] < point_cloud_range[3]) and \
        #     bev_box[1] > point_cloud_range[1] and bev_box[1] < point_cloud_range[4]:
        bev_boxs_choose_.append(bev_box)

    pc_min = [point_cloud_range[0], point_cloud_range[1]] # x,y
    half_grid_width = (point_cloud_range[3] - point_cloud_range[0])/2
    half_grid_height = (point_cloud_range[4] - point_cloud_range[1])/2
    bev_box_number = len(bev_boxs_choose_)  # bev_boxs  XYWHR
    for index in range(bev_box_number):
        bev_rect = [0, 0, 0, 0, 0] # => (x,y,w,h,theta)
        bev_rect[0] = int((-bev_boxs_choose_[index][1]+ half_grid_width) * scale) # y->-x
        bev_rect[1] = int((- bev_boxs_choose_[index][0] + half_grid_height) * scale)   # x->-y
        bev_rect[2] = int(bev_boxs_choose_[index][3] * scale)
        bev_rect[3] = int(bev_boxs_choose_[index][2] * scale)
        bev_rect[4] = float(-bev_boxs_choose_[index][4])                        # # (0，0) on ing ---> (255, 255) on bev
        draw_bev_rect(image_bev, bev_rect, box_color,dir_color)
        
           
def plot_rect3d_on_img(img,
                       num_rects,
                       rect_corners,
                       color=(0, 255, 0),
                       thickness=1,
                       pred_scores=None,
                       pred_labels=None,
                       is_gt=False):
    """Plot the boundary lines of 3D rectangular on 2D images.

    Args:
        img (numpy.array): The numpy array of image.
        num_rects (int): Number of 3D rectangulars.
        rect_corners (numpy.array): Coordinates of the corners of 3D
            rectangulars. Should be in the shape of [num_rect, 8, 2].
        color (tuple[int], optional): The color to draw bboxes.
            Default: (0, 255, 0).
        thickness (int, optional): The thickness of bboxes. Default: 1.
    """
    line_indices = ((0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (3, 2), (3, 7),
                    (4, 5), (4, 7), (2, 6), (5, 6), (6, 7))
    for i in range(num_rects):
        if pred_labels is not None and pred_labels[i] == -1:
            continue
        corners = rect_corners[i].astype(np.int)
        for start, end in line_indices:
            if start < corners.shape[0] and end < corners.shape[0]:
                cv2.line(img, (corners[start, 0], corners[start, 1]),
                        (corners[end, 0], corners[end, 1]), color, thickness,
                        cv2.LINE_AA)
        if pred_scores is not None and is_gt == False:
            cv2.putText(img, '{:.2f}'.format(pred_scores[i]), (int((corners[1, 0]+ corners[2, 0])/2), corners[1, 1]),
                    cv2.FONT_HERSHEY_SIMPLEX,1.0,(0, 0, 255),thickness=5)
        if pred_labels is not None and is_gt == False:
            cv2.putText(img, str(pred_labels[i]), (int((corners[1, 0]+ corners[2, 0])/2), corners[1, 1]+50),
                    cv2.FONT_HERSHEY_SIMPLEX,1.0,(255, 0, 0),thickness=2)

    return img.astype(np.uint8)

def draw_lidar_bbox3d_on_img(bboxes3d,
                             raw_img,
                             lidar2img_rt,
                             img_metas,
                             color=(0, 255, 0),
                             thickness=1,
                             lidar2cam=None,
                             start_coord=(0,0),
                             pred_scores=None,
                             pred_labels=None,
                             is_gt=False):
    """Project the 3D bbox on 2D plane and draw on input image.

    Args:
        bboxes3d (:obj:`LiDARInstance3DBoxes`):
            3d bbox in lidar coordinate system to visualize.
        raw_img (numpy.array): The numpy array of image.
        lidar2img_rt (numpy.array, shape=[4, 4]): The projection matrix
            according to the camera intrinsic parameters.
        img_metas (dict): Useless here.
        color (tuple[int], optional): The color to draw bboxes.
            Default: (0, 255, 0).
        thickness (int, optional): The thickness of bboxes. Default: 1.
    """
    img = raw_img.copy()
    if len(bboxes3d.tensor) == 0:
        return img
    corners_3d = bboxes3d.corners
    # for i in range(corners_3d[0].shape[0]):
    #     print(corners_3d[0][i,:])
    num_bbox = corners_3d.shape[0]
    h, w , c = img.shape
    pts_4d = np.concatenate(
        [corners_3d.reshape(-1, 3),
         np.ones((num_bbox * 8, 1))], axis=-1)
    lidar2img_rt = copy.deepcopy(lidar2img_rt).reshape(4, 4)
    if isinstance(lidar2img_rt, torch.Tensor):
        lidar2img_rt = lidar2img_rt.cpu().numpy()
    # remove back point
    pts_3d = lidar2cam @ pts_4d.T
    mask = pts_3d[2,:] > 0
    if (mask==False).all() == True:
        return img
    pts_2d = lidar2img_rt @ pts_4d.T
    pts_2d = pts_2d.T
    # pts_2d[:, 2] = np.clip(pts_2d[:, 2], a_min=1e-5, a_max=1e5)
    pts_2d[:, 0] /= pts_2d[:, 2]
    pts_2d[:, 1] /= pts_2d[:, 2]
    imgfov_pts_2d = pts_2d[..., :2].reshape(num_bbox, 8, 2)
    mask = mask.reshape(num_bbox,8)
    # print('imgfov_pts_2d', imgfov_pts_2d)
    
    imgfov_pts_2d_chose = []
    pred_labels_choose = []
    pred_scores_choose = []

    if isinstance(pred_scores, np.ndarray):
        for index, (imgfov_pts_2d_meta, pred_score, pred_label) in enumerate(zip(imgfov_pts_2d,pred_scores,pred_labels)):
            if (mask[index,:]==False).any() == True:
                continue
            imgfov_pts_2d_meta[:,0] = imgfov_pts_2d_meta[:,0] - start_coord[0]
            imgfov_pts_2d_meta[:,1] = imgfov_pts_2d_meta[:,1] - start_coord[1]
            imgfov_pts_2d_meta[:,0] = np.clip(imgfov_pts_2d_meta[:,0], 0, w)
            imgfov_pts_2d_meta[:,1] = np.clip(imgfov_pts_2d_meta[:,1], 0, h)
            imgfov_pts_2d_chose.append(imgfov_pts_2d_meta)
            pred_labels_choose.append(pred_label)
            pred_scores_choose.append(pred_score)
    elif pred_scores == None:
        for index, imgfov_pts_2d_meta in enumerate(imgfov_pts_2d):
            if (mask[index,:]==False).any() == True:
                continue
            imgfov_pts_2d_meta[:,0] = imgfov_pts_2d_meta[:,0] - start_coord[0]
            imgfov_pts_2d_meta[:,1] = imgfov_pts_2d_meta[:,1] - start_coord[1]
            imgfov_pts_2d_meta[:,0] = np.clip(imgfov_pts_2d_meta[:,0], 0, w)
            imgfov_pts_2d_meta[:,1] = np.clip(imgfov_pts_2d_meta[:,1], 0, h)
            imgfov_pts_2d_chose.append(imgfov_pts_2d_meta)
        pred_scores_choose = None
        pred_labels_choose = None
    else:
        assert "Not support"
        
    num_bbox = len(imgfov_pts_2d_chose)

    return plot_rect3d_on_img(img, num_bbox, imgfov_pts_2d_chose, color, thickness, pred_scores_choose, pred_labels_choose, is_gt)

                             
def draw_camera_bbox3d_on_img(bboxes3d,
                              raw_img,
                              cam2img,
                              color=(0, 255, 0),
                              thickness=1,
                              lidar2cam=None,
                              start_coord=(0,0),
                              pred_scores=None,
                              pred_labels=None,
                              is_gt=False):
    """Project the 3D bbox on 2D plane and draw on input image.

    Args:
        bboxes3d (:obj:`CameraInstance3DBoxes`, shape=[M, 7]):
            3d bbox in camera coordinate system to visualize.
        raw_img (numpy.array): The numpy array of image.
        cam2img (dict): Camera intrinsic matrix,
            denoted as `K` in depth bbox coordinate system.
        img_metas (dict): Useless here.
        color (tuple[int], optional): The color to draw bboxes.
            Default: (0, 255, 0).
        thickness (int, optional): The thickness of bboxes. Default: 1.
    """
    from mmdet3d.core.bbox import points_cam2img

    img = raw_img.copy()
    cam2img = copy.deepcopy(cam2img)
    corners_3d = bboxes3d.corners
    num_bbox = corners_3d.shape[0]
    points_3d = corners_3d.reshape(-1, 3)
    if not isinstance(cam2img, torch.Tensor):
        cam2img = torch.from_numpy(np.array(cam2img))

    assert (cam2img.shape == torch.Size([3, 3])
            or cam2img.shape == torch.Size([4, 4]))
    cam2img = cam2img.float().cpu()

    # project to 2d to get image coords (uv)
    uv_origin = points_cam2img(points_3d, cam2img)
    uv_origin = (uv_origin - 1).round()
    imgfov_pts_2d = uv_origin[..., :2].reshape(num_bbox, 8, 2).numpy()

    return plot_rect3d_on_img(img, num_bbox, imgfov_pts_2d, color, thickness, pred_scores,pred_labels,is_gt)

def draw_camera_bbox3d_on_img_onebox():
    pass
def viz_model_prds(image_bev,
                    imgs,
                    result_path,
                    result_file_name):
    # big_width = 1920
    # big_height = 1080
    # small_width = int(big_width * 0.327)
    # small_height = int(big_height * 0.49)
    small_height = 480
    small_width = 800

    channel = 3
    
    # show 4*3 subwindow in a window:
    # 1 | 2 | 3
    # 4 | 5 | 6
    # 7 | 8 | 9
    # hold on 1 | 71 | hold on 2
    # 75 | 73 | 77
    # 76 | 83 | 78
    # sub_windows_name = ["hold on 1", "71", "hold on 2", \
    #                     "75", "73", "77", \
    #                     "76", "83", "78"]

    if len(imgs) ==5:
        sub_windows_name = ["2", "3", "4","5"]
        col_pixel_offset = [0, small_width, 2 * small_width]
        ncolums = 3
        id_list = ["0", "1", "2", "3", "4", "5"]
        big_width = 3 * small_width
        big_height = 2 * small_height
    elif len(imgs) == 6:
        sub_windows_name = ["2", "0", "1", \
                            "4", "3", "5"]
        big_width = 3 * small_width
        big_height = 2 * small_height
        col_pixel_offset = [0, small_width, 2 * small_width]
        ncolums = 3
        id_list = ["0", "1", "2", "3", "4", "5"]
    elif len(imgs) == 7:
        sub_windows_name = ["3", "0", "1", "2", \
                            "4", "5", "6"]
        big_width = 4 * small_width
        big_height = 2 * small_height
        col_pixel_offset = [0, small_width, 2 * small_width, 3 * small_width]
        ncolums = 4
        id_list = ["0", "1", "2", "3", "4", "5", "6"]
    offset_xy_map = {}
    inference_dict = {}
    
    
    row_pixel_offset = [0, small_height]

    window_id = 0

    for i in range(0, 2, 1):
        for j in range(0, ncolums, 1):
            if window_id == 7:
                break
            offset_xy_map[sub_windows_name[window_id]] = \
                (col_pixel_offset[j], row_pixel_offset[i])
            window_id += 1

    for imgi, img in enumerate(imgs):
        key = str(imgi)
        # frame_resize = cv2.resize(img, (small_width, small_height), interpolation=cv2.INTER_AREA)
        inference_dict[key] = img

    image_3d = np.zeros((big_height, big_width, channel), np.uint8)
    if len(inference_dict.keys()) < 6:               ### debug
        print("error input, camera input size not equal 7")
    if len(inference_dict.keys())==5:
        
        for key in id_list[0:5]:
            offset_x, offset_y = offset_xy_map[key]
            image_3d[offset_y: offset_y + small_height,
            offset_x: offset_x + small_width, :] = inference_dict[key]   
    else:     
        for key in id_list:
            offset_x, offset_y = offset_xy_map[key]
            image_3d[offset_y: offset_y + small_height,
            offset_x: offset_x + small_width, :] = inference_dict[key]
        
    image_bev = cv2.resize(image_bev, (big_height,big_height))
    image_visual = cv2.hconcat([image_3d, image_bev])
    
    result_filename = result_path + '/' + result_file_name +'.jpg'
    cv2.imwrite(result_filename, image_visual)




def viz_model_prds_nobev(imgs,
                    result_path,
                    result_file_name):
    big_width = 1920
    big_height = 1080
    small_width = int(big_width * 0.327)
    small_height = int(big_height * 0.49)

    channel = 3
    id_list = ["0", "1", "2", "3", "4", "5"]
    # show 3*3 subwindow in a window:
    # 1 | 2 | 3
    # 4 | 5 | 6
    # 7 | 8 | 9
    # hold on 1 | 71 | hold on 2
    # 75 | 73 | 77
    # 76 | 83 | 78
    # sub_windows_name = ["hold on 1", "71", "hold on 2", \
    #                     "75", "73", "77", \
    #                     "76", "83", "78"]

    sub_windows_name = ["2", "0", "1", \
                        "4", "3", "5"]

    offset_xy_map = {}
    inference_dict = {}
    
    col_pixel_offset = [0, int(big_width * 0.005), 2 * int(big_width * 0.005)]
    row_pixel_offset = [0, int(big_height * 0.005), 2 * int(big_height * 0.005)]

    window_id = 0

    for i in range(0, 2, 1):
        for j in range(0, 3, 1):
            offset_xy_map[sub_windows_name[window_id]] = \
                (small_width * j + col_pixel_offset[j], small_height * i + row_pixel_offset[i])
            window_id += 1

    for imgi, img in enumerate(imgs):
        key = str(imgi)
        frame_resize = cv2.resize(img, (small_width, small_height), interpolation=cv2.INTER_AREA)
        inference_dict[key] = frame_resize

    image_3d = np.zeros((big_height, big_width, channel), np.uint8)
    if len(inference_dict.keys()) < 6:               ### debug
        print("error input, camera input size not equal 7")
    for key in id_list:
        offset_x, offset_y = offset_xy_map[key]
        image_3d[offset_y: offset_y + small_height,
        offset_x: offset_x + small_width, :] = inference_dict[key]
        
    
    result_filename = result_path + '/' + result_file_name +'.jpg'
    cv2.imwrite(result_filename, image_3d)
