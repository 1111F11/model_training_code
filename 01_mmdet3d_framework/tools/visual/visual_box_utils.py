
# debug function for visualize
def plot_3dbox_to_img(img, boxes, start_coord):#(8,2)
    if len(boxes) == 0:
        return img
    num_bbox=1
    boxes = np.array(boxes)
    boxes[:,0] = boxes[:,0] - start_coord[0]
    boxes[:,1] = boxes[:,1] - start_coord[1]
    imgfov_pts_2d_chose = [boxes]
    color=(0, 255, 0)
    thickness=1
    pred_scores_choose=None
    pred_labels_choose=None
    is_gt=False
    return plot_rect3d_on_img(img, num_bbox, imgfov_pts_2d_chose, color, thickness, pred_scores_choose, pred_labels_choose, is_gt)

# debug function for visualize
def lidarbox_to_img(cam_info, bboxes3d, image):
    intrinsic =cam_info['cam_intrinsic']
    lidar2cam = np.eye(4)
    lidar2cam[:3, :3] = cam_info['lidar2sensor_rotation']
    lidar2cam[:3, 3] = cam_info['lidar2sensor_translation'].T
    viewpad = np.eye(4)
    viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
    lidar2img_rt = (viewpad @ lidar2cam) # change

    bboxes3d = np.expand_dims(bboxes3d,0)
    lidar_box = LiDARInstance3DBoxes(
            bboxes3d,
            box_dim=bboxes3d.shape[-1],
            origin=(0.5, 0.5, 0.5)).convert_to(Box3DMode.LIDAR)
    # print('cam_info', cam_info, lidar2cam)
    out = draw_lidar_bbox3d_on_img(lidar_box, image,
                             lidar2img_rt,
                             None,
                             color=(0, 255, 0),
                             thickness=1,
                             lidar2cam=lidar2cam,
                             start_coord=(0,0),
                             pred_scores=None,
                             pred_labels=None,
                             is_gt=False)
    return out
