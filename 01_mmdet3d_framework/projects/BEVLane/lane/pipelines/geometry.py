import numpy as np

def homography_crop_resize(org_img_size, crop_y, resize_img_size):
    """
        compute the homography matrix transform original image to cropped and resized image
    :param org_img_size: [org_h, org_w]
    :param crop_y:
    :param resize_img_size: [resize_h, resize_w]
    :return:
    """
    # transform original image region to network input region
    ratio_x = resize_img_size[1] / org_img_size[1]
    ratio_y = resize_img_size[0] / (org_img_size[0] - crop_y)
    H_c_r = np.array([[ratio_x, 0, 0],
                    [0, ratio_y, -ratio_y*crop_y],
                    [0, 0, 1]])
    return H_c_r

def homography_lidar2img(K, RT, H_c):
    """
        compute the homography matrix transform Lidar to cropped and resized image
    :param K: intrinsic [N,4,4]
    :param RT: lidar2cam transform [N,4,4]
    :param H_c_r: resize and crop homography matrix transform [4,4]
    :return:
    """
    P = K @ RT 
    if H_c is not None:
        P = H_c @ P
    return P

def resize_new_intrinsic(K, H_c_r):
    """
        compute resized image new
    :param K: intrinsic [N,3,3]
    :param H_c_r: croped and resized matrix [N,3,3]
    :return intrinsic [N,3,3]:
    """
    return H_c_r @ K

