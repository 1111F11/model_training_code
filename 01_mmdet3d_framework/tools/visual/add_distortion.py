def add_distortion(camera_model, point, intrinsic_mat, K):
    #camera_model:只有front_wide是鱼眼模型, point: 点云 (N,3),  intrinsic_mat 内参 (3,3), K 畸变系数 （d,1)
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
        pt2d_distort[:,1] = pt2d[:,1] * radial_ratio + 2 * K[2] * (r2 + 2 * np.power(pt2d[:,1], 2)) + \
                            K[3] * pt2d[:,0] * pt2d[:,1]
        pt2d_distort[:,0] = pt2d_distort[:,0] * intrinsic_mat[0][0] +  intrinsic_mat[0][2]
        pt2d_distort[:,1] = pt2d_distort[:,1] * intrinsic_mat[1][1] +  intrinsic_mat[1][2]
    elif camera_model == 'null':
        # 下面是不加畸变, 可以用于查看畸变参数是否正确
        pt2d_distort = np.stack((pt2d[:,0] * intrinsic_mat[0][0] + intrinsic_mat[0][2], 
                            pt2d[:,1] * intrinsic_mat[1][1] + intrinsic_mat[1][2]), axis=1)
    else:
        print('{} is unknown camera model'.format(camera_model))

    return pt2d_distort