from pathlib import Path
import json
import numpy as np
import os

mapping_id_EP40 = {
    'camera-71': 'front_narrow',
    'camera-73': 'front_wide',
    'camera-75': 'back_left',
    'camera-76': 'front_left',
    'camera-77': 'back_right',
    'camera-78': 'front_right',
    'camera-83': 'back',
}

mapping_id_mini_eye = {
    'camera-71': 'front_lf',
    'camera-73': 'front',
    'camera-75': 'left_front',
    'camera-76': 'left_rear',
    'camera-77': 'right_front',
    'camera-78': 'right_rear',
    'camera-83': 'rear',
}

def get_extrinsic_matrix(pos, pitch_yaw_roll):
    r_yxz1 = np.zeros((4, 4))
    r_yxz1[0][1] = -1
    r_yxz1[1][2] = -1
    r_yxz1[2][0] = 1
    r_yxz1[3][3] = 1
    su = np.sin(pitch_yaw_roll[2] * np.pi / 180)
    cu = np.cos(pitch_yaw_roll[2] * np.pi / 180)

    sv = np.sin(pitch_yaw_roll[0] * np.pi / 180)
    cv = np.cos(pitch_yaw_roll[0] * np.pi / 180)

    sw = np.sin(pitch_yaw_roll[1] * np.pi / 180)
    cw = np.cos(pitch_yaw_roll[1] * np.pi / 180)
    vcsgnd2img = [cv * cw, su * sv * cw -cu * sw, su * sw + cu * sv * cw, \
        cv * sw, cu * cw + su * sv *sw, cu * sv * sw -su * cw, \
        -sv, su * cv, cu * cv]
    trans = np.array(vcsgnd2img).reshape(3, 3).T
    tvec = np.zeros((3, 1))
    tvec[:3, 0] = -1 * np.array(pos[0:3])

    trans = r_yxz1[:3, :3].dot(trans)
    tvec = trans[:3, :3].dot(tvec)

    extrinsic_mat = np.vstack(
        (np.hstack((trans, tvec)),
        np.array([[0, 0, 0, 1]]))
    )
    return extrinsic_mat

def json_convert_to_SensorCalibration(root_dir, sensor_name,minieye_name,extrinsic_file_name,intrinsic_file_name):
    with open(os.path.join(root_dir, minieye_name + '.json'), 'r') as f:
        data = json.load(f)
        data = eval(data[0]['value']['string'])
        extrinsic_mat = get_extrinsic_matrix(data["pos"], [data["pitch"], data["yaw"], data["roll"]])
        extrinsic_mat = extrinsic_mat.tolist()
        obj_data_intrinsic = {intrinsic_file_name:dict()}
        obj_data_extrinsic = {extrinsic_file_name:dict()}
        if 'front_wide' in sensor_name:
            project_type = 1
        else:
            project_type = 3
        obj_data_intrinsic[intrinsic_file_name]=dict(
            sensor_name=sensor_name,
            target_sensor_name=sensor_name,
            device_type="camera",
            param_type="intrinsic",
            param=dict(
                img_dist_w=data['image_width'],
                img_dist_h=data['image_height'],
                cam_K=dict(
                    rows=3,
                    cols=3,
                    type=project_type,
                    continuous=True,
                    data=list([
                        [data['focal_u'],0,data['cu']],
                        [0,data['focal_v'],data['cv']],
                        [0,0,1]])),
                cam_dist=dict(
                    rows=1,
                    cols=len(data['distort_coeffs']),
                    type=project_type,
                    continuous=True,
                    data=[data['distort_coeffs']]
                ))
            )
    
        obj_data_extrinsic[extrinsic_file_name]= dict(
            sensor_name='top_center_lidar',
            target_sensor_name=sensor_name,
            device_type="relational",
            param_type="extrinsic",
            param=dict(
                time_lag=0,
                sensor_calib=dict(
                    rows=4,
                    cols=4,
                    type=project_type,
                    continuous=True,
                    data=extrinsic_mat)
                )
            )
        return obj_data_intrinsic, obj_data_extrinsic

if __name__ == '__main__':
    param_name='LUZAJAHC0NA066850'
    src_dir = 'data/test_data/ep41_orion/params/MiniEye/' + param_name
    dst_dir = 'data/test_data/ep41_orion/params/SensorCalibration/' + param_name
    Path(dst_dir).mkdir(parents=True, exist_ok=True)
    sensor_names = ["front_narrow", "front_wide", "front_left", "back_left", "front_right", "back_right", "back"]
    mapping_id_mini_eye_reverse = dict()
    mapping_id_EP40_reverse = dict()
    minieye_dict = dict()
        
    for key, value in mapping_id_EP40.items():
        mapping_id_EP40_reverse[value] = key
        
    for sensor in sensor_names:
        minieye_dict[sensor] = mapping_id_mini_eye[mapping_id_EP40_reverse[sensor]] # dst->minieye
    
    
    for sensor_name in sensor_names:
        extrinsic_file_name = 'top_center_lidar-to-' + sensor_name + '-extrinsic'
        intrinsic_file_name = sensor_name + '-intrinsic'
        obj_data_intrinsic, obj_data_extrinsic = json_convert_to_SensorCalibration(src_dir, sensor_name, minieye_dict[sensor_name],extrinsic_file_name,intrinsic_file_name)
        
        with open(os.path.join(dst_dir, extrinsic_file_name+'.json'), 'w') as f:
            json.dump(obj_data_extrinsic, f)
        with open(os.path.join(dst_dir, intrinsic_file_name+'.json'), 'w') as f:
            json.dump(obj_data_intrinsic, f)