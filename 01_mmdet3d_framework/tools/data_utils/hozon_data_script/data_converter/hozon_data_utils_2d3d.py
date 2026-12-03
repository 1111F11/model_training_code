
from pathlib import Path
import json
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion
import argparse
import numpy as np
from distutils.util import strtobool
import mmcv
from glob import glob
class HozonData2d3d:
    """
    class BaiduData: dataset class

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """
    
    CLASSES = ( 'vehicle_car', #
                'vehicle_truck',
                'vehicle_bus',
                'vehicle_bicycle',
                'vehicle_bicycleRack',#自行车集
                'vehicle_motorcycle',#摩托车
                'vehicle_tricycle',#三轮车
                'vehicle_ambulance', #救护车
                'vehicle_construction', #工程车
                'vehicle_fireTruck',
                'vehicle_head',
                'vehicle_smallAlienVehicle',
                'human_pedestrian',#行人
                'human_pedestrianRack',#行人
                'human_cyclist',#骑自行车的人
                'human_ridingMotorcycle',#骑摩托车的人
                'human_ridingTricycle',#骑三轮车的人
                'cone_cone',#交通锥桶
                'trafficBarrier_trafficBarrier',#路障
                'trafficBarrier_roadBarrier',#自动升降柱
                'other_other') # 其他 

    mapping_id_EP40 = {
        'camera-71': 'front_narrow',
        'camera-73': 'front_wide',
        'camera-75': 'back_left',
        'camera-76': 'front_left',
        'camera-77': 'back_right',
        'camera-78': 'front_right',
        'camera-83': 'back',
    }

    mapping_id_MiniEye = {
        'camera-71': 'front_lf',
        'camera-73': 'front',
        'camera-75': 'left_front',
        'camera-76': 'left_rear',
        'camera-77': 'right_front',
        'camera-78': 'right_rear',
        'camera-83': 'rear',
    }

    mapping_id_MiniEye_EP40 = {
        'front_lf': 'front_narrow',
        'front': 'front_wide',
        'left_front': 'back_left',
        'left_rear': 'front_left',
        'right_front': 'back_right',
        'right_rear': 'front_right',
        'rear': 'back'
    }

    NameMapping = {
        'vehicle_car': 'car',
        'vehicle_bus': 'bus',
        'vehicle_truck': 'truck', 
        'vehicle_head': 'head', 
        'vehicle_construction': 'construction',
        'vehicle_ambulance': 'ambulance',
        'vehicle_fireTruck': 'fireTruck',
        'vehicle_smallAlienVehicle': 'smallAlienVehicle',
        'vehicle_tricycle': 'tricycle',
        'vehicle_bicycle': 'bicycle',
        'vehicle_bicycleRack': 'bicycleRack',
        'vehicle_motorcycle': 'motorcycle',
        'human_pedestrian': 'pedestrian',
        'human_pedestrianRack': 'pedestrianRack', #人群
        'human_cyclist': 'cyclist',
        'human_ridingMotorcycle': 'ridingMotorcycle',
        'human_ridingTricycle': 'ridingTricycle',
        'cone_cone': 'cone',
        'trafficBarrier_trafficBarrier': 'trafficBarrier',
        'trafficBarrier_roadBarrier': 'roadBarrier',
        'other_other': 'other',
    }

    CategoryMapping={
        'vehicle_car': 0, 
        'vehicle_bus': 1, 
        'vehicle_truck': 2, 
        'vehicle_head': 3, 
        'vehicle_construction': 4, 
        'vehicle_ambulance': 5, 
        'vehicle_fireTruck': 6, 
        'vehicle_smallAlienVehicle': 7, 
        'vehicle_tricycle': 8, 
        'vehicle_bicycle': 9, 
        'vehicle_bicycleRack': 10,
        'vehicle_motorcycle': 11, 
        'human_pedestrian': 12, 
        'human_pedestrianRack': 13, 
        'human_cyclist': 14, 
        'human_ridingMotorcycle': 15, 
        'human_ridingTricycle': 16, 
        'cone_cone': 17, 
        'trafficBarrier_trafficBarrier': 18, 
        'trafficBarrier_roadBarrier': 19,
        'other_other': 20
    }

    def inverse_dict(self, orig_dict):
        inverse_dict={}
        for key1, value1 in orig_dict.items():
            inverse_dict[value1] = key1
        
    # def init_category_counter(self):
    #     category_counter = dict()
    #     for key in enumerate(self.CategoryMapping.keys()):
    #         category_counter[key[1].split('_')[1]] = 0
    #     return category_counter

    def init_category_counter(self):
        category_counter = dict()
        # for key in enumerate(self.CategoryMapping.keys()):
        for key in self.CLASSES:
            category_counter[key] = 0
        return category_counter

    def is_occlude(self, global_id_occlusion, label, thres):
        occlude_list = global_id_occlusion[label['globalID']]
        is_occluded = (occlude_list[0]>thres)
        for occlude in occlude_list[1:]:
            is_occluded = is_occluded and (occlude>thres)
        return is_occluded

    def calc_occlusion(self, projection, mode):
        global_id_occlusion = {}
       
        for proj in projection:
            camera_name = proj['camera_name']
            if camera_name not in self.cam_sort_id:
                continue
            global_id = proj['globalID']
            if mode in proj['user_property']:
                occlusion = proj['user_property'][mode]
                if global_id not in global_id_occlusion:
                    global_id_occlusion[global_id] = [int(occlusion)]
                else:
                    global_id_occlusion[global_id].append(int(occlusion))
            else:
                if global_id not in global_id_occlusion:
                    global_id_occlusion[global_id] = [0]
                else:
                    global_id_occlusion[global_id].append(0)
        return global_id_occlusion

    def calc_box2d(self, projection):
        global_id_box2d = {}
        box_dict = {}
        for proj in projection:
            camera_name = proj['camera_name']
            if camera_name not in self.cam_sort_id:
                continue
            global_id = proj['globalID']
            if len(proj['points']) < 2:
                continue
            box_2d = np.array([float(proj['points'][0]['x']), float(proj['points'][0]['y']), 
            float(proj['points'][1]['x'])-float(proj['points'][0]['x']), float(proj['points'][1]['y'])-float(proj['points'][0]['y'])])
            # box_dict = box_dict.update({camera_name:box_2d})
            box_dict = {camera_name:box_2d}
            if global_id not in global_id_box2d:
                global_id_box2d[global_id] = box_dict
            else:
                global_id_box2d[global_id].update(box_dict)
            # global_id_box2d[global_id].update(box_dict)
        return global_id_box2d
        
    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None):
        self.is_test = is_test
        if not is_test and anno_folder_seq is None:
            anno_folder_seqs = list(Path(root_path, 'anno', date_folder).iterdir())
            for anno_folder_seq_ in anno_folder_seqs:
                for anno_file in sorted(anno_folder_seq_.iterdir()):
                    anno_folder_seq.append(anno_file)
        elif is_test:
            anno_folder_seq = []
        if nviews == 7:
            self.cam_sort_id = ['front_wide', 'front_narrow', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
            # self.obtain_suffix = ['bev']
            self.obtain_suffix = 'resize'
            self.image_shape = (1920,1080)
        elif nviews == 6:
            self.cam_sort_id = ['front_wide', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
            self.obtain_suffix = 'resize'
            self.image_shape = (1920,1080)
        elif nviews == 2:
            self.cam_sort_id = ['front_wide', 'front_narrow']
            self.obtain_suffix = 'org'
            self.image_shape = (3840,2160)
        elif nviews == 1:
            self.cam_sort_id = ['front_wide']
            self.obtain_suffix = 'org'
            self.image_shape = (3840,2160)

        if intrinsic_scale is None:
            self.intrinsic_scale = (1,1,0,0) # scale_x, scale_y, crop_x, crop_y
        else:
            self.intrinsic_scale = intrinsic_scale
        self.image_folder = Path(root_path, data_folder, date_folder)
        self.date_folder = Path(date_folder).stem
        # self.params = Path(root_path, 'params')
        self.param_type = param_type
        self.params = Path(root_path, 'params', param_type, param_name)
        # self.params = Path(root_path, 'params_new')
        self.boxes_list = []
        self.boxes_list_2d = []
        self.annotations = []
        self.image_path_list = []
        self.folder_names = []
        self.lidar_path = []
        self.id_mapping = self.cam_sort_id
        self.crop_size = (1080,1920)
        self.start_coord = (959, 360) #(x,y)
        self.resize_scale = (0.5,0.5)
        self.occluded_thres = 3 # 3 represent more than 70% is terrible
        self.match_thres = 1
        self.far_thres = (50,50) #(x,y)
        self.size_thres = (0.5,0.5,0.5) #(x,y)
        self.category_counter = self.init_category_counter()
        self.boxes_2d_num = 0
        self.boxes_3d_num = 0
        if is_test:
            for folder_name in sorted(list(self.image_folder.iterdir())):
                self.folder_names.append(folder_name.stem)
        else:
            for anno_file in anno_folder_seq:
                # foldername = anno_folder.stem + '/'+'8890_rs_fusion_lidar_' + anno_file.stem
                foldername = anno_file.stem
                if filter_folder is not None and foldername in filter_folder:
                    continue
            
                boxes_one_frame = []
                annotations_one_frame = []
                boxes_one_frame_2d = {}
                # print('anno_file', anno_file)
                with open(str(anno_file),'r') as obj:
                    anno = json.load(obj)
                    # print(anno_file)
                    # labels = anno['extra'][0]['label']['3D']
                    # projection_labels = anno['extra'][0]['projection']['3D']
                    if len(anno['extra']) == 0:
                        continue
                    labels = anno['extra']['label']['3D']
                    projection_labels = anno['extra']['projection']['3D']
                    global_id_occlusion = self.calc_occlusion(projection_labels, 'occlusion')
                    global_id_match = self.calc_occlusion(projection_labels, 'match')
                    global_id_box2d = self.calc_box2d(projection_labels)
                    self.boxes_2d_num += len(projection_labels)
                    
                    for label in labels:
                        # filter invisible box
                        if label['globalID'] not in global_id_occlusion.keys():
                            continue

                        if 'occlude' in filter_mode and self.is_occlude(global_id_occlusion, label, self.occluded_thres):
                            # print('======= filter => occlusion is very terrible')
                            continue

                        if 'match' in filter_mode and self.is_occlude(global_id_match, label, self.match_thres):
                            print('======= filter => match is very terrible')
                            continue

                        center = [float(label['position']['x']),float(label['position']['y']),float(label['position']['z'])] # x,y,z
                        rotation_euler = label['rotation'] # length, width, height
                        category = label['type']
                        if category not in self.CLASSES:
                            continue
                        # # print(category)
                        # if category =='truck' or category == 'head':
                        #     category = 'vehicle_truck'
                        # category_name = category.split('_')[1]
                        category_name = category
                        if 'phi' in rotation_euler:
                            rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['phi']))
                        elif 'yaw' in rotation_euler:
                            rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['yaw']))
                        # rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['psi']))
                        # print(rotation.yaw_pitch_roll[0])
                        globalID = label['globalID']
                        size_origin = [float(i) for i in label['size'] ]# length, width, height
                        size = [size_origin[1], size_origin[0], size_origin[2]] # width, length, height.
                        if 'farx' in filter_mode and abs(center[0]) > self.far_thres[0]:
                            print(' ======= filter => box x too far ', center[0])
                            continue
                        if 'fary' in filter_mode and abs(center[1]) > self.far_thres[1]:
                            print(' ======= filter => box y too far ', center[0])
                            continue

                        if 'small' in filter_mode and (size[0] < self.size_thres[0] and size[1] < self.size_thres[1] and size[2] < self.size_thres[2]):
                            print(' ======= filter => box size too small ')
                            continue

                        box = Box(center, size, rotation, name=category_name, token=globalID)
                        boxes_one_frame.append(box)
                        self.boxes_3d_num += 1
                        num_lidar_pts = label['pointNum']
                        annotations_one_frame.append(dict(num_lidar_pts=num_lidar_pts))
                        if category_name in self.category_counter:
                            self.category_counter[category_name]=self.category_counter[category_name]+1 
                        else:
                            print('========= no support================',category, anno_file)
                        

                        # Add 2d
                        if globalID not in global_id_box2d:
                            continue
                        box2d_dict = global_id_box2d[globalID]
                        for camera_name, box2d in box2d_dict.items():
                            if camera_name not in boxes_one_frame_2d:
                                boxes_one_frame_2d[camera_name] = [box2d]
                            else:
                                boxes_one_frame_2d[camera_name].append(box2d)
                        # if category not in self.NameMapping:
                        #     print('========= no support================',category, anno_file)
                    seq_name = str(anno_file).rsplit('/',2)[1]
                    self.folder_names.append(f'{seq_name}/{foldername}')
                    self.boxes_list.append(boxes_one_frame)
                    self.boxes_list_2d.append(boxes_one_frame_2d)
                    self.annotations.append(annotations_one_frame)
        print('box 3d nums: ', self.boxes_3d_num)
        self.image_token_list =[]
        self.image_id_list=[]
        self.info_tokens=[]
        # self.cam_sort_type = [self.id_mapping[cam_id] for cam_id in self.cam_sort_id]
        self.cam_sort_type = self.cam_sort_id
        image_id = 0
        for foldername in  mmcv.track_iter_progress(self.folder_names):
            # print('foldername',foldername)
            # print(self.date_folder, foldername)
            info_token = '{}/{}'.format(self.date_folder, foldername)
            self.info_tokens.append(info_token)
            frame_list = Path(self.image_folder,foldername)
            # print('frame_list: ', frame_list)
            image_token_dict = dict()
            image_id_dict = dict()
            cam_path_dict=dict()
            pcd_file = glob(f'{str(frame_list)}/*.pcd')
            self.lidar_path.append(pcd_file[0])
            for cam_id in self.cam_sort_id:
                for cam_fram in list(frame_list.iterdir()):
                    if cam_fram.suffix == '.pcd':
                        continue
                    else:
                        image_name = cam_fram.stem
                        id = str(image_name).rsplit('_',3)[0]
                        if 'camera' in id:
                            id = self.mapping_id_EP40[id]
                        if id != cam_id:
                            continue
                        if id == 'front_wide' or id == 'front_narrow':
                            if not str(cam_fram).split('.')[-2] == self.obtain_suffix:
                                # print(str(cam_fram))
                                continue
                        cam_path_dict[id] = str(cam_fram)
                        image_token_dict[id] = '{}/{}'.format(self.date_folder, image_name)
                        image_id_dict[id] = image_id
                        image_id += 1
            self.image_path_list.append(cam_path_dict)
            self.image_token_list.append(image_token_dict)
            self.image_id_list.append(image_id_dict)
        
        assert len(self.image_path_list) == len(self.lidar_path)

    def get_params_data(self):
        intrinsics_dict = dict()
        extrinsics_dict = dict()
        cam_dist_dict = dict()
        if self.param_type == 'MiniEye':
            for camera_param in list(self.params.iterdir()):
                if camera_param.suffix !='.json':
                    continue
                with open(str(camera_param),'r') as obj:
                    param = json.load(obj)
                    cam_id = camera_param.stem
                    cam_id = self.mapping_id_MiniEye_EP40[cam_id]
                    intrinsic_mat = np.zeros((3, 3))
                    intrinsic_mat[0, 0] = param["focal_u"]
                    intrinsic_mat[1, 1] = param["focal_v"]
                    intrinsic_mat[0, 2] = param["cu"]
                    intrinsic_mat[1, 2] = param["cv"]
                    intrinsic_mat[2, 2] = 1
                    if cam_id == 'front_wide':
                        intrinsic_mat[0,:] *= self.intrinsic_scale[0] # scale_x
                        intrinsic_mat[1,:] *= self.intrinsic_scale[1] # scale_y
                        intrinsic_mat[0,2] -= self.intrinsic_scale[2] # crop_x
                        intrinsic_mat[1,2] -= self.intrinsic_scale[3] # crop_y
                    if cam_id not in self.cam_sort_id:
                        continue
                    intrinsics_dict[cam_id] = intrinsic_mat

                    translation = param['pos']
                    pitch_yaw_roll = [param['pitch'], param['yaw'],param['roll']]
                    lidar2cam_r, lidar2cam_t = self.convert_euler2matrix(pitch_yaw_roll, translation)
                    # cam2lidar_r, cam2lidar_t = self.coordinate_convert(lidar2cam_r, lidar2cam_t)
                    # TODO! need to convert euler angle to matrix
                    extrinsics=dict(
                        translation=lidar2cam_t,
                        rotation=lidar2cam_r,
                        cam_dist=param['distort_coeffs']
                    ) #cam2ego
                    extrinsics_dict[cam_id] = extrinsics
                    
        elif self.param_type == 'SensorCalibration':
             for camera_name in self.cam_sort_id:
                camera_name_extrinsic = 'top_center_lidar-to-' + camera_name + '-extrinsic'
                camera_name_intrinsic = camera_name + '-intrinsic'
                with open(Path(self.params, camera_name_extrinsic+'.json')) as f:
                    json_dict_extrinsic = json.load(f)
                with open(Path(self.params, camera_name_intrinsic+'.json')) as f:
                    json_dict_intrinsic = json.load(f)
                
                extrinsic_mat = np.array(json_dict_extrinsic[camera_name_extrinsic]['param']['sensor_calib']['data'])
                lidar2cam_t = extrinsic_mat[:3,3]
                lidar2cam_r = extrinsic_mat[:3,:3]

                extrinsics=dict(
                        translation=lidar2cam_t,
                        rotation=lidar2cam_r
                ) #cam2ego
                extrinsics_dict[camera_name] = extrinsics

                intrinsic_mat = np.array(json_dict_intrinsic[camera_name_intrinsic]['param']['cam_K']['data'])
                cam_dist = np.array(json_dict_intrinsic[camera_name_intrinsic]['param']['cam_dist']['data'])
                cam_dist_dict[camera_name] = cam_dist
                if (camera_name == 'front_wide' or camera_name == 'front_narrow'):
                    intrinsic_mat[0,:] *= self.intrinsic_scale[0] # scale_x
                    intrinsic_mat[1,:] *= self.intrinsic_scale[1] # scale_y
                    intrinsic_mat[0,2] -= self.intrinsic_scale[2] # crop_x
                    intrinsic_mat[1,2] -= self.intrinsic_scale[3] # crop_y
                intrinsics_dict[camera_name] = intrinsic_mat

        param_data = dict(
            intrinsics=intrinsics_dict,
            extrinsics=extrinsics_dict,
            cam_dist=cam_dist_dict
        )
        # for key in extrinsics_dict:
        #     print(key, extrinsics_dict[key])
        return param_data
    
    def get_sort_lidar2cam_img(self):
        """get_sort_lidar2cam_img.
         Returns:
            dict: list of lidar2img[4x4], lidar2cam[4x4], intrinsics[4x4]
        """
        param_data = self.get_params_data()
        lidar2img_rts = []
        lidar2cam_rts = []
        cam_intrinsics = []
        for cam_type in self.cam_sort_type:
            # obtain lidar to image transformation matrix
            intrinsic = param_data['intrinsics'][cam_type]
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = param_data['extrinsics'][cam_type]['rotation']
            lidar2cam_rt[:3, 3] = param_data['extrinsics'][cam_type]['translation'].T
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            lidar2img_rt = (viewpad @ lidar2cam_rt) # change
            lidar2img_rts.append(lidar2img_rt)
            cam_intrinsics.append(viewpad)
            lidar2cam_rts.append(lidar2cam_rt)
        return lidar2img_rts, lidar2cam_rts, cam_intrinsics

    
    def coordinate_convert(self, lidar2cam_r, lidar2cam_t):
        cam2lidar_r = np.linalg.inv(lidar2cam_r)
        cam2lidar_t = lidar2cam_t @ cam2lidar_r.T
        return cam2lidar_r.T, -cam2lidar_t

    def convert_euler2matrix(self, pitch_yaw_roll, pos):
        '''
        Convert euler to matrix and trans, get cam2ego
        Args:
        
        '''
        su = np.sin(pitch_yaw_roll[2] * np.pi / 180)
        cu = np.cos(pitch_yaw_roll[2] * np.pi / 180)

        sv = np.sin(pitch_yaw_roll[0] * np.pi / 180)
        cv = np.cos(pitch_yaw_roll[0] * np.pi / 180)

        sw = np.sin(pitch_yaw_roll[1] * np.pi / 180)
        cw = np.cos(pitch_yaw_roll[1] * np.pi / 180)
        vcsgnd2img = [cv * cw, su * sv * cw -cu * sw, su * sw + cu * sv * cw, cv * sw, \
            cu * cw + su * sv *sw, cu * sv * sw -su * cw, -sv, su * cv, cu * cv]
        self.trans = np.array(vcsgnd2img).reshape(3, 3).T
        R_yxz = np.zeros((3,3))
        R_yxz[0][1] = -1
        R_yxz[1][2] = -1
        R_yxz[2][0] = 1
        self.trans = R_yxz.dot(self.trans)
        self.tvec = np.zeros((3, 1))
        self.tvec[:3, 0] = pos[0:3]
        self.tvec = -1 * self.trans.dot(self.tvec)
        return self.trans, self.tvec.squeeze()

    def get_lidar_path(self, index):
        if len(self.lidar_path) == 0:
            return None
        return self.lidar_path[index]

    def get_image_path(self, index, cam_type):
        # if 'front_right' not in self.image_path_list[index]:
            # print(self.image_path_list[index])
        return self.image_path_list[index][cam_type]
    
    def get_image_token(self, index, cam_type):
        return self.image_token_list[index][cam_type]

    def get_image_id(self, index, cam_type):
        return self.image_token_list[index][cam_type]
        
    def get_sort_image_paths(self, index):
        return [self.image_path_list[index][cam_type] for cam_type in self.cam_sort_type]

    
    def get_timestamp(self, index):
        # return float(self.folder_names[index])
        filename = self.folder_names[index].split('/')[-1]
        filename_s = filename.split('_')[0]
        filename_ns = filename.split('_')[1]
        timestamp_ms = float(filename_s) * (10**3) + float(filename_ns) * (10**-6)
        return timestamp_ms
    # def euler2quaternion(euler):
    #     r = R.from_euler('xyz', euler, degrees=True)
    #     quaternion = r.as_quat()
    #     return quaternion

    def get_frame_number(self):
        if self.is_test:
            return len(self.folder_names)
        else:
            return len(self.boxes_list)

    def get_boxes(self, index):
        return self.boxes_list[index]
    
    def get_boxes_2d(self, index):
        return self.boxes_list_2d[index]

    def get_annotations(self, index):
        return self.annotations[index]

    def static_2d_boxes_num(self):
        total_nums = 0
        for i in range(self.get_frame_number()):
            total_nums += len(self.boxes_list[i])
        print('static total box: ', total_nums)

def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('root_path', help='train config file path')
    parser.add_argument('date_folder', help='the dir to save logs and models')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    root_path = './data/hozon_dataset'
    date_folder = '2022_0809_87_person_wheeler'
    filter_mode='occlude_farx_fary_small'
    # filter_mode= 'None'
    data = HozonData(root_path, date_folder, filter_folder=None, is_test=False, filter_mode=filter_mode, 
    param_type='SensorCalibration',
    param_name='2022_0809_87_person_wheeler',
    data_folder='data')
    # print(data.get_category_counter())
    # param_data = data.get_params_data()
    # for i in range(len(data.image_path_list)):
    # #     boxes = data.get_boxes(i)
    # #     # print(boxes)
    #     image_path = data.get_sort_image_paths(i)
    #     print(image_path)