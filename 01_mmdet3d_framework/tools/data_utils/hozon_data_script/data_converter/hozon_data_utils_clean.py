
from pathlib import Path
import json
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion
import argparse
import numpy as np
from distutils.util import strtobool
import mmcv
from glob import glob
from tqdm import tqdm
class HozonData:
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


    def inverse_dict(self, orig_dict):
        inverse_dict={}
        for key1, value1 in orig_dict.items():
            inverse_dict[value1] = key1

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

    def static_distance(self, distance, distance_list, distance_statics):
        for i in range(len(distance_list)):
            if i == len(distance_list) -1 and distance > distance_list[i]:
                distance_statics[distance_list[i]] += 1
                continue
            if distance > distance_list[i] and distance < distance_list[i+1]:
                if distance_list[i] not in distance_statics:
                    distance_statics[distance_list[i]] = 1
                else:
                    distance_statics[distance_list[i]] += 1

    def parse_category(self, category):
        if 'speed' in category:
            category = category.rsplit('_',1)[0]
        if category not in self.CLASSES:
            return False, category
        else:
            return True, category

    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',use_preprocess=True):
        self.is_test = is_test
        if not is_test and anno_folder_seq is None:
            anno_folder_seq = []
            anno_folder_seqs = list(Path(root_path, 'anno', date_folder).iterdir())
            for anno_folder_seq_ in anno_folder_seqs:
                for anno_file in sorted(anno_folder_seq_.iterdir()):
                    if 'json' in str(anno_file):
                        anno_folder_seq.append(anno_file)
        elif is_test:
            anno_folder_seq = []
        self.nviews = nviews
        self.obtain_suffix = obtain_suffix
        self.use_preprocess = use_preprocess
        if nviews == 7:
            self.cam_sort_id = ['front_wide', 'front_narrow', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
            self.image_shape = (1920,1080)
        elif nviews == 6:
            self.cam_sort_id = ['front_wide', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
            self.image_shape = (1920,1080)
        elif nviews == 5:
            self.cam_sort_id = ['front_right', 'front_left', 'back', 'back_left', 'back_right']
            self.image_shape = (1920,1080)
        elif nviews == 2:
            self.cam_sort_id = ['front_wide', 'front_narrow']
            self.image_shape = (1920,1080)
        elif nviews == 1:
            self.cam_sort_id = ['front_narrow']
            self.image_shape = (1920,1080)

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
        self.annotations = []
        self.image_path_list = []
        self.folder_names = []
        self.lidar_path = []
        self.id_mapping = self.cam_sort_id
        self.crop_size = (1080,1920)
        self.start_coord = (959, 360) #(x,y)
        self.resize_scale = (0.5,0.5)
        self.occluded_thres = 3 # 3 represent more than 70% is terrible
        self.match_thres = 3
        self.far_thres = (50,50) #(x,y)
        self.size_thres = (0.5,0.5,0.5) #(x,y)
        self.category_counter = self.init_category_counter()
        self.boxes_2d_num = 0
        self.boxes_3d_num = 0
        self.distance_thresh_x = [-50,-30,0,30,50,80,100,120,150]
        self.distance_statics_x = dict()
        self.distance_thresh_y = [-50,-20,-10,0,10,20,50]
        self.distance_statics_y = dict()
        self.distance_thresh_z = [-5,-2,0,2,5,10,20,30,40,50,60]
        self.distance_statics_z = dict()
        for thresh in self.distance_thresh_x:
            self.distance_statics_x[thresh] = 0
        for thresh in self.distance_thresh_y:
            self.distance_statics_y[thresh] = 0
        for thresh in self.distance_thresh_z:
            self.distance_statics_z[thresh] = 0
        if is_test:
            for folder_name in sorted(list(self.image_folder.iterdir())):
                subfolder = list(folder_name.iterdir())
                if subfolder[0].is_dir():
                    for folder in subfolder:
                        self.folder_names.append(folder.parent.name + '/' + folder.name)
                else:
                    self.folder_names.append(folder_name.name)
        else:
            for anno_file in anno_folder_seq:
                # foldername = anno_folder.stem + '/'+'8890_rs_fusion_lidar_' + anno_file.stem
                foldername = anno_file.stem
                if filter_folder is not None and foldername in filter_folder:
                    continue
                if 'json' not in str(anno_file):
                    continue
            
                boxes_one_frame = []
                annotations_one_frame = []
                # print('anno_file', anno_file)
                
                with open(str(anno_file),'r') as obj:
                    anno = json.load(obj)
                    if len(anno['extra']) == 0:
                        continue
                    labels = anno['extra']['label']['3D']
                    if 'projection' in anno['extra']:
                        projection_labels = anno['extra']['projection']['3D']
                        global_id_occlusion = self.calc_occlusion(projection_labels, 'occlusion')
                        global_id_match = self.calc_occlusion(projection_labels, 'match')
                        self.boxes_2d_num += len(projection_labels)
                    else:
                        global_id_occlusion = None

                    for label in labels:
                        # filter category
                        category = label['type']
                        in_class, category = self.parse_category(category)
                        if not in_class:
                            # print('not in CLASSES', category)
                            continue
                        
                        # filter invisible box
                        
                        if global_id_occlusion != None and label['globalID'] not in global_id_occlusion.keys():
                            global_id  = label['globalID']
                            print(f'globalID {global_id} not in the projection {str(anno_file)}')
                            continue

                        if 'occlude' in filter_mode and self.is_occlude(global_id_occlusion, label, self.occluded_thres):
                            # print('======= filter => occlusion is very terrible')
                            continue

                        if 'match' in filter_mode and self.is_occlude(global_id_match, label, self.match_thres):
                            print('======= filter => match is very terrible')
                            continue
                        
                        center = [float(label['position']['x']),float(label['position']['y']),float(label['position']['z'])] # x,y,z
                        rotation_euler = label['rotation'] # length, width, height
                        self.static_distance(center[0], self.distance_thresh_x, self.distance_statics_x)
                        self.static_distance(center[1], self.distance_thresh_y, self.distance_statics_y)
                        self.static_distance(center[2], self.distance_thresh_z, self.distance_statics_z)
                       
                        category_name = category
                        if 'phi' in rotation_euler:
                            rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['phi']))
                        elif 'yaw' in rotation_euler:
                            rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['yaw']))
                        # rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['psi']))
                        # print(rotation.yaw_pitch_roll[0])
                        if 'globalID' in label:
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
                        if 'pointNum' in label:
                            num_lidar_pts = label['pointNum']
                        else:
                            num_lidar_pts = 0
                        annotations_one_frame.append(dict(num_lidar_pts=num_lidar_pts))
                        if category_name in self.category_counter:
                            self.category_counter[category_name]=self.category_counter[category_name]+1 
                        else:
                            print('========= no support================',category, anno_file)
                        
                    seq_name = str(anno_file).rsplit('/',2)[1]
                    self.folder_names.append(f'{seq_name}/{foldername}')
                    self.boxes_list.append(boxes_one_frame)
                    self.annotations.append(annotations_one_frame)
        print('box 3d nums: ', self.boxes_3d_num)
        print('distance_x:', self.distance_statics_x)
        print('distance_y:', self.distance_statics_y)
        print('distance_z:', self.distance_statics_z)
        self.image_token_list =[]
        self.image_id_list=[]
        self.info_tokens=[]
        # self.cam_sort_type = [self.id_mapping[cam_id] for cam_id in self.cam_sort_id]
        self.cam_sort_type = self.cam_sort_id
        image_id = 0
        folder_names_valid = []
        boxes_list_valid = []
        annotations_valid = []
        for i, foldername in enumerate(tqdm(self.folder_names)):
            info_token = '{}/{}'.format(self.date_folder, foldername)
            self.info_tokens.append(info_token)
            frame_list = Path(self.image_folder,foldername)
            image_token_dict = dict()
            image_id_dict = dict()
            cam_path_dict=dict()
            pcd_file = glob(f'{str(frame_list)}/*.pcd')
            
            for cam_id in self.cam_sort_id:
                for cam_fram in list(frame_list.iterdir()):
                    if cam_fram.suffix == '.pcd':
                        continue
                    else:
                        image_name = cam_fram.name
                        
                        items = str(image_name).split('_')
                        if len(items) >=3:
                            # id = str(image_name).split('_')[0]
                            id = str(image_name).rsplit('_',3)[0]
                        else:
                            id = str(image_name).rsplit('_',1)[0]
                        if 'camera' in id:
                            id = self.mapping_id_EP40[id]
                        if id != cam_id:
                            continue
                        if self.use_preprocess:
                            if id == 'front_narrow' and image_name.split('.')[-2] != 'resize':
                                continue
                            if id == 'front_wide' and image_name.split('.')[-2] != 'resize':
                                continue
                        else:
                            if id == 'front_narrow' and image_name.split('.')[-2] == 'resize' and self.use_preprocess:
                                cam_fram = cam_fram
                            elif id == 'front_narrow' and '.org' not in str(cam_fram) and not self.use_preprocess:
                                img = mmcv.imread(str(cam_fram))
                                scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')
                                new_file =  str(cam_fram).rsplit('.',1)[0] + '.resize.jpg'
                                mmcv.imwrite(scaled_img, new_file)
                                cam_fram = Path(new_file)

                            if id == 'front_wide' and image_name.split('.')[-1] == self.obtain_suffix and self.use_preprocess:
                                cam_fram = cam_fram
                            elif id == 'front_wide' and '.org' not in str(cam_fram) and not self.use_preprocess:
                                img = mmcv.imread(str(cam_fram))
                                scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')
                                new_file = str(cam_fram).rsplit('.',1)[0] + '.' +self.obtain_suffix + '.jpg'
                                mmcv.imwrite(scaled_img, new_file)
                                cam_fram = Path(new_file)
                        
                        cam_path_dict[id] = str(cam_fram)
                        image_token_dict[id] = '{}/{}'.format(self.date_folder, image_name)
                        image_id_dict[id] = image_id
                        image_id += 1
            if len(cam_path_dict) != self.nviews:
                continue
            if(len(pcd_file)>0):
                self.lidar_path.append(pcd_file[0])
            else:
                self.lidar_path.append('null')
            
            folder_names_valid.append(foldername)
            if not is_test:
                boxes_list_valid.append(self.boxes_list[i])
                annotations_valid.append(self.annotations[i])
            self.image_path_list.append(cam_path_dict)
            self.image_token_list.append(image_token_dict)
            self.image_id_list.append(image_id_dict)
        self.folder_names = folder_names_valid
        if not is_test:
            self.boxes_list = boxes_list_valid
            self.annotations = annotations_valid

        assert len(self.image_path_list) == len(self.lidar_path)
        

    def get_frame_nums(self):
        return len(self.folder_names)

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
                if camera_name == 'front_wide':
                    intrinsic_mat[0,:] *= self.intrinsic_scale[0] # scale_x
                    intrinsic_mat[1,:] *= self.intrinsic_scale[1] # scale_y
                    intrinsic_mat[0,2] -= self.intrinsic_scale[2] # crop_x
                    intrinsic_mat[1,2] -= self.intrinsic_scale[3] # crop_y
                if camera_name == 'front_narrow':
                    intrinsic_mat[0,:] *= 0.5 # scale_x
                    intrinsic_mat[1,:] *= 0.5 # scale_y
                intrinsics_dict[camera_name] = intrinsic_mat
        elif self.param_type == 'sensetime':
             for camera_name in self.cam_sort_id:
                camera_name_extrinsic = camera_name + '-to-car_center-extrinsic'
                camera_name_intrinsic = camera_name + '-intrinsic'
                json_dict_extrinsic = mmcv.load(str(Path(self.params, camera_name_extrinsic+'.json')))
                json_dict_intrinsic = mmcv.load(str(Path(self.params, camera_name_intrinsic+'.json')))
                
                extrinsic_mat = np.array(json_dict_extrinsic[camera_name_extrinsic]['param']['sensor_calib']['data'])
                cam2lidar_t = extrinsic_mat[:3,3]
                cam2lidar_r = extrinsic_mat[:3,:3]
                lidar2cam_r = np.linalg.inv(cam2lidar_r)
                lidar2cam_t = cam2lidar_t @ lidar2cam_r.T
                extrinsics=dict(
                        translation=lidar2cam_t,
                        rotation=lidar2cam_r
                ) #cam2ego
                extrinsics_dict[camera_name] = extrinsics

                intrinsic_mat = np.array(json_dict_intrinsic[camera_name_intrinsic]['param']['cam_K_new']['data'])
                cam_dist = np.array(json_dict_intrinsic[camera_name_intrinsic]['param']['cam_dist']['data'])
                cam_dist_dict[camera_name] = cam_dist
                intrinsics_dict[camera_name] = intrinsic_mat

        param_data = dict(
            intrinsics=intrinsics_dict,
            extrinsics=extrinsics_dict,
            cam_dist=cam_dist_dict
        )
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
        cam_dists = []
        for cam_type in self.cam_sort_type:
            # obtain lidar to image transformation matrix
            intrinsic = param_data['intrinsics'][cam_type]
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = param_data['extrinsics'][cam_type]['rotation']
            lidar2cam_rt[:3, 3] = param_data['extrinsics'][cam_type]['translation'].T
            cam_dist = param_data['cam_dist'][cam_type]
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            lidar2img_rt = (viewpad @ lidar2cam_rt) # change
            lidar2img_rts.append(lidar2img_rt)
            cam_intrinsics.append(viewpad)
            lidar2cam_rts.append(lidar2cam_rt)
            cam_dists.append(cam_dist)
        return lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists

    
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
        #     print(self.image_path_list[index])
        return self.image_path_list[index][cam_type]
    
    def get_image_token(self, index, cam_type):
        return self.image_token_list[index][cam_type]

    def get_image_id(self, index, cam_type):
        return self.image_token_list[index][cam_type]
        
    def get_sort_image_paths(self, index):
        return [self.image_path_list[index][cam_type] for cam_type in self.cam_sort_type]

    def get_frame_name(self, index):
        return self.folder_names[index]
    
    def get_timestamp(self, index):
        filename = self.folder_names[index].split('/')[-1]
        filename_s = filename.split('_')[-2]
        filename_ns = filename.split('_')[-1]
        timestamp_ms = float(filename_s) * (10**3) + float(filename_ns) * (10**-6)
        # timestamp_ms = float(filename_s) * (10**3)
        return timestamp_ms

    def get_frame_number(self):
        if self.is_test:
            return len(self.folder_names)
        else:
            return len(self.boxes_list)

    def get_boxes(self, index):
        return self.boxes_list[index]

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

def _demo_mm_inputs(img,filename):  # yapf: disable
    """Create a superset of inputs needed to run test or train batches.

    Args:
        input_shape (tuple):
            input batch dimensions

        num_items (List[int]):
            specifies the number of boxes in each batch item

        num_classes (int):
            number of different labels a box might have
    """
    mm_inputs=dict()
    mm_inputs['img_filename'] = filename
    mm_inputs['filename']=filename
    mm_inputs['img'] = [img[..., i] for i in range(img.shape[-1])] # list of (900 x 1600 x 3)
    mm_inputs['img_shape'] = img.shape
    mm_inputs['ori_shape'] = img.shape
    # Set initial values for default meta_keys
    mm_inputs['pad_shape'] = img.shape
    mm_inputs['scale_factor'] = 1.0
    num_channels = 1 if len(img.shape) < 3 else img.shape[2]
    mm_inputs['img_norm_cfg'] = dict(
        mean=np.zeros(num_channels, dtype=np.float32),
        std=np.ones(num_channels, dtype=np.float32),
        to_rgb=False) 

    return mm_inputs

def prepare_data( model, lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists):
    
    # build the data pipeline
    cfg = model.cfg
    box_type_3d, box_mode_3d = get_box_type(cfg.data.test.box_type_3d)
    data = dict(
        cam_intrinsic=cam_intrinsics,
        lidar2img=lidar2img_rts,
        lidar2cam=lidar2cam_rts,
        cam_dist=cam_dists,
        box_type_3d=box_type_3d,
        box_mode_3d=box_mode_3d,
        img_fields=[],
        bbox3d_fields=[],
        pts_mask_fields=[],
        pts_seg_fields=[],
        bbox_fields=[],
        mask_fields=[],
        seg_fields=[])
    return data

def _demo_mm_gt(data, idx):
    boxes = data.get_boxes(idx)
    boxes_token = [b.token for b in boxes]
    annotations = data.get_annotations(idx)
    locs = np.array([b.center for b in boxes]).reshape(-1, 3) #x,y,z
    if len(boxes) == 0:
        dims = np.zeros((0,3))
    else:
        dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)

    rots = np.array([b.orientation.yaw_pitch_roll[0]
                        for b in boxes]).reshape(-1, 1)
    velocity = np.array(
        [(0.0,0.0) for anno in annotations])
    valid_flag = np.array(
        [(anno['num_lidar_pts']) > 0
            for anno in annotations],
        dtype=bool).reshape(-1)
    names = [b.name for b in boxes]
    gt_names_3d = np.array(names)
    #gt_boxes is : (x,y,z, l, w, h)
    gt_boxes = np.concatenate([locs, dims[:, [1, 0, 2]], rots], axis=1)
    assert len(gt_boxes) == len(
        annotations), f'{len(gt_boxes)}, {len(annotations)}'
    gt_labels_3d = []
    for cat in gt_names_3d:
        if cat in data.CLASSES:
            gt_labels_3d.append(data.CLASSES.index(cat))
        else:
            gt_labels_3d.append(-1)
        # assert cat in self.CLASSES
    gt_labels_3d = np.array(gt_labels_3d)
    mm_inputs['gt_bboxes_3d'] = gt_boxes
    mm_inputs['gt_labels_3d'] = gt_labels_3d
    mm_inputs['global_id'] = boxes_token

if __name__ == '__main__':
    root_path = './data/hozon_dataset'
    date_folder = '20220816_87_driving_lidar'
    filter_mode='occlude'
    param_name = '20220816_87_driving_lidar'
    param_type = 'MiniEye'
    nviews = 7
    use_preprocess = False
    hozon_data = HozonData(root_path, date_folder, filter_folder=None, is_test=False, 
                filter_mode=filter_mode, param_type=param_type, param_name=param_name, data_folder='data', 
                intrinsic_scale=(0.5, 0.5, 0, 0), nviews=nviews, anno_folder_seq=None, use_preprocess=use_preprocess)

    for i in range(len(hozon_data.image_path_list)):
        # input camera sort: ['23','27','25', '33','26', '28']
        image_paths = hozon_data.get_sort_image_paths(i)
        imgs = []
        for name in image_paths:
            if name == 'None':
                img = np.zeros((1080,1920,3), np.uint8)
            else:
                img = mmcv.imread(name)
            imgs.append(img)
        imgs = np.stack(imgs, axis=-1)
        # imgs shape is [1080,1920,3,6]
        # filename is list of image name
        filename = image_paths
        # step1: need images and filename
        mm_inputs = _demo_mm_inputs(imgs, filename)
        gt = _demo_mm_gt(hozon_data, i)
        lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists = hozon_data.get_sort_lidar2cam_img()