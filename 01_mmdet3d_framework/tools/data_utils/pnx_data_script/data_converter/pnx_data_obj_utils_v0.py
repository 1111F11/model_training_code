
from pathlib import Path
import json
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion
import argparse
import numpy as np
from distutils.util import strtobool
import mmcv
import open3d as o3d
from glob import glob
from tqdm import tqdm
import open3d as o3d

class PnxData:
    """
    class PnxData: dataset class

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """
    mapping_name_pnx2hz = {
        'cam_0': 'front_wide',
        'cam_1': 'front_narrow',
        'cam_4': 'back',
        'cam_8': 'back_left',
        'cam_9': 'front_left',
        'cam_12': 'back_right',
        'cam_13': 'front_right',
    }

    mapping_name_hz2pnx = {
        'front_wide': 'cam_0',
        'front_narrow': 'cam_1',
        'back': 'cam_4',
        'back_left': 'cam_8',
        'front_left': 'cam_9',
        'back_right': 'cam_12',
        'front_right': 'cam_13',
    }

    mapping_id2pnx_name = {
        '0': 'cam_0',
        '1': 'cam_1',
        '4': 'cam_4',
        '8': 'cam_8',
        '9': 'cam_9',
        '12': 'cam_12',
        '13': 'cam_13',
    }

    mapping_id2hz_name = {
        '0': 'front_wide',
        '1': 'front_narrow',
        '4': 'back',
        '8': 'back_left',
        '9': 'front_left',
        '12': 'back_right',
        '13': 'front_right',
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

    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',pc_range=[-50,-30,-5,150,30,5]):
        self.pc_range = pc_range
        self.is_test = is_test
        if not is_test and anno_folder_seq is None:
            self.anno_folder_seq = []
            anno_folder_seqs = list(Path(root_path, 'anno', date_folder).iterdir())
            for anno_folder_seq_ in anno_folder_seqs:
                for anno_file in sorted(anno_folder_seq_.iterdir()):
                    if 'json' in str(anno_file):
                        self.anno_folder_seq.append(anno_file)
        elif anno_folder_seq is not None:
            self.anno_folder_seq = anno_folder_seq
        elif is_test:
            self.anno_folder_seq = []
        self.nviews = nviews
        self.obtain_suffix = obtain_suffix
        if nviews == 7:
            self.cam_sort_list = ['front_wide', 'front_narrow', 'front_right', 'front_left', 'back', 'back_left', 'back_right']
            self.image_shape = (1920,1080)

        if intrinsic_scale is None:
            self.intrinsic_scale = (1,1,0,0) # scale_x, scale_y, crop_x, crop_y
        else:
            self.intrinsic_scale = intrinsic_scale
        self.image_folder = Path(root_path, data_folder, date_folder)
        self.date_folder = Path(date_folder).stem
        self.root_path = root_path
        self.param_type = param_type
        self.param_dir = Path(root_path, 'params', param_type, param_name)
        self.anno_folder_json = []
        self.anno_folder_json_param = []
        self.boxes_list = []
        self.annotations = []
        self.image_path_list = []
        self.folder_names = []
        self.lidar_path = []
        self.crop_size = (1080,1920)
        self.start_coord = (959, 360) #(x,y)
        self.resize_scale = (0.5,0.5)
        self.occluded_thres = 2 # 2 represent above 50%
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
                if 'json' in str(folder_name):
                    continue
                subfolder = list(folder_name.iterdir())
                if subfolder[0].is_dir():
                    for folder in subfolder:
                        self.folder_names.append(folder.parent.name + '/' + folder.name)
                else:
                    self.folder_names.append(folder_name.name)
        else:
            for anno_file in self.anno_folder_seq:
                if 'json' not in str(anno_file):
                    print(str(anno_file))
                    continue
            
                boxes_one_frame, annotations_one_frame = self.load_anno(anno_file, filter_mode)
                if len(boxes_one_frame) == 0:
                    continue
 
                data_folder = str(anno_file).split('/',4)[-1].replace('.json','')
                self.folder_names.append(data_folder) # only for bevlane 
                self.boxes_list.append(boxes_one_frame)
                self.annotations.append(annotations_one_frame)
                self.anno_folder_json.append(anno_file)
        print('box 3d nums: ', self.boxes_3d_num)
        print('distance_x:', self.distance_statics_x)
        print('distance_y:', self.distance_statics_y)
        print('distance_z:', self.distance_statics_z)
        self.image_token_list =[]
        self.image_id_list=[]
        self.info_tokens=[]
        
        image_id = 0
        folder_names_valid = []
        boxes_list_valid = []
        annotations_valid = []
        for i, foldername in enumerate(tqdm(self.folder_names)):
            frame_list = Path(self.image_folder, foldername)
            # self.use_preprocess = self.is_preprocessed(frame_list)
            image_token_dict = dict()
            image_id_dict = dict()
            cam_path_dict=dict()
            pcd_file_paths = glob(f'{str(frame_list)}/*.pcd')
            bin_file_paths = glob(f'{str(frame_list)}/*.bin')
            
            for cam_sort_name in self.cam_sort_list:
                for file_path in list(frame_list.iterdir()):
                    if file_path.suffix == '.pcd' or file_path.suffix == '.bin':
                        continue
                    
                    image_name = file_path.name
                    came_name = str(image_name).rsplit('_',1)[0]
                    
                    if 'cam' in came_name and came_name in self.mapping_name_pnx2hz:
                        came_name = self.mapping_name_pnx2hz[came_name]
                    else:
                        continue
                
                    if came_name != cam_sort_name:
                        continue

                    if came_name == 'front_wide' or came_name == 'front_narrow':
                        if '.resize' not in str(file_path):
                            img = mmcv.imread(str(file_path))
                            scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')
                            file_path_new =  str(file_path).rsplit('.',1)[0] + '.resize.jpg'
                            mmcv.imwrite(scaled_img, file_path_new)
                            file_path = Path(file_path_new)
                        else:
                            continue

                    else:
                        if '.crop' not in str(file_path):
                            img = mmcv.imread(str(file_path))
                            croped_img = img[456:, :]
                            file_path_new = str(file_path).rsplit('.',1)[0] + '.crop.jpg'
                            mmcv.imwrite(croped_img, file_path_new)
                            file_path_new = Path(file_path_new)
                        else:
                            continue
                    
                    cam_path_dict[came_name] = str(file_path_new)
                    image_token_dict[came_name] = '{}/{}'.format(self.date_folder, image_name)
                    image_id_dict[came_name] = image_id
                    image_id += 1

            if len(cam_path_dict) != self.nviews:
                continue

            if len(pcd_file_paths) >0 :
                for j in range(len(pcd_file_paths)):
                    pcd_file_path = pcd_file_paths[j]   
                    # print(pcd_file_path)

                    point_tensor = o3d.t.io.read_point_cloud(pcd_file_path)
                    point_xyz = point_tensor.point['positions'].numpy()
                    if np.isnan(point_xyz).any():
                        print("--------------err-pcd----err-pcd----err-pcd--------------") 
                        self.lidar_path.append('null')
                        continue
                    
                    # dump bin file
                    point_intensity = point_tensor.point['intensity'].numpy()
                    if (point_intensity.max() > 1):
                        point_intensity = point_intensity / 255.
                    
                    points = np.concatenate((point_xyz, point_intensity), axis=1)
                    points = points.reshape(-1, 4).astype(np.float32)

                    bin_file_path = pcd_file_path.replace('.pcd', '.bin')
                    points.tofile(bin_file_path)
                    self.lidar_path.append(bin_file_path)
                   
            else:
                self.lidar_path.append('null')

            folder_names_valid.append(foldername)
            if not is_test:
                boxes_list_valid.append(self.boxes_list[i])
                annotations_valid.append(self.annotations[i])
                self.anno_folder_json_param.append(self.anno_folder_json[i])

            info_token = '{}-{}'.format(self.date_folder, foldername.replace('/','-'))
            self.info_tokens.append(info_token)
            self.image_path_list.append(cam_path_dict)
            self.image_token_list.append(image_token_dict)
            self.image_id_list.append(image_id_dict)
            
        self.folder_names = folder_names_valid
        if not is_test:
            self.boxes_list = boxes_list_valid
            self.annotations = annotations_valid
            assert len(self.anno_folder_json_param) == len(self.image_path_list)

        assert len(self.image_path_list) == len(self.lidar_path)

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

    def is_occlude(self, global_id_occlusion, globalID, thres):
        occlude_list = global_id_occlusion[globalID]
        is_occluded = (occlude_list[0]>=thres)
        for occlude in occlude_list[1:]:
            is_occluded = is_occluded and (occlude>=thres)
        return is_occluded

    def calc_occlusion(self, projection, mode):
        global_id_occlusion = {}
       
        for proj in projection:
            camera_name = proj['camera_name']
            if camera_name not in self.cam_sort_list:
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
        
    def load_anno(self, anno_file, filter_mode):
        boxes_one_frame = []
        annotations_one_frame = []
        with open(str(anno_file),'r') as obj:
            anno = json.load(obj)
            # print('ann:', str(anno_file))
            if len(anno['BEV_obstacles']['extra']) == 0:
                return boxes_one_frame, annotations_one_frame
             
            #针对华为lidar进行处理
            labels_HW = anno['BEV_obstacles']['extra']['label']['3D_HW']
            globalID_HW=[]
            for label in labels_HW:
                # filter category
                category = label['type']
                in_class, category = self.parse_category(category)
                if category=="truck":
                    truck_length=float(label['size']['length'])
                    if truck_length >=9:
                        category="bigtruck"
                    else:
                        category="middletruck"


                if not in_class:
                    print('not in CLASSES', category)
                    continue
                
                center = [float(label['position']['x']),float(label['position']['y']),float(label['position']['z'])] # x,y,z
                rotation_euler = label['rotation'] 
                self.static_distance(center[0], self.distance_thresh_x, self.distance_statics_x)
                self.static_distance(center[1], self.distance_thresh_y, self.distance_statics_y)
                self.static_distance(center[2], self.distance_thresh_z, self.distance_statics_z)
                
                category_name = category
                if 'phi' in rotation_euler:
                    rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['phi']))
                elif 'yaw' in rotation_euler:
                    rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['yaw']))
                    
                if 'globalID' in label:
                    globalID = label['globalID']
                    
                size_origin = [float(label['size']['length']),float(label['size']['width']),float(label['size']['height'])]# length, width, height
                size = [size_origin[1], size_origin[0], size_origin[2]] # width, length, height.
            
                box = Box(center, size, rotation, name=category_name, token=globalID)
                boxes_one_frame.append(box)
                globalID_HW.append(globalID)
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
            
            #################################################################################################################################
            #针对速腾lidar进行处理，当华为lidar和速腾lidar有相同的globalID时，用华为lidar的；当没有华为lidar时，用速腾lidar并判定其目标图像2d是否严重遮挡，如果严重遮挡也不要
            labels_ST = anno['BEV_obstacles']['extra']['label']['3D_ST']
            if 'projection' in anno['BEV_obstacles']['extra']:
                projection_labels = anno['BEV_obstacles']['extra']['projection']['3D']
                global_id_occlusion = self.calc_occlusion(projection_labels, 'occlusion')
                global_id_match = self.calc_occlusion(projection_labels, 'match')
                self.boxes_2d_num += len(projection_labels)
            else:
                global_id_occlusion = None
                
            for label in labels_ST:
                # filter category
                category = label['type']
                in_class, category = self.parse_category(category)
                if category=="truck":
                    truck_length=float(label['size']['length'])
                    if truck_length >=9:
                        category="bigtruck"
                    else:
                        category="middletruck"

                if not in_class:
                    print('not in CLASSES', category)
                    continue
                if label['globalID'] in globalID_HW:
                    continue
            
                # filter invisible box
                if global_id_occlusion != None and label['globalID'] in global_id_occlusion.keys():
                    global_id  = label['globalID']
                    print(f'globalID {global_id} in the projection {str(anno_file)}')
                    # continue
                
                    if global_id_occlusion!= None and 'occlude' in filter_mode and self.is_occlude(global_id_occlusion, label['globalID'], self.occluded_thres):
                        # print('======= filter => occlusion is very terrible')
                        continue

                    if global_id_occlusion!= None and 'match' in filter_mode and self.is_occlude(global_id_match, label['globalID'], self.match_thres):
                        print('======= filter => match is very terrible')
                        continue
            
                center = [float(label['position']['x']),float(label['position']['y']),float(label['position']['z'])] # x,y,z
                rotation_euler = label['rotation'] 
                self.static_distance(center[0], self.distance_thresh_x, self.distance_statics_x)
                self.static_distance(center[1], self.distance_thresh_y, self.distance_statics_y)
                self.static_distance(center[2], self.distance_thresh_z, self.distance_statics_z)
            
                category_name = category
                if 'phi' in rotation_euler:
                    rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['phi']))
                elif 'yaw' in rotation_euler:
                    rotation = Quaternion(axis=[0,0,1], radians=float(rotation_euler['yaw']))
                    
                if 'globalID' in label:
                    globalID = label['globalID']
                    
                size_origin = [float(label['size']['length']),float(label['size']['width']),float(label['size']['height'])]# length, width, height
                size = [size_origin[1], size_origin[0], size_origin[2]] # width, length, height.
              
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

        return boxes_one_frame, annotations_one_frame

    def is_preprocessed(self, frame_list):
        for cam_fram in list(frame_list.iterdir()):
            if '.resize' in str(cam_fram) or '.crop' in str(cam_fram):
                return True
        return False

    def save_statics_to_file(self, dst_folder):
        Path(dst_folder).mkdir(parents=True, exist_ok=True)
        import matplotlib.pylab as plt
        p1 = plt.bar(list(self.distance_statics_x.keys()),list(self.distance_statics_x.values()), bottom=None)
        plt.savefig(dst_folder + '/static_x.jpg')
        plt.clf() # 清图
        plt.cla() # 清坐标轴
        p2 = plt.bar(list(self.distance_statics_y.keys()),list(self.distance_statics_y.values()), bottom=None)
        plt.savefig(dst_folder + '/static_y.jpg')
        plt.clf() # 清图
        plt.cla() # 清坐标轴
        # plt.xticks(rotation=300)
        
        category_list = []
        for category in list(self.category_counter.keys()):
            # category_list.append(category.split('_',1)[1])
            category_list.append(category)
        p3 = plt.bar(category_list,list(self.category_counter.values()), bottom=None)
        plt.gcf().autofmt_xdate()
        plt.savefig(dst_folder + '/category.jpg')
        plt.clf() # 清图。
        plt.cla() # 清坐标轴。
        with open(dst_folder + '/3d_boxes_num.txt', 'wt') as f:
            f.writelines(f'{self.boxes_3d_num}')

    def get_frame_nums(self):
        if self.is_test:
            return len(self.image_path_list)
        else:
            return len(self.boxes_list)

    def get_params_data(self):
        intrinsics_dict = dict()
        extrinsics_dict = dict()
        cam_dist_dict = dict()

        if self.param_type == 'pnx':
            for param_file_dir in list(self.param_dir.iterdir()):
                camera_id = str(param_file_dir.stem)
                camera_name = self.mapping_id2hz_name[camera_id]
                if camera_name not in self.cam_sort_list:
                    continue

                # load intrinsics
                intrinsics_path = Path(self.param_dir, camera_id, '0.json')
                with open(str(intrinsics_path),'r') as file:
                    intrinsics_param = json.load(file)
                intrinsic_mat = np.array(intrinsics_param['center_camera-intrinsic']['param']['cam_K']['data'])
                if camera_name == 'front_wide' or camera_name == 'front_narrow':
                    intrinsic_mat[0,:] *= 0.5 # scale_x
                    intrinsic_mat[1,:] *= 0.5 # scale_y
                else:
                    intrinsic_mat[0,2] -= 0 # crop_x
                    intrinsic_mat[1,2] -= 456 # crop_y
                intrinsics_dict[camera_name] = intrinsic_mat
                cam_dist_dict[camera_name] = np.array(intrinsics_param['center_camera-intrinsic']['param']['cam_dist']['data'])

                # load extrinsics
                extrinsics_path = Path(self.param_dir, camera_id, 'base_to_camera.json')
                with open(str(extrinsics_path),'r') as file:
                    extrinsics_param = json.load(file)
                extrinsic_mat = np.array(extrinsics_param['top_center_lidar-to-center_camera-extrinsic']['param']['sensor_calib']['data'])
                lidar2cam_t = extrinsic_mat[:3,3]
                lidar2cam_r = extrinsic_mat[:3,:3]

                extrinsics=dict(
                    translation=lidar2cam_t,
                    rotation=lidar2cam_r,
                )
                extrinsics_dict[camera_name] = extrinsics

        param_data = dict(
            intrinsics=intrinsics_dict,
            extrinsics=extrinsics_dict,
            cam_distort=cam_dist_dict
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
    
        return self.image_path_list[index][cam_type]
            
    def get_image_token(self, index, cam_type):

        return self.image_token_list[index][cam_type]

    def get_image_id(self, index, cam_type):
        return self.image_token_list[index][cam_type]
        
    def get_sort_image_paths(self, index):
        return [self.image_path_list[index][cam_type] for cam_type in self.cam_sort_list]

    def get_frame_name(self, index):
        return self.folder_names[index]
    
    def get_timestamp(self, index):
        filename = self.folder_names[index].split('/')[-1]
        timestamp_ms = filename

        return timestamp_ms

    # def euler2quaternion(euler):
    #     r = R.from_euler('xyz', euler, degrees=True)
    #     quaternion = r.as_quat()
    #     return quaternion

    def get_boxes(self, index):
        return self.boxes_list[index]

    def get_annotations(self, index):
        return self.annotations[index]

    def static_2d_boxes_num(self):
        total_nums = 0
        for i in range(self.get_frame_nums()):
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
    data = PnxData(root_path, date_folder, filter_folder=None, is_test=False, filter_mode=filter_mode, 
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
