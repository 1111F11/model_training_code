from tools_pnx.data_utils.pnx_data_script.data_converter.pnx_data_obj_utils_v0 import PnxData
import json
import numpy as np

class PnxDataObj(PnxData):
    """
    class PnxDataObj: 

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """
    
    CLASSES=("smallvehicle",
             "bigtruck",
             "middletruck",
             "minitruck",
             "bigbus",
             "middlebus",
             "minibus",
             "bicycle",
             "emotorbicycle",
             "cyclist",
             "emotorbicyclist",
             "pedestrian",
             "tricyclist",
             "cone",
             "waterhorse",
             "crashbarrels")
    
    class_dict_v0=dict(
        #汽车
        smallvehicle=['vehicle_mini', 'vehicle_courier', 'vehicle_car', 'vehicle_police'],
        bigtruck=['truck trailer'],
        middletruck=['truck normal', 'vehicle_construction', 'vehicle clean', 'vehicle fire', 'vehicle tank'],
        minitruck=['truck light'],
        bigbus=['bus normal'],
        middlebus=[''],
        minibus=['vehicle_van', 'bus_mini', 'vehicle_ambulance'],

        #自行车(无人)
        bicycle=['bicycle'],

        #电动车，摩托车(无人)
        emotorbicycle=[''],

        #骑自行车的人(有人)
        cyclist=['rider'],

        #骑电动车，摩托车的人(有人)
        emotorbicyclist=[''],
  
        #行人
        pedestrian=['pedestrain', 'pedestrian_else'],

        #三轮车
        tricyclist=['tricycle'],

        #锥桶
        cone=['cone', 'warningcolumn'],
        #水马
        waterhorse=['waterhorse'],
        #防撞桶
        crashbarrels=['']
    )

            
    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',pc_range=[-50,-30,-5,150,30,5]):
        self.inverse_dict_v0 = self.get_category_dict_inverse(self.class_dict_v0)
        
        super().__init__(root_path, date_folder, filter_folder, is_test, 
                        filter_mode, param_type, param_name, data_folder, 
                        intrinsic_scale, nviews, anno_folder_seq, obtain_suffix,pc_range)

    def get_category_dict_inverse(self, class_dict):
        inverse_dict=dict()
        for key, values in class_dict.items():
            for value in values:
                inverse_dict[value] = key
        return inverse_dict
    
    def parse_category(self,category):
        if 'speed' in category:
            category = category.rsplit('_',1)[0]
        
        if category in self.inverse_dict_v0:
            category = self.inverse_dict_v0[category]
        elif category in self.CLASSES:
            return True, category
        else:
            # print('category not in inverse_dict_v2 or inverse_dict_v3', category)
            return False, category
        
        return True, category
    
    def get_params_data_each(self, index):
        anno_file = self.anno_folder_json_param[index]
        with open(str(anno_file),'r') as obj:
            anno = json.load(obj)
            intrinsics_dict = dict()
            extrinsics_dict = dict()
            cam_dist_dict = dict()

            for camera_name in self.cam_sort_list:            
                if camera_name == 'front_narrow':
                    continue

                extrinsic_mat = np.array(anno['extrinsic'][self.mapping_name_hz2pnx[camera_name]])
                lidar2cam_t = extrinsic_mat[:3,3]
                lidar2cam_r = extrinsic_mat[:3,:3]
                extrinsics=dict(
                        translation=lidar2cam_t,
                        rotation=lidar2cam_r
                )
                extrinsics_dict[camera_name] = extrinsics
                
                intrinsic_mat = np.array(anno['intrinsic'][self.mapping_name_hz2pnx[camera_name]]['cam_K'])
                if camera_name == 'front_wide' or camera_name == 'front_narrow':
                    intrinsic_mat[0,:] *= 0.5 # scale_x
                    intrinsic_mat[1,:] *= 0.5 # scale_y
                else:
                    intrinsic_mat[0,2] -= 0 # crop_x
                    intrinsic_mat[1,2] -= 456 # crop_y
                intrinsics_dict[camera_name] = intrinsic_mat
                
                cam_distort = np.array(anno['intrinsic'][self.mapping_name_hz2pnx[camera_name]]['cam_dist'])
                cam_dist_dict[camera_name] = cam_distort

            param_data = dict(
                intrinsics=intrinsics_dict,
                extrinsics=extrinsics_dict,
                cam_distort=cam_dist_dict
            )
            return param_data
