from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v2_occ import HozonData
import json
import numpy as np

class HozonDataOcc(HozonData):
    """
    class HozonDataV4: combine V2 and V3 to a new class

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """
    # CLASSES = ( 'smallvehicle', #
    #             'bigvehicle',
    #             'pedestrian',
    #             'bicyclist',
    #             'tricyclist',
    #             'cone',
    #             'trafficbarrier'
    #             ) #忽略
    # CLASSES = ("smallvehicle","bigvehicle","bicyclist","pedestrian","tricyclist","cone", "trafficbarrier")
    # CLASSES = ("smallvehicle","bigvehicle","cone", "bicyclist","pedestrian","tricyclist", "trafficbarrier")
    
    # class_dict_v2 = dict(
    #     smallvehicle=[
    #         'vehicle_car', 'vehicle_smallAlienVehicle'
    #     ],
    #     bigvehicle=[
    #         'vehicle_truck', 'vehicle_bus', 'vehicle_ambulance', 'vehicle_construction', 'vehicle_fireTruck', 'vehicle_head'
    #     ],
    #     pedestrian=[
    #         'human_pedestrian'
    #     ],
    #     bicyclist=[
    #         'vehicle_bicycle', 'human_ridingMotorcycle','human_cyclist', 'human_ridingMotorcycle','human_ebicyclist'
    #     ],
    #     tricyclist=[
    #         'vehicle_tricycle', 'human_ridingTricycle'
    #     ],
    #     cone=[
    #         'cone_cone'
    #     ],
    #     trafficbarrier=[
    #         'trafficBarrier_trafficBarrier', 'trafficBarrier_roadBarrier'
    #     ]
    # )
    # class_dict_v3 = dict(
    #     smallvehicle=[
    #         'vehicle_car', 'vehicle_minibus', 'vehicle_pickup', 'vehicle_smallspecialvehicle', 'vehicle_minicar'
    #     ],
    #     bigvehicle=[
    #         'vehicle_van', 'vehicle_tankcar', 'vehicle_sprinkler', 'vehicle_cementtanker', 'vehicle_truck', 'vehicle_bus',
    #         'vehicle_trailercar', 'vehicle_platformcar', 'vehicle_transporter', 'vehicle_bigspecialvehicle', 'vehicle_ambulance',
    #         'vehicle_policecar', 'vehicle_construction'
    #     ],
    #     pedestrian=[
    #         'human_pedestrian'
    #     ],
    #     bicyclist=[
    #         'vehicle_bicycle', 'vehicle_electricbicycle','vehicle_motorcycle', 'human_cyclist', 'human_bicyclist', 'human_motorcyclist'
    #     ],
    #     tricyclist=[
    #         'vehicle_tricycle', 'human_tricyclist'
    #     ],
    #     cone=[
    #         'trafficbarrier_cone'
    #     ],
    #     trafficbarrier=[
    #         'trafficbarrier_roadblock', 'trafficbarrier_trafficpile', 'trafficbarrier_waterhorse'
    #     ]
    # )
    
    ############CLASSES = ("smallvehicle","bigvehicle","bicyclist","pedestrian","tricyclist","cone", "trafficbarrier")
    # class_dict_v3 = dict(
    #     smallvehicle=[
    #         'vehicle_car', 'vehicle_suv','vehicle_mpv', 'vehicle_minibus', 'vehicle_pickup','vehicle_ambulance','vehicle_policecar','vehicle_smallspecialvehicle','vehicle_minicar'    
    #     ],
    #     bigvehicle=[
    #         'vehicle_middlebus','vehicle_bigbus','vehicle_van','vehicle_tankcar','vehicle_sprinkler', 'vehicle_cementtanker','vehicle_firetruck','vehicle_roadsweeper',
    #         'vehicle_schoolbus','vehicle_trailercar','vehicle_platformcar','vehicle_transporter ','vehicle_bigspecialvehicle',    'vehicle_truck','vehicle_bigtruck',"vehicle_tramcar"
    #     ],

    #     pedestrian=[
    #         'human_pedestrian','human_child'
    #     ],
    #     bicyclist=[
    #         'vehicle_bicycle', 'vehicle_electricbicycle','vehicle_motorcycle', 'human_cyclist', 'human_ebicyclist', 'human_motorcyclist'
    #     ],
    #     tricyclist=[
    #         'vehicle_tricycle', 'human_tricyclist'
    #     ],
    #     cone=[
    #         'trafficbarrier_cone'
    #     ],
    #     trafficbarrier=[
    #         'trafficbarrier_roadblock', 'trafficbarrier_trafficpile', 'trafficbarrier_waterhorse'
    #     ]
    # )

    CLASSES = ("smallvehicle","bigvehicle","bicycle", "bicyclist","pedestrian","tricyclist", "cone", "waterhorse", "crashbarrels")

    class_dict_v3 = dict(
        smallvehicle=[
            'vehicle_car', 'vehicle_suv','vehicle_mpv', 'vehicle_minibus', 'vehicle_pickup','vehicle_ambulance','vehicle_policecar','vehicle_smallspecialvehicle','vehicle_minicar'    
        ],
        bigvehicle=[
            'vehicle_middlebus','vehicle_bigbus','vehicle_van','vehicle_tankcar','vehicle_sprinkler', 'vehicle_cementtanker','vehicle_firetruck','vehicle_roadsweeper',
            'vehicle_schoolbus','vehicle_trailercar','vehicle_platformcar','vehicle_transporter ','vehicle_bigspecialvehicle',    'vehicle_truck','vehicle_bigtruck',"vehicle_tramcar"
        ],

        pedestrian=[
            'human_pedestrian','human_child'
        ],

        bicycle=[
            'vehicle_bicycle', 'vehicle_electricbicycle','vehicle_motorcycle'
        ],

        bicyclist=[
            'human_cyclist', 'human_ebicyclist', 'human_motorcyclist'
        ],

        tricyclist=[
            'vehicle_tricycle', 'human_tricyclist'
        ],

        cone=[
            'trafficbarrier_cone','trafficbarrier_trafficpile'
        ],

        waterhorse=['trafficbarrier_waterhorse','trafficbarrier_cementpier','trafficbarrier_miniwaterhorse'],
        crashbarrels=['trafficbarrier_crashbarrels']
    )
    
            
    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',pc_range=[-50,-30,-5,150,30,5]):
        self.inverse_dict_v3 = self.get_category_dict_inverse(self.class_dict_v3)
        super().__init__(root_path, date_folder, filter_folder, is_test, 
                        filter_mode, param_type, param_name, data_folder, 
                        intrinsic_scale, nviews, anno_folder_seq, obtain_suffix,pc_range)
        self.category_counter_arrow = {}
        self.category_counter_split = {}

    def get_category_dict_inverse(self, class_dict):
        inverse_dict=dict()
        for key, values in class_dict.items():
            for value in values:
                inverse_dict[value] = key
        return inverse_dict

    
    def parse_category(self,category):
        if 'speed' in category:
            category = category.rsplit('_',1)[0]
        
            
        if category in self.inverse_dict_v3:
            category = self.inverse_dict_v3[category]
        elif category in self.CLASSES:
            return True, category
        else:
            # print('category not in inverse_dict_v2 or inverse_dict_v3', category)
            return False, category
        
        return True, category
    
    def get_params_data_each(self, index):
        anno_file = self.anno_folder_seq[index]
        with open(str(anno_file),'r') as obj:
            anno = json.load(obj)
            intrinsics_dict = dict()
            extrinsics_dict = dict()
            cam_dist_dict = dict()
            for camera_name in self.cam_sort_id:
                                    
                extrinsic_mat = np.array(anno['extrinsic'][camera_name])
                lidar2cam_t = extrinsic_mat[:3,3]
                lidar2cam_r = extrinsic_mat[:3,:3]
                extrinsics=dict(
                        translation=lidar2cam_t,
                        rotation=lidar2cam_r
                )
                extrinsics_dict[camera_name] = extrinsics
                
                intrinsic_mat = np.array(anno['intrinsic'][camera_name]['cam_K'])
                if camera_name == 'front_wide':
                    intrinsic_mat[0,:] *= self.intrinsic_scale[0] # scale_x
                    intrinsic_mat[1,:] *= self.intrinsic_scale[1] # scale_y
                    intrinsic_mat[0,2] -= self.intrinsic_scale[2] # crop_x
                    intrinsic_mat[1,2] -= self.intrinsic_scale[3] # crop_y
                if camera_name == 'front_narrow':
                    intrinsic_mat[0,:] *= 0.5 # scale_x
                    intrinsic_mat[1,:] *= 0.5 # scale_y
                intrinsics_dict[camera_name] = intrinsic_mat
                
                cam_distort = np.array(anno['intrinsic'][camera_name]['cam_dist'])
                cam_dist_dict[camera_name] = cam_distort

            param_data = dict(
                intrinsics=intrinsics_dict,
                extrinsics=extrinsics_dict,
                cam_distort=cam_dist_dict
            )
            return param_data