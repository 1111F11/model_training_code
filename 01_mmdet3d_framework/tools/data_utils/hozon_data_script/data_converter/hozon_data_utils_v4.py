from tools.data_utils.hozon_data_script.data_converter.hozon_data_utils_v2 import HozonData
class HozonDataV4(HozonData):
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
    CLASSES = ("smallvehicle","bigvehicle","bicyclist","pedestrian","tricyclist","cone", "trafficbarrier")
    # CLASSES = ("smallvehicle","bigvehicle","cone", "bicyclist","pedestrian","tricyclist", "trafficbarrier")
    
    class_dict_v2 = dict(
        smallvehicle=[
            'vehicle_car', 'vehicle_smallAlienVehicle'
        ],
        bigvehicle=[
            'vehicle_truck', 'vehicle_bus', 'vehicle_ambulance', 'vehicle_construction', 'vehicle_fireTruck', 'vehicle_head'
        ],
        pedestrian=[
            'human_pedestrian'
        ],
        bicyclist=[
            'vehicle_bicycle', 'human_ridingMotorcycle','human_cyclist', 'human_ridingMotorcycle','human_ebicyclist'
        ],
        tricyclist=[
            'vehicle_tricycle', 'human_ridingTricycle'
        ],
        cone=[
            'cone_cone'
        ],
        trafficbarrier=[
            'trafficBarrier_trafficBarrier', 'trafficBarrier_roadBarrier'
        ]
    )
    class_dict_v3 = dict(
        smallvehicle=[
            'vehicle_car', 'vehicle_minibus', 'vehicle_pickup', 'vehicle_smallspecialvehicle', 'vehicle_minicar'
        ],
        bigvehicle=[
            'vehicle_van', 'vehicle_tankcar', 'vehicle_sprinkler', 'vehicle_cementtanker', 'vehicle_truck', 'vehicle_bus',
            'vehicle_trailercar', 'vehicle_platformcar', 'vehicle_transporter', 'vehicle_bigspecialvehicle', 'vehicle_ambulance',
            'vehicle_policecar', 'vehicle_construction'
        ],
        pedestrian=[
            'human_pedestrian'
        ],
        bicyclist=[
            'vehicle_bicycle', 'vehicle_electricbicycle','vehicle_motorcycle', 'human_cyclist', 'human_bicyclist', 'human_motorcyclist'
        ],
        tricyclist=[
            'vehicle_tricycle', 'human_tricyclist'
        ],
        cone=[
            'trafficbarrier_cone'
        ],
        trafficbarrier=[
            'trafficbarrier_roadblock', 'trafficbarrier_trafficpile', 'trafficbarrier_waterhorse'
        ]
    )
            
    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',pc_range=[-50,-30,-5,150,30,5]):
        self.inverse_dict_v2 = self.get_category_dict_inverse(self.class_dict_v2)
        self.inverse_dict_v3 = self.get_category_dict_inverse(self.class_dict_v3)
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
        
            
        if category in self.inverse_dict_v2:
            category = self.inverse_dict_v2[category]
        elif category in self.inverse_dict_v3:
            category = self.inverse_dict_v3[category]
        elif category in self.CLASSES:
            return True, category
        else:
            # print('category not in inverse_dict_v2 or inverse_dict_v3', category)
            return False, category
        
        return True, category