# nuScenes dev-kit.
# Code written by Oscar Beijbom and Varun Bankiti, 2019.

# DETECTION_NAMES = ['car', 'bus', 'truck', 'head', 'construction','ambulance','fireTruck',
#     'smallAlienVehicle','tricycle', 'bicycle', 'bicycleRack', 'motorcycle',
#     'pedestrian','pedestrianRack','cyclist','ridingMotorcycle', 'ridingTricycle',
#     'cone','trafficBarrier', 'roadBarrier', 'other']
# DETECTION_NAMES = ['vehicle_car', 'vehicle_truck', 'vehicle_motorcycle', 'vehicle_bicycleRack', 'vehicle_smallAlienVehicle', 'vehicle_construction',
#     'vehicle_tricycle', 'vehicle_bus', 'vehicle_fireTruck', 'vehicle_ambulance', 'vehicle_head', 'vehicle_bicycle',
#     'human_ridingMotorcycle', 'human_pedestrian', 'human_ridingTricycle', 'human_pedestrianRack', 'human_cyclist',
#     'trafficBarrier_roadBarrier', 'trafficBarrier_trafficBarrier', 'cone_cone', 'other_other']
# DETECTION_NAMES = ['vehicle_car', 'vehicle_truck', 'vehicle_motorcycle', 'vehicle_bicycleRack', 'vehicle_smallAlienVehicle', 'vehicle_construction',
# 'vehicle_tricycle', 'vehicle_bus', 'vehicle_fireTruck', 'vehicle_ambulance', 'vehicle_head', 'vehicle_bicycle',
# 'human_ridingMotorcycle', 'human_pedestrian', 'human_ridingTricycle', 'human_pedestrianRack', 'human_cyclist',
# 'trafficBarrier_roadBarrier', 'trafficBarrier_trafficBarrier', 'cone_cone', 'other_other','trafficsign_stop',
# 'trafficsign_slowyield', 'trafficsign_nopass', 'trafficsign_noentry', 'trafficsign_noturningleft','trafficsign_noturningright',
# 'trafficsign_nogoingstraight', 'trafficsign_noturningaround','trafficsign_noovertaking', 'trafficsign_removenoovertaking', 
# 'trafficsign_noparking', 'trafficsign_nohonking', 'trafficsign_maximumspeedlimit', 'trafficsign_minimumspeedlimit', 'trafficsign_speedlimitlifted']
# DETECTION_NAMES_V3=['vehicle_car','vehicle_van','vehicle_truck','vehicle_minibus','vehicle_trailercar',
#              'vehicle_electricbicycle','vehicle_pickup','vehicle_bus','vehicle_tricycle','vehicle_platformcar',
#              'human_bicyclist','human_pedestrian','human_tricyclist',
#              'trafficbarrier_stoneblock','trafficbarrier_cone', 'trafficbarrier_trafficpile']
# DETECTION_NAMES = ['trafficsign_stop','trafficsign_slowyield', 'trafficsign_nopass', 'trafficsign_noentry', 'trafficsign_noturningleft','trafficsign_noturningright',
#     'trafficsign_nogoingstraight', 'trafficsign_noturningaround','trafficsign_noovertaking', 'trafficsign_removenoovertaking', 
#     'trafficsign_noparking', 'trafficsign_nohonking', 'trafficsign_maximumspeedlimit', 'trafficsign_minimumspeedlimit', 'trafficsign_speedlimitlifted']
DETECTION_NAMES = ['vehicle_car', 'vehicle_minibus','vehicle_pickup','vehicle_van',
    'vehicle_tankcar','vehicle_sprinkler','vehicle_cementtanker','vehicle_truck',
    'vehicle_bus','vehicle_trailercar','vehicle_platformcar','vehicle_smallspecialvehicle',
    'vehicle_bigspecialvehicle','vehicle_minicar','vehicle_bicycle','vehicle_bicyclerack',
    'vehicle_electricbicycle','vehicle_electricbicyclerack','vehicle_motorcycle','vehicle_motorcyclerack',
    'vehicle_tricycle','vehicle_handcar','vehicle_fasttwocar','vehicle_slowtwocar',
    'vehcile_ambulance', 'vehicle_policecar', 'vehicle_construction', 
    'vehicledoor_door', 'vehicledoor_hood', 'vehicledoor_trunk',
    'human_pedestrian','human_cyclist','human_ebicyclist', 'human_motorcyclist',
    'human_tricyclist','human_fastbicyclist','human_slowbicyclist','human_bicyclist']


PRETTY_DETECTION_NAMES = {'car': 'Car',
                          'truck': 'Truck',
                          'bus': 'Bus',
                          'trailer': 'Trailer',
                          'construction_vehicle': 'Constr. Veh.',
                          'pedestrian': 'Pedestrian',
                          'motorcycle': 'Motorcycle',
                          'bicycle': 'Bicycle',
                          'traffic_cone': 'Traffic Cone',
                          'barrier': 'Barrier'}

DETECTION_COLORS = {'car': 'C0',
                    'truck': 'C1',
                    'bus': 'C2',
                    'trailer': 'C3',
                    'construction_vehicle': 'C4',
                    'pedestrian': 'C5',
                    'motorcycle': 'C6',
                    'bicycle': 'C7',
                    'traffic_cone': 'C8',
                    'barrier': 'C9'}

ATTRIBUTE_NAMES = ['pedestrian.moving', 'pedestrian.sitting_lying_down', 'pedestrian.standing', 'cycle.with_rider',
                   'cycle.without_rider', 'vehicle.moving', 'vehicle.parked', 'vehicle.stopped']

PRETTY_ATTRIBUTE_NAMES = {'pedestrian.moving': 'Ped. Moving',
                          'pedestrian.sitting_lying_down': 'Ped. Sitting',
                          'pedestrian.standing': 'Ped. Standing',
                          'cycle.with_rider': 'Cycle w/ Rider',
                          'cycle.without_rider': 'Cycle w/o Rider',
                          'vehicle.moving': 'Veh. Moving',
                          'vehicle.parked': 'Veh. Parked',
                          'vehicle.stopped': 'Veh. Stopped'}

TP_METRICS = ['trans_err', 'scale_err', 'orient_err', 'vel_err', 'attr_err']

PRETTY_TP_METRICS = {'trans_err': 'Trans.', 'scale_err': 'Scale', 'orient_err': 'Orient.', 'vel_err': 'Vel.',
                     'attr_err': 'Attr.'}

TP_METRICS_UNITS = {'trans_err': 'm',
                    'scale_err': '1-IOU',
                    'orient_err': 'rad.',
                    'vel_err': 'm/s',
                    'attr_err': '1-acc.'}
