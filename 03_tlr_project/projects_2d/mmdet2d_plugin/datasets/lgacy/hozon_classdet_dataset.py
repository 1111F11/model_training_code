# Copyright (c) HozonAuto. All rights reserved.
import numpy as np
import mmcv
import torch
# import pyquaternion
from os import path as osp
from mmdet.datasets import DATASETS
# from mmdet.datasets.coco import CocoDataset
from .hozon_privacy_dataset import HozonMonoPrivacyDataset

@DATASETS.register_module()
class HozonMonoClassDetDataset(HozonMonoPrivacyDataset):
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
        'vehicle_tanker': 12, 
        'vehicle_sprinkler': 13,
        'vehicle_cementTanker': 14,
        'vehicle_minicar':15, 
        'human_pedestrian': 16, 
        'human_pedestrianRack': 17, 
        'human_cyclist': 18, 
        'human_ridingMotorcycle': 19, 
        'human_ridingTricycle': 20, 
        'cone_cone': 21, 
        'trafficBarrier_roadBarrier': 22,
        'trafficBarrier_tollBar':  23,
        'trafficBarrier_waterHorse': 24,
        'trafficsign_tranfficsign': 25,
        'trafficlight_trafficlight': 26,
        'other_other': 27
    }
    PALETTE = [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
               (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70),
               (0, 0, 192), (250, 170, 30), (100, 170, 30), (220, 220, 0),
               (175, 116, 175), (250, 0, 30), (165, 42, 42), (255, 77, 255),
               (0, 226, 252), (182, 182, 255), (0, 82, 0), (120, 166, 157),
               (110, 76, 0), (174, 57, 255), (199, 100, 0), (72, 0, 118),
               (255, 179, 240), (0, 125, 92), (209, 0, 151), (188, 208, 182)]
    # CLASSES = [key.split('_')[1] for key,value in CategoryMapping.items()]
    CLASSES = [key for key,value in CategoryMapping.items()]
    # print(CLASSES)
    # PALETTE = [(220, 20, 60), (119, 11, 32)]
    # PALETTE = (220, 20, 60)