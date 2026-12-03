from mmengine.structures import InstanceData
import torch
from projects.BEVLane.lane.dataset.nuscenes_map_dataset import LiDARInstanceLines
import numpy as np
from shapely import geometry as geo
instance_data = InstanceData()
instance_data.det_labels = torch.LongTensor([3])
instance_data.bboxes = torch.rand((1, 4))
new_lanes = np.zeros((2,50,2))
gt_instance = [geo.LineString(points) for points in new_lanes]
gt_instance = LiDARInstanceLines(gt_instance, 1, 100, False, 20,-1000, patch_size=(50,50))
pass
instance_data.bboxes = gt_instance
pass