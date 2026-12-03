from .nuscenes_map_dataset import CustomNuScenesLocalMapDataset
from mmdet3d.registry import DATASETS
import torch
from .semantic.rasterize import preprocess_map
from .semantic.utils import label_onehot_encoding
from nuscenes.eval.common.utils import quaternion_yaw, Quaternion
import numpy as np
from mmengine.structures import InstanceData
from mmcv.transforms.formatting import to_tensor
from mmengine.structures import BaseDataElement, InstanceData, PixelData
from mmseg.structures import SegDataSample
@DATASETS.register_module()
class NuScenesSemanticDataset(CustomNuScenesLocalMapDataset):
    def __init__(self,
                 map_ann_file=None, 
                 bev_size=(200, 200), 
                 pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                 overlap_test=False, 
                 fixed_ptsnum_per_line=-1,
                 eval_use_same_gt_sample_num_flag=False,
                 padding_value=-10000,
                 map_classes=None,
                 noise='None',
                 noise_std=0,
                 is_vis_on_test=True,
                 thickness =1,
                 angle_class = 36,
                 *args, 
                 **kwargs):
        super().__init__(map_ann_file, 
                 bev_size, pc_range,overlap_test, 
                 fixed_ptsnum_per_line,eval_use_same_gt_sample_num_flag,
                 padding_value,map_classes,noise,noise_std,
                 is_vis_on_test,*args, **kwargs)
        self.canvas_size = self.bev_size
        self.thickness = thickness
        self.angle_class = angle_class

    def get_semantic_map(self, vectors, labels):
        # vectors = self.get_vectors(rec)
        # convert to sample lines
        vectors = [self.vector_map.sample_pts_from_line(vector) for vector in vectors]
        # filter out -1
        filtered_vectors = []
        assert len(vectors) == len(labels)
        for i in range(len(vectors)):
            filtered_vectors.append({
                'pts': vectors[i][0],
                'pts_num': vectors[i][1],
                'type': labels[i]
            })
        instance_masks, forward_masks, backward_masks = preprocess_map(
            filtered_vectors, self.patch_size, self.canvas_size, len(self.MAPCLASSES), self.thickness, self.angle_class)
        semantic_masks = instance_masks != 0
        semantic_masks = torch.cat(
            [(~torch.any(semantic_masks, axis=0)).unsqueeze(0), semantic_masks])
        instance_masks = instance_masks.sum(0)
        forward_oh_masks = label_onehot_encoding(
            forward_masks, self.angle_class+1)
        backward_oh_masks = label_onehot_encoding(
            backward_masks, self.angle_class+1)
        direction_masks = forward_oh_masks + backward_oh_masks
        direction_masks = direction_masks / direction_masks.sum(0)
        return (semantic_masks, instance_masks, forward_masks, backward_masks, direction_masks)
    
    def vectormap_pipeline(self, example, input_dict):
        '''
        `example` type: <class 'dict'>
            keys: 'img_metas', 'gt_bboxes_3d', 'gt_labels_3d', 'img';
                  all keys type is 'DataContainer';
                  'img_metas' cpu_only=True, type is dict, others are false;
                  'gt_labels_3d' shape torch.size([num_samples]), stack=False,
                                padding_value=0, cpu_only=False
                  'gt_bboxes_3d': stack=False, cpu_only=True
        '''
        if len(example['data_samples'].gt_instances_3d)==0:
            return None
        lidar2ego = np.array(input_dict['lidar_points']['lidar2ego'])
        ego2global = np.array(input_dict['ego2global'])
        lidar2global = ego2global @ lidar2ego

        lidar2global_translation = list(lidar2global[:3,3])
        lidar2global_rotation = list(Quaternion(matrix=lidar2global, rtol=1e-05, atol=1e-04).q)

        location = input_dict['map_location']
        anns_results, anns_results_raw = self.vector_map.gen_vectorized_samples(location, lidar2global_translation, lidar2global_rotation)
        if anns_results is None:
            return None
        '''
        anns_results, type: dict
            'gt_vecs_pts_loc': list[num_vecs], vec with num_points*2 coordinates
            'gt_vecs_pts_num': list[num_vecs], vec with num_points
            'gt_vecs_label': list[num_vecs], vec with cls index
        '''
        gt_vecs_label = anns_results['gt_vecs_label']
        gt_vecs_pts_loc = anns_results['gt_vecs_pts_loc']
        gt_instances_lane = InstanceData()
        gt_instances_lane.det_labels = to_tensor(np.array(gt_vecs_label))
        gt_instances_lane.bboxes = gt_vecs_pts_loc
        example['data_samples'].gt_instances_lane = gt_instances_lane
        #--------------- get senmantic data ------------------#
        
        
        semamtic_anns = self.get_semantic_map(anns_results_raw['raw_vectors'], gt_vecs_label)
        gt_semantic_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[0]))
        gt_instance_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[1].unsqueeze(0)))
        gt_forward_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[2].unsqueeze(0)))
        gt_backward_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[3].unsqueeze(0)))
        gt_direction_seg = SegDataSample(gt_sem_seg=PixelData(data=semamtic_anns[4]))
        # example['data_samples'].gt_seg_lane = (gt_sem_seg,gt_instance_seg,gt_direction_seg,
        #                                         gt_forward_seg,gt_backward_seg)
        example['data_samples'].gt_semantic_seg = gt_semantic_seg
        example['data_samples'].gt_instance_seg = gt_instance_seg
        example['data_samples'].gt_direction_seg = gt_direction_seg

        ####### debug for segment visualize #############
        '''
        from copy import deepcopy

        def redundant_filter(mask, kernel=25):
            M, N = mask.shape
            for i in range(M):
                for j in range(N):
                    if mask[i, j] != 0:
                        var = deepcopy(mask[i, j])
                        local_mask = mask[
                                    max(0, i - kernel // 2):min(M, i + kernel // 2 + 1),
                                    max(0, j - kernel // 2):min(N, j + kernel // 2 + 1)]
                        local_mask[local_mask == mask[i, j]] = 0
                        mask[i, j] = var
            return mask

        from PIL import Image
        import os
        import shutil
        from pathlib import Path
        base_path = 'visual/visual_seg'
        name = example['data_samples'].img_path[0].rsplit('/',1)[-1].split('.')[0]
        Path(base_path,name).mkdir(parents=True, exist_ok=True)
        semantic_path = os.path.join(base_path,name, "SEMANTIC.png")
        instance_path = os.path.join(base_path,name,"INSTANCE.png")
        direction_path = os.path.join(base_path,name,"DIRECTION.png")

        semantic_mask = semamtic_anns[0].cpu().numpy()
        semantic_mask = semantic_mask.astype('uint8') * 255
        semantic_mask = np.moveaxis(semantic_mask, 0, -1)
        for filename in example['data_samples'].img_path:
            shutil.copy(filename, os.path.join(base_path,name))
        Image.fromarray(semantic_mask[...,1:4]).save(semantic_path)
        
        # color_map = np.random.randint(0, 256, (256, 3))
        # color_map[0] = np.array([0, 0, 0])

        # instance_mask = semamtic_anns[1].cpu().numpy()
        # instance_mask = instance_mask.sum(0).astype('uint8')
        # instance_color_mask = color_map[instance_mask].astype('uint8')
        # Image.fromarray(instance_color_mask).save(instance_path)
        # import matplotlib.pyplot as plt
        # fig = plt.figure(figsize=(4, 2))
        # ax = fig.add_axes([0, 0, 1, 1])
        # ax.axis('off')
        # plt.xlim(0, 400)
        # plt.ylim(400, 0)
        # R = 1
        # arr_width = 1
        # forward_mask = semamtic_anns[2].cpu().numpy()
        # forward_mask = redundant_filter(forward_mask)
        # coords = np.where(forward_mask != 0)
        # coords = np.stack([coords[1], coords[0]], -1)
        # for coord in coords:
        #     x = coord[0]
        #     y = coord[1]
        #     angle = np.deg2rad((forward_mask[y, x] - 1) * 10)
        #     dx = R * np.cos(angle)
        #     dy = R * np.sin(angle)
        #     plt.arrow(x=x+2, y=y+2, dx=dx, dy=dy, width=arr_width, head_width=3 * arr_width, head_length=5 * arr_width, facecolor=(1, 0, 0, 0.5))

        # backward_mask = semamtic_anns[3].cpu().numpy()
        # backward_mask = redundant_filter(backward_mask)
        # coords = np.where(backward_mask != 0)
        # coords = np.stack([coords[1], coords[0]], -1)
        # for coord in coords:
        #     x = coord[0]
        #     y = coord[1]
        #     angle = np.deg2rad((backward_mask[y, x] - 1) * 10)
        #     dx = R * np.cos(angle)
        #     dy = R * np.sin(angle)
        #     plt.arrow(x=x-2, y=y-2, dx=dx, dy=dy, width=arr_width, head_width=3 * arr_width, head_length=5 * arr_width, facecolor=(0, 0, 1, 0.5))

        # plt.savefig(direction_path)
        '''
        ###################################
        return example
