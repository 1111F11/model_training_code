from .vis_bev_lane_new import VisualBevLane
from .utils.renderer import Renderer
import numpy as np
import cv2
class VisualBevSeg(VisualBevLane):
    map_classes = ['normal', 'fishbone', 'stop_lane', 'crosswalk','wait_line', 'left_waiting_zone', 'straight_waiting_zone', 'cross_guide_line']
    map_lane_shape_classes = ['single_solid', 'single_dashed', 'double_solid', 'double_dashed', 'double_left_solid', 'double_right_solid', 'colored_three_line','thick_dashed','point_line','reversible_line', 'other']
    map_lane_color_classes = ['white', 'yellow', 'blue', 'orange', 'red','other']
    map_lane_split_classes = ['normal','merge_diversion', 'split_diversion']

    def __init__(self, config, is_load, cam_sort=None, use_raw_shape=False, dataset_type='nusc') -> None:
        super().__init__(config, is_load, cam_sort, use_raw_shape)
        # if dataset_type=='nusc':
        #     self.cat2id = {
        #         "null": 0,
        #         'divider': 1,
        #         'ped_crossing': 2,
        #         'boundary': 3,
        #     }
        self.dataset_type = dataset_type
        # self.cat2id = self.class_map2id
        self.roi_size = ((self.show_range[0][2] - self.show_range[0][0]), 
                            (self.show_range[0][3] - self.show_range[0][1])) #(60, 30) # bev range, 60m in x-axis, 30m in y-axis
        

    def set_show_range(self):
        self.show_range=[self.show_range]

    def run_seg(self, output_format, pred_segments, gt_segments, task):
        if task == 'senmantic':
            cat2id = {name: i+1 for i, name in enumerate(self.map_classes)}
            cat2id['background'] = 0
            show_type='type'
        elif task == 'senmantic_shape':
            cat2id = {name: i+1 for i, name in enumerate(self.map_lane_shape_classes)}
            cat2id['background'] = 0
            show_type='shape'
        elif task == 'senmantic_split':
            cat2id = {name: i+1 for i, name in enumerate(self.map_lane_split_classes)}
            cat2id['background'] = 0
            show_type='split'

        self.renderer = Renderer(cat2id, self.roi_size, self.dataset_type, show_type=show_type)
        if self.draw_pred:
            pred_bev_img = self.show_result_bev(pred_segments, output_format)
            # pred_bev_img = cv2.resize(pred_bev_img,(0,0), fx=2, fy=2)
        else:
            pred_bev_img = None
        if self.draw_gt:
            gt_bev_img = self.show_result_bev(gt_segments, output_format)
            # gt_bev_img = cv2.resize(gt_bev_img,(0,0), fx=2, fy=2)
        else:
            gt_bev_img = None
        if not self.draw_pred and self.draw_gt:
            show_bev_img = gt_bev_img
        if not self.draw_gt and self.draw_pred:
            show_bev_img = pred_bev_img
        if self.draw_gt and self.draw_pred:
            show_bev_img = np.concatenate((pred_bev_img, gt_bev_img), axis=1)
        return show_bev_img

    def show_result_bev(self, semantic_mask, output_format='raster'):
        '''Visualize prediction result.

        Args:
            idx (int): index of sample.
            submission (dict): prediction results.
            score_thr (float): threshold to filter prediction results.
            out_dir (str): output directory.
        '''

        if output_format == 'raster':
            bev_img = self.renderer.render_bev_from_mask(semantic_mask)
        
        elif output_format == 'vector':
            vectors = {label: [] for label in self.cat2id.values()}
            for i in range(len(results['labels'])):
                score = results['scores'][i]
                label = results['labels'][i]
                v = results['vectors'][i]

                if score > score_thr:
                    vectors[label].append(v)
                
            bev_img = self.renderer.render_bev_from_vectors(vectors)
        return bev_img

        # bev_img = self.renderer.render_camera_views_from_vectors(vectors, imgs, 
        #         cam_extrinsics, cam_intrinsics, 2, out_dir)
