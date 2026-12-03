#!/bin/bash

python tools/demo/bevod_demo_case_occ.py \
       projects/BEVSeg/configs/lidar-cam_hozon_occ_coarse2fine_height_dila_2x_roadside.py \
       /vepfs_for_algorithm_from_nas/nas_occ/huwenbo/dl_framework_mmdetection3d_Orin/work_dirs/lidar-cam_hozon_occ_coarse2fine_height_dila_2x_roadside_0610_awesome/epoch_30.pth \
       --filter_score_thr_file=projects/BEVObj/datasets/score_thres/filter_score_obj_v1_sub.json \
       --root_dir=/vepfs_for_algorithm_from_nas/nas_fsd/lengjing \
       --data_folder=data \
       --start_index=0 \
       --data_txt=/vepfs_for_algorithm_from_nas/nas_fsd/lengjing/data/mcap_all_out/scene_list/city_day.txt