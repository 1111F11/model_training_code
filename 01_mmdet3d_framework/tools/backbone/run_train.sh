#!/bin/bash 

exp=projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_sub_v1/lidar_centerhead_lanehead_occhead_lidar_camera_0119.py

mode=${1:-"huoshan"} && echo "running mode: $mode" && sleep 1
if [ $mode == 'single' ]; then 
  bash tools/single_train.sh ${exp}
elif [ $mode == 'dist' ]; then 
  bash tools/dist_train.sh ${exp} 8
elif [ $mode == 'huoshan' ]; then 
  bash tools/dist_train_huoshan.sh ${exp} 8
fi