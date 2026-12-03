exper_dir=projects/BEVLane/configs/hozon/lidar_camera_box_lane/release_sub_v1
exper=lidar_centerhead_lanehead_occhead_lidar_camera_0119.py
##################################convert_ckpt_to_sparsity#####################################
# CUDA_VISIBLE_DEVICES=0
# bash tools/convert_ckpt_to_sparsity.sh ${exper_dir}/${exper}
##################################dist_train#####################################
CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'
# CUDA_VISIBLE_DEVICES='0,1'
bash tools/dist_train_sparsity.sh ${exper_dir}/${exper} 8

