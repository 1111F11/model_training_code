gpu_num=$1

########################################config#######################################
exper_dir=projects/BEVObj/config
# exper=bevfusion_lidar-cam_pillar015_second_secfpn_8xb4-cyclic-20e_hozon_5_cnwfuser_rot_20240327_subcategories.py
# exper=bevfusion_lidar-cam_pillar015_second_secfpn_8xb4-cyclic-20e_pnx_5_cnwfuser_rot_20250114_subcategories.py
exper=bevfusion_lidar-cam_2xb2-cyclic-20e_pnx_20250114.py


####################################single train#####################################
# CUDA_VISIBLE_DEVICES=0
# bash tools/single_train.sh ${exper_dir}/${exper}
bash tools/dist_train.sh ${exper_dir}/${exper} ${gpu_num}


#####################################dist train#####################################
# CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'
# CUDA_VISIBLE_DEVICES=0
# #CUDA_VISIBLE_DEVICES='0,1,2,3'
# bash tools/dist_train_huoshan.sh ${exper_dir}/${exper} 0
