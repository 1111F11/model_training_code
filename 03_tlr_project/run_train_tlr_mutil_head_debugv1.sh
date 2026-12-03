
exper_dir=projects_2d/configs
exper=Tlr/Hozon_tlr_mutilhead_2d_yolo_formerv4.1.py
# exper=Tlr/e2e_tlr_two_sensorv12_13.py
##################################single train#####################################
# CUDA_VISIBLE_DEVICES=0
# bash tools/single_train_2d.sh ${exper_dir}/${exper}
##################################dist train#####################################
# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export CUDA_VISIBLE_DEVICES=2,3
# CUDA_VISIBLE_DEVICES=0,1
# CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0,1,2,3
# bash ./tools/dist_train.sh ${exper_dir}/${exper} 2
# TORCH_DISTRIBUTED_DEBUG=DETAIL bash ./tools/dist_train.sh ${exper_dir}/${exper} 8
bash ./tools/dist_train.sh ${exper_dir}/${exper} 4
# bash ./tools/dist_trainv1.sh ${exper_dir}/${exper} 2
# bash ./tools/dist_train.sh ${exper_dir}/${exper} 8
