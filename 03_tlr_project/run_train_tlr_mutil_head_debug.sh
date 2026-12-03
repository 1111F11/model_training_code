exper_dir=projects_2d/configs
exper=Tlr/Hozon_tlr_mutilhead_2d_yolo_formerv5.1.py
CUDA_VISIBLE_DEVICES=0,1,2,3
bash ./tools/dist_train.sh ${exper_dir}/${exper} 4

