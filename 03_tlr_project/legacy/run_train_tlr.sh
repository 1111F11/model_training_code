cd /vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/Tlr_Sequence

exper_dir=projects_2d/configs
exper=Tlr/Hozon_tlr_mutilhead_sequence.py
bash ./tools/dist_train_huoshan.sh ${exper_dir}/${exper}
