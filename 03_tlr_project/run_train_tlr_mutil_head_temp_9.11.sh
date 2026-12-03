pkill -9 python
echo 'kill to release cuda memory'
sleep 30s

cd /vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/tlr/Tlr_Sequence/
exper_dir=projects_2d/configs
exper=Tlr/Hozon_tlr_mutilhead_sequence_random_mutilclass_v2.py
bash ./tools/dist_train_huoshan.sh ${exper_dir}/${exper}
