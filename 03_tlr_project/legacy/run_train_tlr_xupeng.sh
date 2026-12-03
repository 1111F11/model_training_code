# conda init zsh
# echo 'conda init bash'
# source activate
source activate python37
which python
echo $(which python)

# cd /vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/Tlr_Sequence/mmdetection2d/mmdetection2d-v1.0
# pip install -v -e .
cd /vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/cloud_training/Tlr_Sequence/
# # pip install einops -i http://mirrors.ivolces.com/pypi/simple/ --trusted-host mirrors.ivolces.com
pkill -9 python
echo 'kill to release cuda memory'
sleep 10s

exper_dir=projects_2d/configs
exper=Tlr/Hozon_tlr_mutilhead_sequence_random_mutilclass_v1.py
bash ./tools/dist_train_huoshan.sh ${exper_dir}/${exper}
