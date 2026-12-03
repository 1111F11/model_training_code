########################################config#######################################
config_path=projects/BEVObj/config/bevfusion_lidar-cam_2xb2-cyclic-20e_pnx_20250114.py

########################################weights#######################################
# model_path=ckpts/hozon/iter_24000_80m.pth
# model_path=ckpts/hozon/epoch_4.pth
model_path=work_dirs/bevfusion_lidar-cam_2xb2-cyclic-20e_pnx_20250114/epoch_55.pth

########################################dist test#######################################
bash tools/dist_test.sh ${config_path}  ${model_path} 1
