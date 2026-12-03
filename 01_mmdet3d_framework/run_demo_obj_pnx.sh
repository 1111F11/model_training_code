CUDA_VISIBLE_DEVICES=0
data_root=./data/pnx_test_data
date_name=20250102
config=projects/BEVObj/config/bevfusion_lidar-cam_2xb2-cyclic-20e_pnx_20250114.py
# checkpoint=work_dirs/bevfusion_lidar-cam_2xb2-cyclic-20e_pnx_20250114_v01/epoch_55.pth
checkpoint=ckpts/hozon/epoch_4.pth

python3 tools_pnx/demo/bevod_demo_case_obj.py \
    ${data_root} \
    ${date_name} \
    ${config} \
    ${checkpoint} \
    --filter_score_thr_file projects/BEVObj/datasets/score_thres/filter_score_obj_v1_sub.json \
    --show-dir work_dirs/test \
    --param-name 20250102 \
    --nview 7 \
    --interval 1 \
    --scale_factor 1 \
    --scale_factor_img 1 \
    --test \
    --show-lidar \
    --draw-pred



