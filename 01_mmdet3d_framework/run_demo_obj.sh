CUDA_VISIBLE_DEVICES=0
data_root=./data/testcase
data_name=test-data
checkpoint=work_dirs/epoch_14.pth

python3 tools/demo/bevod_demo_case_obj_pkl.py \
    ${data_root} \
    ${data_name} \
    "projects/BEVObj/config/bevfusion_lidar-cam_pillar015_second_secfpn_8xb4-cyclic-20e_hozon_5_cnwfuser_rot_20240327_subcategories.py" \
    ${checkpoint} \
    --filter_score_thr_file projects/BEVObj/datasets/score_thres/filter_score_obj_v1_sub.json \
    --show-dir work_dirs/test \
    --param-name  orin01_1115_v2 \
    --nview 7 \
    --interval 1 \
    --scale_factor 1 \
    --scale_factor_img 1 \
    --test \
    --show-lidar \
    --draw-pred



