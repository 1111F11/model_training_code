#!/bin/bash

source activate bevfusion

WORK_DIR=$(dirname $(readlink -fn $0))
gpu_num=$1

echo "work_dir: ${WORK_DIR}"
echo "use gpu num: $1"

# cd ${WORK_DIR}
# python projects/BEVFusion/setup.py develop
# pip install -v -e .
# export PYTHONPATH=${WORK_DIR}:${PYTHONPATH}

config=./projects/BEVObj/config/bevfusion_lidar-cam_pillar015_second_secfpn_8xb4-cyclic-20e_hozon_5_cnwfuser_rot_20240327_subcategories_pnx.py
bash tools/dist_train.sh ${config} ${gpu_num}
