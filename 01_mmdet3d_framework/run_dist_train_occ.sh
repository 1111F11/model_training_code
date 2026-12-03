#!/bin/bash

source activate openmmlab

WORK_DIR=$(dirname $(readlink -fn $0))
gpu_num=$1

echo "work_dir: ${WORK_DIR}"
echo "use gpu num: $1"

cd ${WORK_DIR}
python projects/BEVFusion/setup.py develop
pip install -v -e .
export PYTHONPATH=${WORK_DIR}:${PYTHONPATH}

config=./projects/BEVSeg/configs/lidar-cam_hozon_cnwfuser_rot_occ_coarse2fine.py
bash tools/dist_train_huoshan.sh ${config} ${gpu_num}
