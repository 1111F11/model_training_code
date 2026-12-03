#!/bin/bash
source activate openmmlab

WORK_DIR=$(dirname $(readlink -fn $0))/../..
echo "work_dir: ${WORK_DIR}"

cd ${WORK_DIR}
export PYTHONPATH=${WORK_DIR}:${PYTHONPATH}

config=./projects/BEVSeg/configs/lidar-cam_hozon_occ_coarse2fine_height_dila_2x_roadside.py
weight=weight/roadside/0614/epoch_30.pth
out_path=weight/roadside/0614/epoch_30

python ${WORK_DIR}/tools/onnx_trt_tools/export-bevfusion_occ.py \
       ${config} \
       ${weight} \
       ${out_path} \
       --roadside true

echo "done."