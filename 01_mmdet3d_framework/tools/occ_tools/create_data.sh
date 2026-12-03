#!/bin/bash

WORK_DIR=$(pwd)
echo $WORK_DIR

export PYTHONPATH=${WORK_DIR}:${PYTHONPATH}

python ${WORK_DIR}/tools/create_data.py hozon_occ \
       --root-path data/occ_data \
       --json-file train_20240513_auto_obj.json

python ${WORK_DIR}/tools/occ_tools/combine_pkl_occ.py \
       --root-path data/occ_data \
       --json-file train_20240513_auto_obj.json
