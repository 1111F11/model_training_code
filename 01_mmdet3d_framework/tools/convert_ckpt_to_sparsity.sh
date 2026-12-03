#!/usr/bin/env bash
CONFIG=$1
# PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
PYTHONPATH=${PYTHONPATH}:"$(dirname $0)/.."
echo ${PYTHONPATH}
python $(dirname "$0")/convert_ckpt_to_sparsity.py $CONFIG
