#!/usr/bin/env bash
CONFIG=$1
CHECKPOINT=$2
visual_folder=$3
show_score_thr=$4
json_out=$5
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python $(dirname "$0")/test_2d.py $CONFIG $CHECKPOINT --format-only --show --show-dir=${visual_folder} --show-score-thr=${show_score_thr} --options jsonfile_prefix=${json_out}
