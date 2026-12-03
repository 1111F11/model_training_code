#!/bin/bash 

# workspaceFolder=$(builtin cd "$(dirname $0)/"; pwd)
# cd $workspaceFolder

# >>> global arguments parsed from command line
ckpt=""
eval_object=false
eval_lane=false
eval_occ=false
GPUS=${MLP_WORKER_GPU:-8}

function print_help(){
  echo "usage: run_eval.sh ckpt [--object] [--lane] [--occ] [--gpu $GPUS]"
}

function parse_args(){
  if [ $# -lt 1 ] || [ $1 == '-h' ] || [ $1 == '--help' ]; then 
    print_help; exit 1;
  else
    for key in "${@:1:1}"; do
      if [ ${key:0:1} == '-' ]; then 
        echo "pisitional arguments error"; print_help; exit 1;
      fi
    done
  fi 
  ckpt=$1
  shift 1

  # parse optional arguments
  while [ $# -gt 0 ]
  do 
    key=$1
    case $key in 
      --object) eval_object=true; shift ;;
      --lane) eval_lane=true; shift ;;
      --occ) eval_occ=true; shift ;; 
      --gpu) GPUS=$2; shift 2 ;; 
      *) echo "unknow option: $key"; exit 1;
    esac
  done 
}

parse_args $@
echo "arguments: 
  ckpt: ${ckpt} 
  eval_object: $eval_object
  eval_lane: $eval_lane
  eval_occ: $eval_occ
  GPUS: $GPUS"

function EvaluateObject(){
  local exp_name=$1 ckpt=$2
  config=projects/BEVLane/configs/test/$exp_name/test_object.py
  filename=$(basename "$ckpt")
  epoch_name="${filename%.*}"
  bash tools/dist_test.sh ${config} ${ckpt} \
  ${GPUS} 2>&1 | tee ./eval_log/$exp_name/obj.$epoch_name.txt
}


function EvaluateLane(){
  local exp_name=$1 ckpt=$2
  # install dependencies of lane evaluation 
  pip install /vepfs_for_algorithm_from_nas/nas_fsd/liangcp/env/pypi/similaritymeasures-0.7.0.tar.gz 
  config=projects/BEVLane/configs/test/$exp_name/test_lane.py
  data="/root/huangbin/workspace/dl_framework_bevfusion-hb-v6-dev/data/hozon/trainval_pkl/trainval_pkl_bevlane_hdmap_lidar_v103_arrowsplit_roadedge_v3_1212_fix_20240414/trainval_pkl_bevlane_hdmap_lidar_v103_arrowsplit_roadedge_v3_1212_fix_20240414_rpc_obst_miss_obst_occulsion_filter_remapping_noempty_remove_obj_rpc_val.pkl"
  filename=$(basename "$ckpt")
  epoch_name="${filename%.*}"
  EVALTASK=lane bash tools/dist_test.sh ${config} ${ckpt} \
  ${GPUS} --pkl ${data} --eval 2>&1 | tee ./eval_log/$exp_name/lane.${epoch_name}.txt 
}

function EvaluateOcc(){
  local exp_name=$1 ckpt=$2
  filename=$(basename "$ckpt")
  epoch_name="${filename%.*}"
  occ_cfg_file='projects/BEVSeg/configs/lidar-cam_hozon_occ_coarse2fine_height_dila_2x_roadside_test.py'
  output_path='/root/occ_eval_output'
  rm -rf $output_path
  logfile="./eval_log/$exp_name/occ.${epoch_name}.txt"
  # PYTHONPATH=./ python tools/test.py $occ_cfg_file  $ckpt  # single gpu
  bash tools/dist_test.sh $occ_cfg_file  $ckpt ${GPUS} 2>&1 | tee $logfile
  PYTHONPATH=./ python tools/occ_tools/occ_eval.py $output_path/occ 2>&1 | tee -a $logfile
  PYTHONPATH=./ python tools/occ_tools/occ_eval_roadside.py $output_path/roadside 2>&1 | tee -a $logfile
}

function Evaluate(){ 
  local exp_name=$1 ckpt=$2
  if [ $eval_object == true ]; then 
      EvaluateObject $exp_name $ckpt 
  fi 
  if [ $eval_lane == true ]; then 
      EvaluateLane $exp_name $ckpt
  fi 
  if [ $eval_occ == true ]; then 
      EvaluateOcc $exp_name $ckpt
  fi 
}

function last_checkpoint(){
    python << END
import os 
with open("$1", 'r') as f:
    l = f.readline().strip()
print(l)
END
}

# --------------class16 -------------
exp=lidar_centerhead_lanehead_occhead_lidar_camera_0119

# run evaluation 
exp_name=${EXPERIMENT:-$exp}
mkdir -p ./eval_log/$exp_name
if [ ${ckpt: -4} == ".pth" ]; then 
  Evaluate $exp_name $ckpt 
elif [ $ckpt == 'last' ]; then 
  last_mtime=0
  last_ckpt_filepath="work_dirs/$exp_name/last_checkpoint"
  while true
  do
    if [ -e $last_ckpt_filepath ]; then 
      mtime=$(stat -c %Y "$last_ckpt_filepath")
      if [ $mtime -gt $last_mtime ]; then 
        last_mtime=$mtime
        last_ckpt=$(last_checkpoint $last_ckpt_filepath)
        echo "last_ckpt: $last_ckpt"; sleep 1s
        Evaluate $exp_name $last_ckpt 
      fi
    fi 
    sleep 2s
  done 
else
  current_iter=$ckpt
  while true
  do
    filename=iter_${current_iter}.pth
    ckpt=work_dirs/${exp_name}/${filename}
    if [ -e ${ckpt} ]; then
      Evaluate $exp_name $ckpt
      next_iter=$((current_iter + 1000))
      echo "current_iter: ${current_iter}, next_iter: ${next_iter}"
      current_iter=${next_iter}
    else
      sleep 1s
    fi 
  done 
fi 
