#!/bin/bash

# Set TRT executable path
TRTEXEC="/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/other/tensorrt/TensorRT-8.5.1.7/bin/trtexec"
# TRTEXEC="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/other/tensorrt/TensorRT-8.6.1.6/bin/trtexec"


onnx_model=/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_6.28_20epoch/simplifytlrsequence.onnx
trt_out=/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/onnx_file/tlr_sequence_e2emutilclass_6.28_20epoch/simplifytlrsequence.trt

### trtfp32 ###
# $TRTEXEC --onnx="$onnx_model" \
#          --saveEngine="$trt_out" \
#          --noTF32 --memPoolSize=workspace:2048 --dumpLayerInfo --dumpProfile --verbose

# ### trtfp16 ###
$TRTEXEC --onnx="$onnx_model" \
         --saveEngine="$trt_out" \
        --fp16 --memPoolSize=workspace:2048  --dumpLayerInfo --dumpProfile  --verbose

### trtfp16 int 8 ###
# $TRTEXEC --onnx="$onnx_model" \
#          --saveEngine="$trt_out" \
#          --fp16 --int8 --memPoolSize=workspace:2048 --dumpLayerInfo --dumpProfile --verbose

