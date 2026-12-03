#!/bin/bash

# Set TRT executable path
TRTEXEC="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/other/tensorrt/TensorRT-8.5.1.7/bin/trtexec"
# TRTEXEC="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/other/tensorrt/TensorRT-8.6.1.6/bin/trtexec"


onnx_model="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_sequence_base_remove_layernormal/simplifytlrsequence.onnx"
trt_out="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_sequence_base_remove_layernormal/simplifytlrsequence.trt"

# Execute TensorRT conversion
# $TRTEXEC --onnx="$onnx_model" \
#          --saveEngine="$trt_out" \
#          --fp32 --memPoolSize=workspace:2048 --dumpLayerInfo --dumpProfile --verbose

# $TRTEXEC --onnx="$onnx_model" \
#          --saveEngine="$trt_out" \
#          --noTF32 --memPoolSize=workspace:2048  --verbose

$TRTEXEC --onnx="$onnx_model" \
         --saveEngine="$trt_out" \
        --fp16 --memPoolSize=workspace:2048  --dumpLayerInfo --dumpProfile  --verbose

# $TRTEXEC --onnx="$onnx_model" \
#          --saveEngine="$trt_out" --verbose
          
