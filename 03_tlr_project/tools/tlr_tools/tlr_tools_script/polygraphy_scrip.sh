#!/bin/bash

### set trt executable path ###
TRTEXEC="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/other/TensorRT/tools/Polygraphy/bin/polygraphy"
onnx_model="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_sequence_base_remove_layernormal_location/simplifytlrsequence_havesoftmax.onnx"

###  trt onnx compare -> base version ###
# save_info="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_sequence_base_remove_layernormal_location/compare_base_info.txt"
# $TRTEXEC run $onnx_model \
#         --trt --onnxrt \
#         --atol 1e-2 \
#         --rtol 1e-3 \
#         --verbose \
#         > $save_info 2>&1

###  trt onnx compare -> custom input data ###
# save_info="/home/hozon/wsy/hozon_code/quant_models/tensorrt-opt-modelzoo/samples/tlr/data/compare_trt_onnx_data/nv_data/compare_custom_input_5frame.txt"
# data_inputs="/home/hozon/wsy/hozon_code/quant_models/tensorrt-opt-modelzoo/samples/tlr/data/compare_trt_onnx_data/nv_data/custom_inputs.json"
# $TRTEXEC run $onnx_model \
#         --trt --onnxrt \
#         --atol 1e-2 \
#         --rtol 1e-3 \
#         --load-inputs $data_inputs \
#         --verbose \
#         > $save_info 2>&1

# ### trt mark all 这个报错 待查阅 ###
# save_info="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_sequence_base_remove_layernormal_location/compare_base_info_mark.txt"
# $TRTEXEC run $onnx_model \
#         --trt --onnxrt \
#         --trt-outputs mark all \
#         --onnx-outputs mark all \
#         --verbose \
#         > $save_info 2>&1
        

### trt mark all 这个报错 待查阅 ###
# save_info="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_sequence_base_remove_layernormal_location/compare_base_info_mark.txt"
# $TRTEXEC run $onnx_model \
#         --trt --onnxrt \
#         --trt-outputs   \
#         --onnx-outputs mark all \
#         --verbose \
#         > $save_info 2>&1

### inspect ###
# save_info="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/comare_onnt_tlr_polygraphy/model_layer_info.txt"
# $TRTEXEC inspect model $onnx_model \
#         --show layers attrs weights --display-as=trt \
#         > $save_info 2>&1

### Checking for Intermediate NaN or Infinities ###
# save_info="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/comare_onnx_tlr_polygraphy/check_Nan_for_remove_softmax.txt"
# onnx_model="/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr_mutilhead_sequence_1.6_remove_softmax/simplifytlrsequence.onnx"
# $TRTEXEC run $onnx_model --onnxrt --validate > $save_info 2>&1