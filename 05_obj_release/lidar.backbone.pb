engine_type: TRT_ENGINE

trt_init_opts {
  common_init_opts {
    model_file: "lidar.backbone.onnx"
    model_type: "onnx"

    input_infos {
      dtype: X_FLOAT32
      shape: [1, 10, 30000, 32]
      name: "voxels"
    }
 
    input_infos {
      dtype: X_INT32
      shape: [30000]
      name: "coors_rpv"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 256, 64, 180]
      name: "lidar_feat"
    }
  }
  model_precision: FP32
}
