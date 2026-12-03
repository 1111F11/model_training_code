engine_type: TRT_ENGINE

trt_init_opts {
  common_init_opts {
    model_file: "camera.backbone.onnx"
    model_type: "onnx"

    input_infos {
      dtype: X_FLOAT32
      shape: [1, 7, 3, 480, 800]
      name: "img"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [7, 60, 100, 80]
      name: "camera_feature"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [7, 77, 60, 100]
      name: "camera_depth_weights"
    }
  }
  model_precision: FP16
}
