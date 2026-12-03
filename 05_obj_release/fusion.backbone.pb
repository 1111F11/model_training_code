engine_type: TRT_ENGINE

trt_init_opts {
  common_init_opts {
    model_file: "fusion.backbone.onnx"
    model_type: "onnx"

    input_infos {
      dtype: X_FLOAT32
      shape: [1, 256, 64, 180]
      name: "img_feat"
    }

    input_infos {
      dtype: X_FLOAT32
      shape: [1, 256, 64, 180]
      name: "lidar_feat"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 128, 64, 180]
      name: "bev_feat"
    }
  }
  model_precision: FP16
}
