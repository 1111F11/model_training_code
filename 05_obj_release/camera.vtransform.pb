engine_type: TRT_ENGINE

trt_init_opts {
  common_init_opts {
    model_file: "camera.vtransform.onnx"
    model_type: "onnx"

    input_infos {
      dtype: X_FLOAT32
      shape: [1, 80, 64, 180]
      name: "img_feat_downsample"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 256, 64, 180]
      name: "img_feat"
    }
  }
  model_precision: FP16
}
