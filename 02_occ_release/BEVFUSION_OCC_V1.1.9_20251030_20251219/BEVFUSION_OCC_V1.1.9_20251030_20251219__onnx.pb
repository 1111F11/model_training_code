engine_type: TRT_ENGINE

trt_init_opts {
  common_init_opts {
    model_file: "occ.head.trt"
    model_type: "trt"

    input_infos {
      dtype: X_FLOAT32
      shape: [1, 128, 64, 128]
      name: "bev_feat"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 256, 512, 11]
      name: "pred_occ"
    }
  }
  model_precision: FP16
}
