engine_type: TRT_ENGINE

trt_init_opts {
  common_init_opts {
    model_file: "obj.head.trt"
    model_type: "trt"

    input_infos {
      dtype: X_FLOAT32
      shape: [1, 128, 64, 180]
      name: "bev_feat"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 16, 64, 180]
      name: "heatmap"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 16, 64, 180]
      name: "reg"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 8, 64, 180]
      name: "height"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 24, 64, 180]
      name: "dim"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 64, 64, 180]
      name: "rot_cls"
    }

    output_infos {
      dtype: X_FLOAT32
      shape: [1, 128, 64, 180]
      name: "rot_off"
    }
  }
  model_precision: FP16
}
