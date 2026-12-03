# BEV 目标标注格式（xingtu_bevobj，新 PnxDataset 布局）

样例来自 `04_标注数据样例/xingtu_bevobj_sample/xingtu_bevobj_20251209/`，
这里只保留 1 帧标注 + 该 record 的相机/激光标定，点云与图像不入库。

## 目录层级

```
xingtu_bevobj_20251209/<数据集版本>/
└── scvb_002_orin_tz/<车号项目>/
    └── collect_date_20250912/<采集日期>/
        └── produce_date_20250917/<产出日期>/
            └── sideroad_normal_day/<场景>/
                └── SCVB-002-ORIN-TZ_PCP_01.02_20250912-160550.record/
                    ├── pre_label_json/<帧时间戳>.json   三维框标注
                    ├── param/camera/cam-{0..6}-intrinsic.json / cam-{0..6}-extrinsic.json
                    ├── param/lidar/lidar-{1..3}-extrinsic.json
                    ├── param/lidar/json/*-to-top_center_lidar.json   多雷达外参
                    └── data/<帧时间戳>/
                        ├── cam-{0..6}-<ts>.jpg    3840×2160 原始图，7 路
                        └── lidar-f1-<ts>.pcd
```

## 标注 JSON（`pre_label_sample.json`）

```json
{"BEV_obstacles": {"extra": {"label": {"3D": [
  {"globalID": "1249", "type": "cone",
   "position": {"x": "11.03", "y": "9.88", "z": "0.45"},
   "rotation": {"yaw": "-1.5707"},
   "size": {"length": "0.24", "width": "0.24", "height": "0.82"}}
]}}}}
```

- `type` 是 **pnx 原始类型**（`vehicle_car` / `bus normal` / `truck trailer` / `rider` /
  `pedestrain` / `warningcolumn`…），不是训练用的 16 类；映射在
  `01_/tools_pnx/data_utils/pnx_data_script/data_converter/pnx_data_obj.py:class_dict_v0`。
- 数值都是**字符串**，读的时候要转 float。
- `yaw` 是弧度，绕 z。

## 标定文件

内参 `cam-0-intrinsic.json` 结构是「一层壳 + 一层 param」：

```json
{"center_camera-intrinsic": {"param": {"cam_K": {"data": [[fx,0,cx],...]}, "cam_dist": {...},
                                        "img_dist_w": 3840, "img_dist_h": 2160, "hfov": 120}}}
```

外参 `cam-0-extrinsic.json` 是 camera ← top_center_lidar 的 4×4。
`param/lidar/json/front_lidar-to-top_center_lidar.json` 是雷达到车体中心的变换。

> ⚠️ 注意路径约定：这里用的是 **`param/camera/cam-N-*.json`** 扁平布局，而
> `01_/tools_pnx` 里的转换脚本读的是 **`params/<param_type>/<param_name>/<cam_id>/0.json`**。
> 直接把这份样例喂给 `create_data_pnx.py` 会读不到标定，需要改 `PnxData.param_dir`。

## 本地实物规模

`find` 实测：1 个 record、5 个 `pre_label_json`、5 个 `pcd`、35 张图（7 路 × 5 帧）、26 个标定 json。
