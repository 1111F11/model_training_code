# 红绿灯标注格式（TLR）

样例 `frame_sample.json` 从 `04_标注数据样例/tlr_data/json/2025_04_15/19.json` 裁切而来
（只留第 1 帧、每路最多 5 个框，原始文件 400~800 KB）。

## 结构

```json
{
  "metadata": {"multi_intersections_visible": false, "scene_type": "normal",
               "weather_condition": "sunny", "time_of_day": "day"},
  "frames": [
    {"frame_id": 0,
     "movement_permissions": {"straight": true, "right_turn": true,
                              "left_turn": true, "u_turn": true},
     "images": [
       {"camera_type": "wide_angle",  "image_path": "daily/2025_05_13/106/<ts>/cam-0-<ts>.jpg",
        "timestamp": "...",
        "annotations": [
          {"shape_type": "left", "light_color": "red", "number": null,
           "orientation": "front", "related": true,
           "bounding_box": {"x_min":1494.08, "y_min":539.97, "x_max":1503.17, "y_max":547.99}}
        ]}
     ]}
  ]
}
```

- 每帧 **2 路相机**：`wide_angle`（广角）、`telephoto`（长焦，远处灯组靠它）。
- `movement_permissions` 是**帧级真值**，不在训练 loss 里，用作端到端评估对照。
- 一个框 = 一个**灯珠/灯组**，属性 5 个：`light_color` / `shape_type` / `orientation` / `number` / `related`。

## 全量属性分布（226 个 json，80535 个框）

| 字段 | 取值 | 计数 |
|---|---|---|
| `light_color` | red 53595 / green 24900 / yellow 2025 / other 14 / white 1 | 5 类，极度不平衡 |
| `shape_type` | circular 25450 / left 21591 / pedestrian 17879 / number 8964 / right 3658 / straight 1495 / other 1320 / bicycle 178 | 8 类 |
| `orientation` | front 64757 / side 15778 | 2 类 |
| `number` | 非空 7546 个，105 种取值（"1"~"99"、带前导零的 "01"、还有 "n"） | 倒计时/灯组编号 |
| 相机 | wide_angle 14665 帧 / telephoto 14665 帧 | 成对 |

> `number` 这一列很脏（`"1"` 与 `"01"` 并存、`"n"`、`"009"`），
> 想拿它做识别得先归一化，否则类别爆炸。

## 其他

- `tlr_data/lmdb/{train,val}/data.mdb` 是另一套（更早的 2D 任务）编码，当前端到端工程
  **不读 lmdb**，直接从 NAS 读 jpg。别被 lmdb 误导。
- 端到端工程读取的数据根是 `Tlr_Sequence/data/Hozon_Dataset/`，其中
  `camera-71/`（前视）与 `camera-73/`（鱼眼前视）成对出现，标注是另一套
  `{seq_name, image_71, image_73, label_info:[大类,掉头,左,直,右], light_shape, ...}` 格式；
  本目录的 json 对应的是 2D 任务那一路（`tlr2d_data`）。
