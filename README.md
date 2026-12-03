---
title: 模型训练代码仓（Hozon BEV 感知）
date: 2026-12-02
tags: [mmdet3d, bevfusion, occ, tlr, 训练, 代码备份, gitee, 仓库]
---

# 模型训练代码仓（Hozon BEV 感知）

从 NAS 拉下来的训练资料集（`~/模型中`，4.2 GB）里，**只抽出能进 git 的部分**：
源码、训练配置、部署描述符。权重（`.pth`）、引擎（`.onnx` / `.trt`）、数据（`pcd`/`jpg`/`lmdb`）
一律不入库 —— 4.2 GB 里 99% 是这些二进制。

本仓约 **24 MB / 2200 个文件**，可直接 clone 到任意训练机。

## 目录结构

| 路径 | 内容 | 文件数 | 体积 |
|---|---|---|---|
| `01_mmdet3d_framework/` | 定制版 mmdet3d 1.2.0（BEVFusion 双模态主干 + BEVObj + BEVSeg + BEVLane + PETR/DETR3D/DSVT/TPVFormer 等） | 1816 | 13 MB |
| `02_occ_release/` | OCC 9 个发布版（V1.1.1~V1.1.9）的**训练配置 + 部署描述符** + `MANIFEST.sha256` | 9 版 | <1 MB |
| `03_tlr_project/` | 红绿灯端到端训练工程（mmdet2d 双 head，含插件、配置、推理脚本） | 447 | 3.8 MB |
| `04_data_schema/` | BEV 目标 / 红绿灯标注格式样例（真实标注帧 + 标定 + 布局说明） | 7 | <100 KB |
| `05_obj_release/` | BEV 目标模型发布包的 5 个引擎描述符（`*.pb`） | 5 | <4 KB |
| `tools/` | `export_from_nas.sh`（可重复导出）、`verify_manifest.sh` | 2 | — |

## 包含 / 排除

**包含**：`.py .sh .md .txt .json .yaml .yml .cfg .toml .cu .cpp .cc .c .h .hpp .proto .patch .diff`，
外加 `Dockerfile* / Makefile / requirements* / .gitignore`。

**排除**（在 `tools/export_from_nas.sh` 里硬编码）：

| 类别 | 具体 | 原因 |
|---|---|---|
| 权重 | `*.pth`（OCC epoch_30.pth 190 MB、TLR epoch_20.pth 237 MB） | 单文件超 Gitee/GitHub 限制，且留在历史里删不掉 |
| 引擎 | `*.onnx`、`*.trt` | 同上，且可由 `.pth` 重新导出 |
| 数据 | `data/`、`ckpts/`、`work_dirs/`、`*.pcd`、`*.jpg`、`lmdb` | 不属于代码 |
| 构建产物 | `build/`（67 MB）、`dist/`、`*.egg-info`、`__pycache__`、`*.so` | `bev_pool` 等算子要在目标机按 CUDA 版本重编 |
| 原始 git 历史 | `01_.../.git`（344 commits，公司 Gerrit 仓） | 不把内部提交历史带到个人仓 |

## 重新导出 / 增量更新

```bash
bash tools/export_from_nas.sh --dry-run   # 只统计，不写盘
bash tools/export_from_nas.sh             # 真导出（rsync --delete，仓库与源镜像）
```

源目录用 `SRC=` 覆盖（默认 `~/模型中`）。导出后 `git add -A` 就能看到差异。

## 校验发布产物

`02_occ_release/MANIFEST.sha256` 记录了 NAS 上 14 个 `*.pth / *.onnx / *.trt / *.tar.gz` 的 sha256。
核对某个权重是否被换过：

```bash
cd ~/模型中 && sha256sum -c ~/model_training_code/02_occ_release/MANIFEST.sha256
```

## 训练入口

| 用途 | 命令 | conda 环境 |
|---|---|---|
| BEV 目标检测 | `bash run_dist_train_obj.sh <gpu>` | `bevfusion` |
| OCC 占据 | `bash run_dist_train_occ.sh <gpu>` | `openmmlab` |
| 红绿灯（火山引擎多机） | `bash tools/dist_train_huoshan.sh <config> <gpu>` | 云端镜像 |

两个 `run_dist_train_*.sh` 里的 config 路径**已失效**，替换后即可跑：

```bash
# obj：原 ..._hozon_5_cnwfuser_rot_20240327_subcategories_pnx.py 已不存在
config=./projects/BEVObj/config/bevfusion_lidar-cam_2xb2-cyclic-20e_pnx_20250121.py
# occ：原 lidar-cam_hozon_cnwfuser_rot_occ_coarse2fine.py 已移入 configs/history/
config=./projects/BEVSeg/configs/lidar-cam_hozon_cnwfuser_rot_occ_coarse2fine_height_dila_2x.py
```

前置条件：`bev_pool` / `voxel_layer` 需在有 CUDA 的机器上 `python projects/BEVFusion/setup.py develop` 重编
（仓库里提交的 `.so` 是 py3.8 + sm_86，Orin sm_87 靠兼容运行）。

## 远端

| 用途 | 地址 |
|---|---|
| Gitee（主，国内直连） | `git@gitee.com:noob3/model_training_code.git` |
| GitHub（备，需代理） | 暂未建；要挂就 `https://github.com/new?name=model_training_code` 建私有仓后<br>`git remote add github git@github.com:1111F11/model_training_code.git` |

**注意仓库名是下划线 `model_training_code`**（不是连字符），和本地目录名一致；
建仓时若用了连字符，`git ls-remote` 会报 `Auth error: 404 not found`。

日常同步：`bash ~/sync-git.sh "改了啥"`（已把本仓加进 `REPOS` 数组）。

## 已知缺口

1. **发布版 OCC 的训练代码不在这份快照里。** V1.1.x 配置引用的 `PnxDataset`、`BevSegHeadCTF`、
   `BevFusion2D_Cut_BEV` 三个类在 `01_` 全树 grep 为空；代码分支停在 2025-02-07，发布配置是
   2025-08~12。想复现只能补代码或反推。
2. **`01_` 是工作快照，不是完整历史。** 原始仓 `code.hozonauto.com` 私有，344 commits 未带入。
3. **感知范围两条线不一致**：OCC V1.1.x 是 153.6 m（bev_feat 128×64 @1.2 m），
   `05_` 的 OBJ V1.0.1 是 216 m（64×180 @1.2 m），两者不是同一套流水线的配套产物。
4. **标定两套约定并存**：样例数据是 `param/camera/cam-N-*.json`，
   `tools_pnx` 转换脚本读 `params/<param_type>/<param_name>/<cam_id>/0.json`。
5. **无水印、无敏感信息**：已扫过 password/token/secret 关键词，仅数据集 `token` 字段命中。

详见 [docs/工程分析与缺口.md](docs/工程分析与缺口.md)。
