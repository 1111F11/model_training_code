#!/bin/bash
# 从 ~/模型中（NAS 资料集，4.2 GB）导出「可入 git 的源码 + 元数据」到本仓库。
#
# 设计要点（沿用 ~/知识库/开发流程/Apollo大仓只备份算法源码到GitHub-扩展名白名单导出法.md）：
#   1) 先 find 出白名单清单，再 rsync --files-from 单源拷贝 —— 多源 + --exclude 会失效；
#   2) 权重/引擎/数据一律不入库，只留 .pb 部署描述符与训练配置，体积从 4.2 GB 压到 ~50 MB；
#   3) 可重复执行：--delete 让仓库与源保持镜像，但不动 .git。
#
# 用法：
#   bash tools/export_from_nas.sh --dry-run   # 只统计体积与文件数
#   bash tools/export_from_nas.sh             # 真拷贝
set -euo pipefail

SRC="${SRC:-$HOME/模型中}"
DST="${DST:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
FW="$SRC/01_训练框架_mmdet3d/dl_framework_mmdetection3d_Orin"
TLR="$SRC/03_红绿灯训练工程/hz_tlr_model"
OCC="$SRC/02_OCC训练产物"

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

# 白名单写死在 find 里（用数组拼 -o 链容易被 ${#arr[@]} 的下标展开坑到，见踩坑记录）

size_of() { python3 -c "
import os,sys
root,f=sys.argv[1],sys.argv[2]
t=n=0
for l in open(f):
    p=os.path.join(root,l.rstrip('\n'))
    try: t+=os.path.getsize(p); n+=1
    except OSError: pass
print(f'{n} 个文件, {t/1048576:.1f} MB')
" "$1" "$2"; }

list_code() {  # $1=根目录  $2=输出清单
  local root="$1" out="$2"
  ( cd "$root" && find . \
      \( -name .git -o -name build -o -name dist -o -name .dist_test -o -name ckpts \
         -o -name data -o -name work_dirs -o -name .vscode \
         -o -name __pycache__ -o -name .pytest_cache -o -name node_modules \) -prune -o \
      -type f \( -name '*.py' -o -name '*.sh' -o -name '*.bash' -o -name '*.md' \
         -o -name '*.txt' -o -name '*.json' -o -name '*.yaml' -o -name '*.yml' \
         -o -name '*.cfg' -o -name '*.toml' -o -name '*.cu' -o -name '*.cpp' \
         -o -name '*.cc' -o -name '*.c' -o -name '*.h' -o -name '*.hpp' \
         -o -name '*.proto' -o -name '*.ini' -o -name '*.patch' -o -name '*.diff' \
         -o -name 'Dockerfile*' -o -name 'Makefile' \
         -o -name 'requirements*' \) \
      -print | sed 's|^\./||' | sort ) > "$out"
}

echo "源: $SRC"
echo "目标: $DST"
[ -d "$SRC" ] || { echo "!! 源目录不存在: $SRC"; exit 1; }

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
list_code "$FW"  "$tmp/fw.txt"
list_code "$TLR" "$tmp/tlr.txt"
echo "01 框架源码: $(size_of "$FW" "$tmp/fw.txt")"
echo "03 红绿灯源码: $(size_of "$TLR" "$tmp/tlr.txt")"

if [ "$DRY" = 1 ]; then
  echo "（dry-run，未拷贝）"; exit 0
fi

mkdir -p "$DST/01_mmdet3d_framework" "$DST/03_tlr_project"
rsync -a --delete --files-from="$tmp/fw.txt"  "$FW/"  "$DST/01_mmdet3d_framework/"
rsync -a --delete --files-from="$tmp/tlr.txt" "$TLR/" "$DST/03_tlr_project/"
# rsync --files-from 不会删掉「不在清单里但源里存在」的文件，显式清掉源仓的 .gitignore
# （公司仓的 01_/.gitignore 第 1 行是 `mmdet3d`，会把框架核心 328 个文件整个屏蔽）
find "$DST/01_mmdet3d_framework" "$DST/03_tlr_project" -name .gitignore -delete 2>/dev/null || true
echo "✔ 源码已导出"

# 02：9 个 OCC 发布版的训练配置 + 部署描述符（不含 .pth/.onnx/.trt）
# 一律从 tar.gz 抽，少一条「已解压/未解压」分支
rm -rf "$DST/02_occ_release"; mkdir -p "$DST/02_occ_release"
for t in "$OCC"/BEVFUSION_OCC_V1.1.*.tar.gz; do
  v=$(basename "${t%.tar.gz}")
  mkdir -p "$DST/02_occ_release/$v"
  tar xzf "$t" -C "$tmp" --wildcards '*/pytorch/*.py' '*/onnx/*.pb' '*/trt_orin/*.pb' 2>/dev/null || true
  cp -f "$tmp/$v"/pytorch/*.py "$DST/02_occ_release/$v/" 2>/dev/null || true
  # 部署描述符：onnx/ 与 trt_orin/ 内容相同，各留一份并按版本重命名
  cp -f "$tmp/$v"/onnx/occ.head.pb     "$DST/02_occ_release/$v/${v}__onnx.pb"     2>/dev/null || true
  cp -f "$tmp/$v"/trt_orin/occ.head.pb "$DST/02_occ_release/$v/${v}__trt_orin.pb" 2>/dev/null || true
  rm -rf "$tmp/$v"
done
echo "✔ 02 发布配置与描述符已导出（$(ls -d "$DST"/02_occ_release/BEVFUSION_OCC_V1.1.*/ | wc -l) 个版本）"

# 05：目标检测发布包的 5 个引擎描述符
rm -rf "$DST/05_obj_release"; mkdir -p "$DST/05_obj_release"
if [ ! -d "$tmp/objpkg" ]; then
  tar xzf "$SRC/05_工具与参考/BEVFUSION_OBJ_V1.0.1_20250225_20250303.tar.gz" -C "$tmp" \
    --wildcards '*/onnx/*.pb' 2>/dev/null || true
fi
cp -f "$tmp"/BEVFUSION_OBJ_V1.0.1_*/onnx/*.pb "$DST/05_obj_release/" 2>/dev/null || true
echo "✔ 05 目标检测描述符已导出"

# 脱敏：源仓 01_/tools/demo/tos_utils.py 硬编码了火山引擎 TOS 的 AK/SK，
# GitHub Push Protection 会拒收。规则集中在 tools/redact_secrets.py（不写死密钥值）。
python3 "$DST/tools/redact_secrets.py" "$DST"

echo "✔ 05 目标检测描述符已导出"

# 发布产物清单（权重不进库，但校验和留档，便于核对 NAS 上的文件）
echo "生成 MANIFEST.sha256 ..."
( cd "$SRC" && find 02_OCC训练产物 05_工具与参考 -type f \( -name '*.pth' -o -name '*.onnx' -o -name '*.trt' -o -name '*.tar.gz' \) -print0 \
  | sort -z | xargs -0 -r sha256sum ) > "$DST/02_occ_release/MANIFEST.sha256" 2>/dev/null || true
wc -l < "$DST/02_occ_release/MANIFEST.sha256" | xargs echo "  已记录产物数:"

du -sh "$DST" 2>/dev/null | awk '{print "仓库总体积: "$1}'
