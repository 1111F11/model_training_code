#!/bin/bash
# 核对 NAS 上的发布产物（权重/引擎）与 MANIFEST.sha256 是否一致。
# 用法: bash tools/verify_manifest.sh [NAS 根目录，默认 ~/模型中]
set -uo pipefail
ROOT="${1:-$HOME/模型中}"
MAN="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/02_occ_release/MANIFEST.sha256"

[ -f "$MAN" ] || { echo "!! 找不到 $MAN，先跑 tools/export_from_nas.sh"; exit 1; }
[ -d "$ROOT" ] || { echo "!! 找不到 $ROOT"; exit 1; }

echo "核对 $(wc -l < "$MAN") 个产物 @ $ROOT"
fail=0
while read -r sum path; do
  f="$ROOT/$path"
  if [ ! -f "$f" ]; then echo "  ✘ 缺失  $path"; fail=$((fail+1)); continue; fi
  got=$(sha256sum "$f" | cut -d' ' -f1)
  if [ "$got" = "$sum" ]; then echo "  ✔ $(du -h "$f" | cut -f1)  $path"
  else echo "  ✘ 校验不符  $path"; fail=$((fail+1)); fi
done < "$MAN"

[ "$fail" -eq 0 ] && echo "全部一致" || echo "$fail 项异常"
exit $(( fail > 0 ))
