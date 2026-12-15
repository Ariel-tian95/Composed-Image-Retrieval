#!/usr/bin/env bash
# 未来有卡后才可执行；固定32条查询，独立存储四种批大小的真实结果。
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -c 'import torch; assert torch.cuda.is_available(), "无GPU，禁止运行性能测试"'
STAMP=${1:?请指定独立实验前缀，例如bench_20261214}
[[ "$STAMP" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
for BS in 1 2 4 8; do
  if python -u infer_vlm.py --category dress --start 0 --end 32 --batch-size "$BS" --run-id "${STAMP}_b${BS}"; then
    printf '批大小%s完成；已保留真实结果和性能记录。\n' "$BS"
  else
    printf '批大小%s失败；保留错误与已有记录，继续独立测试下一批大小。\n' "$BS"
  fi
done
ROOT=/root/autodl-fs/cir_project
python compare_batches.py --runs "$ROOT/checkpoints/${STAMP}_b1" "$ROOT/checkpoints/${STAMP}_b2" "$ROOT/checkpoints/${STAMP}_b4" "$ROOT/checkpoints/${STAMP}_b8" --output "$ROOT/results/${STAMP}_comparison.json"
