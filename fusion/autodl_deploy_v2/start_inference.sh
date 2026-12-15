#!/usr/bin/env bash
# 仅在用户手动切换GPU后执行；此脚本不会切换模式或购买资源。
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python cloud_prepare.py mount-check
python -c 'import torch; assert torch.cuda.is_available(), "当前没有GPU，拒绝启动推理"'
if screen -ls | grep -q '[.]cir_infer[[:space:]]'; then
  printf '已有cir_infer会话，请先检查进度。\n'; exit 1
fi
LOG=/root/autodl-fs/cir_project/logs/inference_$(date -u +%Y%m%dT%H%M%SZ).log
# 参数通过bash位置参数传递，避免字符串拼接造成转义或凭证泄露。
screen -dmS cir_infer bash -c 'log=$1; shift; exec python -u infer_vlm.py "$@" >>"$log" 2>&1' bash "$LOG" "$@"
printf '推理后台会话已启动，请核验日志：%s\n' "$LOG"
screen -ls
