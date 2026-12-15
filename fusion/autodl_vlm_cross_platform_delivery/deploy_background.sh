#!/usr/bin/env bash
# 无卡部署入口：所有耗时任务在云端 screen 会话内执行。
set -Eeuo pipefail
# 重新执行私有脚本快照。后续代码部署不会改变当前bash正在读取的脚本内容。
if [[ ${CIR_DEPLOY_SNAPSHOT:-0} != 1 ]]; then
  SOURCE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
  SNAPSHOT=$(mktemp "$SOURCE_DIR/.deploy_snapshot.XXXXXXXX.sh")
  cp -- "${BASH_SOURCE[0]}" "$SNAPSHOT"
  chmod 400 "$SNAPSHOT"
  export CIR_DEPLOY_SNAPSHOT=1
  exec bash "$SNAPSHOT" "$@"
fi
export HISTFILE=/dev/null
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=20
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# 同目录准备任务互斥，防止意外重启两个下载进程写同一断点。
exec 9>/root/autodl-tmp/cir_prepare.lock
flock -n 9 || { printf '已有云端准备任务正在运行。\n'; exit 1; }
python cloud_prepare.py mount-check
PROJECT=/root/autodl-fs/cir_project
mkdir -p "$PROJECT"/{results,checkpoints,logs,manifests} /root/autodl-tmp/{models,datasets,cache}
export HF_HOME=/root/autodl-tmp/cache/huggingface
export MODELSCOPE_CACHE=/root/autodl-tmp/cache/modelscope
export PIP_CACHE_DIR=/root/autodl-tmp/cache/pip
export TMPDIR=/root/autodl-tmp/cache/tmp
mkdir -p "$TMPDIR"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="$PROJECT/logs/deploy_$STAMP.log"
exec > >(tee -a "$LOG") 2>&1
status() { python cloud_prepare.py status "$1" "${2:-}"; }
trap 'rc=$?; status 失败 "退出码=$rc，行号=$LINENO，请查看日志后重新运行相同脚本"; exit "$rc"' ERR
trap 'status 已停止 "收到停止信号，可以重新运行断点恢复"; exit 143' TERM INT
status 环境检查 "$LOG"
python cloud_prepare.py inspect
# 只安装镜像缺少的基础工具，禁止改动驱动、CUDA和PyTorch。
if ! command -v 7z >/dev/null; then
  for attempt in 1 2 3; do
    if apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends p7zip-full; then break; fi
    test "$attempt" -lt 3
    sleep 10
  done
fi
status 安装依赖
python cloud_prepare.py dependencies
status 下载数据
python cloud_prepare.py data
status 下载模型
python cloud_prepare.py model
status 最终检查
python cloud_prepare.py inspect
python cloud_prepare.py verify
status 无卡准备完成 "模型、数据与依赖已校验；未执行GPU推理。GPU测试与正式推理需要后续手动启动。"
printf '\n无卡部署准备已完成；没有开启GPU，也没有设置自动关机。\n'
