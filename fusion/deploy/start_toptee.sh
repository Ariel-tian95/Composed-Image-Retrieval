#!/usr/bin/env bash
# 未来用户手动切换GPU后使用；默认batch size=1，原始查询[0,1961)。
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
RUN_ID=${1:-toptee_b1}
bash start_inference.sh --category toptee --start 0 --end 1961 --batch-size 1 --run-id "$RUN_ID"
