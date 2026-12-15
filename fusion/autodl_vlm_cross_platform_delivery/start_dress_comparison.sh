#!/usr/bin/env bash
# 未来有卡后，与Kaggle第一段原始编号完全相同，greedy单条生成。
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
RUN_ID=${1:-dress_cross_b1}
bash start_inference.sh --category dress --start 0 --end 200 --batch-size 1 --run-id "$RUN_ID"
