#!/usr/bin/env bash
# Save as rtx6000d/code/cir_tasks.sh on AutoDL. No dependencies are installed here.
set -Eeuo pipefail
R="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$R/logs"

check_log() {
    if (( $# < 2 )); then echo 'Usage: bash cir_tasks.sh check LABEL COMMAND [ARGS...]'; return 2; fi
    local label="$1"; shift
    [[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid label'; return 2; }
    local d="$R/logs/checks" tmp final rc=0
    mkdir -p "$d"
    tmp=$(mktemp "$d/.pending.XXXXXXXX")
    final="$d/check_$(date +%Y%m%d_%H%M%S)_${label}_${tmp##*.}.txt"
    { printf 'START %s\n' "$(date -Is)"; "$@" || rc=$?; printf '\nEXIT %s | %s\n' "$rc" "$(date -Is)"; } > "$tmp" 2>&1
    mv -- "$tmp" "$final"
    # Only completed diagnostic files in this dedicated directory are eligible.
    # Keep the newest 100; never delete other log types or pending files.
    python - "$d" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
files = sorted((f for f in p.glob('check_*.txt') if f.is_file() and not f.is_symlink()),
               key=lambda f: (f.stat().st_mtime_ns, f.name), reverse=True)
for f in files[100:]:
    f.unlink(missing_ok=True)
PY
    printf 'EXIT=%s | %s\n' "$rc" "$final"
    return "$rc"
}

fusion_queue() {
    # Refuse concurrent launches of this queue.
    exec 9>"$R/logs/.fusion_queue.lock"
    flock -n 9 || { echo 'Fusion queue already running'; return 1; }
    local log
    log=$(mktemp "$R/logs/fusion_queue_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
    ln -sfn "$log" "$R/logs/fusion_queue_latest.log"
    echo "Log: $log"
    exec >> "$log" 2>&1
    trap 'rc=$?; echo "FAILED exit=$rc line=$LINENO $(date -Is)"; exit "$rc"' ERR
    echo "START $(date -Is)"
    cd "$R/code"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
    local ck="$R/checkpoints/context_i2w/official_checkpoint.pt"
    local pending="$R/checkpoints/context_i2w/official_checkpoint.uploading"
    local expected=155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4
    # Only invoke after SCP reports 100% and exits successfully.
    if [[ ! -f "$ck" ]]; then
        [[ -f "$pending" ]] || { echo 'Checkpoint missing'; return 1; }
        [[ $(stat -c %s "$pending") == 2532409369 ]] || { echo 'Upload not complete; stop'; return 1; }
        printf '%s  %s\n' "$expected" "$pending" | sha256sum -c -
        mv -n -- "$pending" "$ck"
    fi
    [[ $(stat -c %s "$ck") == 2532409369 ]]
    printf '%s  %s\n' "$expected" "$ck" | sha256sum -c -
    export TEAM_CHECKPOINT="$ck"
    local top="$R/results/descriptions_toptee_b16.zip" shirt="$R/results/descriptions_shirt_600_2038_b16.zip"
    printf '%s  %s\n' 7ca5ed27bdc01a22104b3a806f802ea6aede00365ce2114a1d66878c2efe3310 "$top" \
        c628cea593ea07e4b159875b6ad1942ba5af3655ddcc569f7764dacfa2028938 "$shirt" | sha256sum -c -
    local repo="$R/fusion_b16/context-i2w-official"
    [[ $(git -C "$repo" rev-parse HEAD) == a81192007981bf547b5966e06c1d95e79628af1f ]] || { echo 'Unexpected model source commit; stop'; return 1; }
    if [[ -d "$R/fusion_b16/staged_exports" ]] && [[ -n $(find "$R/fusion_b16/staged_exports" -maxdepth 1 -type f -name 'vlm_*.zip' -print -quit) ]]; then
        echo 'Prior fusion archives found in fusion_b16; inspect before launching a new workspace to avoid duplicate work.'; return 1
    fi
    python -c 'import torch; assert torch.cuda.is_available(), "CUDA not available"; print(torch.__version__, torch.cuda.get_device_name(0))'
    local cat desc first last block
    # Isolate two independent runs; no mixing with Kaggle generated segments.
    for cat in toptee shirt; do
        if [[ "$cat" == toptee ]]; then desc="$top"; first=0; last=9; else desc="$shirt"; first=3; last=10; fi
        export STAGED_WORK="$R/fusion_b16_queue/$cat"
        mkdir -p "$STAGED_WORK/staged_exports"
        if [[ ! -e "$STAGED_WORK/context-i2w-official" ]]; then ln -s -- "$repo" "$STAGED_WORK/context-i2w-official"; fi
        [[ $(git -C "$STAGED_WORK/context-i2w-official" rev-parse HEAD) == a81192007981bf547b5966e06c1d95e79628af1f ]]
        # Repackage the existing extracted cache without changing its members.
        python - "$R" "$cat" "$STAGED_WORK" "$expected" <<'PY'
import hashlib, json, os, sys, zipfile
from pathlib import Path
r, cat, work, expected = sys.argv[1:]
source = Path(r) / 'assets' / f'visual_{cat}'
meta = json.loads((source / 'meta.json').read_text())
assert meta['checkpoint_sha'] == expected and meta['category'] == cat
out = Path(work) / 'staged_exports' / f'visual_{cat}.zip'
if not out.exists():
    tmp = out.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED) as z:
        for n in ('meta.json', 'features.npz', 'visual_ranks.csv', 'visual_metrics.csv', 'visual_ast_audit.csv'):
            z.write(source / n, n)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    os.replace(tmp, out)
print('Visual cache:', out, flush=True)
PY
        for ((block=first; block<=last; block++)); do
            echo "===== $cat block=$block $(date -Is) ====="
            # The existing importer performs original-source, query, model and generation checks.
            # It also checks a completed segment before skipping it on restart.
            python -u kaggle_import_and_fuse.py --descriptions "$desc" --staged-code "$R/code/original" --category "$cat" --block "$block"
        done
        # Aggregate only this category and its own index range, using the original metric function.
        python - "$R" "$cat" "$first" "$last" <<'PY'
import io, os, sys, zipfile
from pathlib import Path
import pandas as pd
r, cat, first, last = sys.argv[1:]; first, last = int(first), int(last)
work = Path(os.environ['STAGED_WORK'])
sys.path.insert(0, str(Path(r) / 'code' / 'original'))
import run_staged as s
frames = []
for block in range(first, last + 1):
    a, b = s.blocks(cat)[block]
    with zipfile.ZipFile(work / 'staged_exports' / s.segment_name(cat, a, b)) as z:
        assert z.testzip() is None
        f = pd.read_csv(io.BytesIO(z.read('ranks.csv')))
    assert f.query_index.tolist() == list(range(a,b))
    frames.append(f)
f = pd.concat(frames, ignore_index=True)
a, b = s.blocks(cat)[first][0], s.blocks(cat)[last][1]
assert f.query_index.tolist() == list(range(a,b))
metadata = {'query_index','reference_id','target_id','captions'}
rows = [{'category':cat,'start':a,'end':b,'n':len(f),'arm':c,**s.metrics(f[c].tolist())} for c in f.columns if c not in metadata]
for name, data in [('category_ranks.csv', f), ('category_metrics.csv', pd.DataFrame(rows))]:
    dest=work/name; tmp=dest.with_suffix('.tmp.csv'); data.to_csv(tmp,index=False); tmp.replace(dest)
print('CATEGORY COMPLETE', cat, a, b, len(f), work/'category_metrics.csv', flush=True)
PY
    done
    echo "ALL QUEUED FUSION TASKS COMPLETE $(date -Is)"
    echo 'No automatic shutdown. Verify results, then stop the GPU from AutoDL console.'
}

case "${1:-}" in
    check) shift; check_log "$@" ;;
    fusion) shift; fusion_queue "$@" ;;
    *) echo 'Usage: bash cir_tasks.sh check LABEL COMMAND [ARGS...] | fusion'; exit 2 ;;
esac
