#!/bin/bash
# Confirmatory Family-2 Runner for GraSP Test Set (sam3 + pods_abs0 ONLY, 2-shard Turbo on GPU 1)
#
# Usage:
#   Rehearsal on 2 TRAIN segments ONLY (safe, never reads test):
#     bash run_grasp_family2_confirm.sh --rehearsal-train
#
#   Locked ONE-TIME confirmatory run on GraSP TEST (ONLY after user approves & locks prereg_grasp.md!):
#     bash run_grasp_family2_confirm.sh --run-locked-test --confirm-prereg-locked
set -euo pipefail

MODE="${1:-}"
LOCK_FLAG="${2:-}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/root/autodl-tmp/gemini_ipcai/.venv/bin/python
SRC=/root/autodl-tmp/gemini_ipcai/src_exp
LOGDIR=/root/autodl-tmp/gemini_ipcai/logs
METHODS="sam3,pods_abs0"

if [ "$MODE" = "--rehearsal-train" ]; then
  OUT=/root/autodl-tmp/gemini_ipcai/tmp_rehearsal_f2
  rm -rf "$OUT"
  echo "=== [FAMILY2-REHEARSAL] Running 2-shard timing & parity rehearsal on TRAIN segs (CASE001_s00, CASE001_s01) ==="
  $PY -u -c "
import os, sys, time, json
sys.path.insert(0, '$SRC')
import run_grasp_p1 as rg
# Monkey-patch grasp_sequences_exact to return ONLY first 2 TRAIN segments for fast rehearsal
_orig = rg.grasp_sequences_exact
def _two_train(root, split='train'):
    assert split == 'train', 'REHEARSAL MUST NEVER READ TEST!'
    return _orig(root, 'train')[:2]
rg.grasp_sequences_exact = _two_train
sys.argv = ['run_grasp_p1.py', '--split', 'train', '--methods', '$METHODS', '--out-root', '$OUT',
            '--batch-size', '6', '--io-workers', '4', '--shard-idx', '0', '--num-shards', '2',
            '--skip-finalize', '--device', 'cuda:0']
t0 = time.perf_counter()
rg.main()
print(f'[REHEARSAL-S0] elapsed={time.perf_counter()-t0:.2f}s', flush=True)
" > "$LOGDIR/rehearsal_f2_s0.log" 2>&1 &
  P0=$!
  sleep 10
  $PY -u -c "
import os, sys, time
sys.path.insert(0, '$SRC')
import run_grasp_p1 as rg
_orig = rg.grasp_sequences_exact
def _two_train(root, split='train'):
    assert split == 'train', 'REHEARSAL MUST NEVER READ TEST!'
    return _orig(root, 'train')[:2]
rg.grasp_sequences_exact = _two_train
sys.argv = ['run_grasp_p1.py', '--split', 'train', '--methods', '$METHODS', '--out-root', '$OUT',
            '--batch-size', '6', '--io-workers', '4', '--shard-idx', '1', '--num-shards', '2',
            '--skip-finalize', '--device', 'cuda:0']
t0 = time.perf_counter()
rg.main()
print(f'[REHEARSAL-S1] elapsed={time.perf_counter()-t0:.2f}s', flush=True)
" > "$LOGDIR/rehearsal_f2_s1.log" 2>&1 &
  P1=$!
  T_START=$(date +%s)
  wait $P0
  wait $P1
  T_END=$(date +%s)
  echo "=== [FAMILY2-REHEARSAL] Both shards done in $((T_END - T_START))s wall-clock (2 segments) ==="
  cat "$LOGDIR/rehearsal_f2_s0.log" "$LOGDIR/rehearsal_f2_s1.log"
  # Verify bit-exact parity against full grasp_train outputs!
  $PY -u -c "
import json
for m in ['sam3', 'pods_abs0']:
    for st in ['CASE001_s00', 'CASE001_s01']:
        a = json.load(open(f'/root/autodl-tmp/gemini_ipcai/tmp_rehearsal_f2/{m}/_seq_cache/{st}.json'))['per_video']
        b = json.load(open(f'/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_dev/grasp_train/{m}/_seq_cache/{st}.json'))['per_video']
        assert a['false_presence'] == b['false_presence'] and a['visible_errors'] == b['visible_errors'], (m, st, a, b)
        print(f'  PARITY OK: {m:12s} {st}: FP={a[\"false_presence\"]} Vis={a[\"visible_errors\"]}')
"
  rm -rf "$OUT"
  exit 0
fi

if [ "$MODE" = "--run-locked-test" ] && [ "$LOCK_FLAG" = "--confirm-prereg-locked" ]; then
  OUT=/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_confirm/grasp_test
  echo "=== [FAMILY2-CONFIRM] Locked ONE-TIME GraSP TEST run starting at $(date) ==="
  $PY -u "$SRC/run_grasp_p1.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 4 --shard-idx 0 --num-shards 2 --skip-finalize --device cuda:0 \
    > "$LOGDIR/grasp_test_f2_s0.log" 2>&1 &
  P0=$!
  sleep 20
  $PY -u "$SRC/run_grasp_p1.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 4 --shard-idx 1 --num-shards 2 --skip-finalize --device cuda:0 \
    > "$LOGDIR/grasp_test_f2_s1.log" 2>&1 &
  P1=$!
  wait $P0
  wait $P1
  echo "=== [FAMILY2-CONFIRM] Finalizing GraSP TEST outputs at $(date) ==="
  $PY -u "$SRC/run_grasp_p1.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" --finalize-only
  date > /root/autodl-tmp/gemini_ipcai/results/for_claude/GRASP_TEST_FAMILY2_DONE
  echo "=== [FAMILY2-CONFIRM] COMPLETE at $(date) ==="
  exit 0
fi

echo "BLOCKED: Use --rehearsal-train (safe) OR --run-locked-test --confirm-prereg-locked (ONLY after user approves prereg_grasp.md!)."
exit 1
