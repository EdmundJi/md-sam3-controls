#!/bin/bash
# Confirmatory Family-2 Runner for CholecTrack20 (GraSP format, sam3 + pods_abs0 ONLY, 2-shard Turbo)
#
# Usage:
#   Safe rehearsal on VID110 (split=dry, never touches test):
#     bash run_ct20_family2_confirm.sh --rehearsal-dry
#
#   Safe full training split (11 train ops, never touches test):
#     bash run_ct20_family2_confirm.sh --run-train
#
#   Locked ONE-TIME confirmatory run on CT20 TEST (ONLY after user approves & locks prereg_ct20.md!):
#     CT20_LOCKED_PREREG=/workspace/md-sam3/docs/council_20261218/prereg_ct20_locked.md \
#       bash run_ct20_family2_confirm.sh --run-locked-test --confirm-prereg-locked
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

if [ "$MODE" = "--rehearsal-dry" ]; then
  OUT=/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_dev/ct20_dry_vid110
  rm -rf "$OUT"
  echo "=== [CT20-F2-REHEARSAL] Running VID110 (split=dry) at $(date) ==="
  $PY -u "$SRC/run_ct20_family2.py" --split dry --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 4 --num-shards 1 --device cuda:0
  echo "=== [CT20-F2-REHEARSAL] DONE at $(date) ==="
  exit 0
fi

if [ "$MODE" = "--run-train-2gpu" ]; then
  OUT=/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_dev/ct20_train
  export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
  echo "=== [CT20-F2-TRAIN-2GPU] Running 11 training surgeries (4 shards across GPU 0 & GPU 1) at $(date) ==="
  CUDA_VISIBLE_DEVICES=0 $PY -u "$SRC/run_ct20_family2.py" --split train --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 2 --shard-idx 0 --num-shards 4 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_train_f2_s0.log" 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 $PY -u "$SRC/run_ct20_family2.py" --split train --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 2 --shard-idx 1 --num-shards 4 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_train_f2_s1.log" 2>&1 &
  P1=$!
  sleep 15
  CUDA_VISIBLE_DEVICES=0 $PY -u "$SRC/run_ct20_family2.py" --split train --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 2 --shard-idx 2 --num-shards 4 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_train_f2_s2.log" 2>&1 &
  P2=$!
  CUDA_VISIBLE_DEVICES=1 $PY -u "$SRC/run_ct20_family2.py" --split train --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 2 --shard-idx 3 --num-shards 4 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_train_f2_s3.log" 2>&1 &
  P3=$!
  wait $P0; wait $P1; wait $P2; wait $P3
  $PY -u "$SRC/run_ct20_family2.py" --split train --methods "$METHODS" --out-root "$OUT" --finalize-only
  date > /root/autodl-tmp/gemini_ipcai/results/for_claude/CT20_TRAIN_FAMILY2_DONE
  echo "=== [CT20-F2-TRAIN-2GPU] ALL DONE at $(date) ==="
  exit 0
fi

if [ "$MODE" = "--run-locked-test-2gpu" ] && [ "$LOCK_FLAG" = "--confirm-prereg-locked" ]; then
  if [ -z "${CT20_LOCKED_PREREG:-}" ] || [ ! -f "$CT20_LOCKED_PREREG" ]; then
    echo "BLOCKED: CT20_LOCKED_PREREG must point to an existing locked preregistration file!"
    exit 1
  fi
  if [ ! -f /workspace/confirm2/logs_preparation_test/status.log ] || ! grep -q '^SET_READY' /workspace/confirm2/logs_preparation_test/status.log; then
    echo "BLOCKED: /workspace/confirm2/logs_preparation_test/status.log missing a line starting with SET_READY!"
    exit 1
  fi
  OUT=/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_confirm/ct20_test
  export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
  echo "=== [CT20-F2-CONFIRM-2GPU] Locked ONE-TIME CT20 TEST (4 shards across GPU 0 & GPU 1, sealed) at $(date) ==="
  CUDA_VISIBLE_DEVICES=0 $PY -u "$SRC/run_ct20_family2.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 2 --shard-idx 0 --num-shards 4 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_test_f2_s0.log" 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 $PY -u "$SRC/run_ct20_family2.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 2 --shard-idx 1 --num-shards 4 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_test_f2_s1.log" 2>&1 &
  P1=$!
  sleep 15
  CUDA_VISIBLE_DEVICES=0 $PY -u "$SRC/run_ct20_family2.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 2 --shard-idx 2 --num-shards 4 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_test_f2_s2.log" 2>&1 &
  P2=$!
  CUDA_VISIBLE_DEVICES=1 $PY -u "$SRC/run_ct20_family2.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 2 --shard-idx 3 --num-shards 4 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_test_f2_s3.log" 2>&1 &
  P3=$!
  wait $P0; wait $P1; wait $P2; wait $P3
  $PY -u "$SRC/run_ct20_family2.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" --finalize-only \
    > "$LOGDIR/ct20_test_f2_finalize_SEALED.log" 2>&1
  date > /root/autodl-tmp/gemini_ipcai/results/for_claude/CT20_TEST_FAMILY2_DONE
  echo "=== [CT20-F2-CONFIRM-2GPU] COMPLETE (SEALED) at $(date) ==="
  exit 0
fi

if [ "$MODE" = "--run-train" ]; then
  OUT=/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_dev/ct20_train
  echo "=== [CT20-F2-TRAIN] Running 11 training surgeries (2-shard GPU) at $(date) ==="
  $PY -u "$SRC/run_ct20_family2.py" --split train --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 4 --shard-idx 0 --num-shards 2 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_train_f2_s0.log" 2>&1 &
  P0=$!
  sleep 15
  $PY -u "$SRC/run_ct20_family2.py" --split train --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 4 --shard-idx 1 --num-shards 2 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_train_f2_s1.log" 2>&1 &
  P1=$!
  wait $P0
  wait $P1
  $PY -u "$SRC/run_ct20_family2.py" --split train --methods "$METHODS" --out-root "$OUT" --finalize-only
  date > /root/autodl-tmp/gemini_ipcai/results/for_claude/CT20_TRAIN_FAMILY2_DONE
  echo "=== [CT20-F2-TRAIN] ALL DONE at $(date) ==="
  exit 0
fi

if [ "$MODE" = "--run-locked-test" ] && [ "$LOCK_FLAG" = "--confirm-prereg-locked" ]; then
  if [ -z "${CT20_LOCKED_PREREG:-}" ] || [ ! -f "$CT20_LOCKED_PREREG" ]; then
    echo "BLOCKED: CT20_LOCKED_PREREG must point to an existing locked preregistration file!"
    exit 1
  fi
  if [ ! -f /workspace/confirm2/logs_preparation_test/status.log ] || ! grep -q '^SET_READY' /workspace/confirm2/logs_preparation_test/status.log; then
    echo "BLOCKED: /workspace/confirm2/logs_preparation_test/status.log missing a line starting with SET_READY!"
    exit 1
  fi
  OUT=/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_confirm/ct20_test
  echo "=== [CT20-F2-CONFIRM] Locked ONE-TIME CT20 TEST (sealed) at $(date) ==="
  $PY -u "$SRC/run_ct20_family2.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 4 --shard-idx 0 --num-shards 2 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_test_f2_s0.log" 2>&1 &
  P0=$!
  sleep 15
  $PY -u "$SRC/run_ct20_family2.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" \
    --batch-size 6 --io-workers 4 --shard-idx 1 --num-shards 2 --skip-finalize --device cuda:0 \
    > "$LOGDIR/ct20_test_f2_s1.log" 2>&1 &
  P1=$!
  wait $P0
  wait $P1
  # Finalize outputs (preds/, class_masks/, object_logs.json, obj_scores.csv) WITHOUT printing summary to stdout!
  $PY -u "$SRC/run_ct20_family2.py" --split test --confirm-prereg-locked --methods "$METHODS" --out-root "$OUT" --finalize-only \
    > "$LOGDIR/ct20_test_f2_finalize_SEALED.log" 2>&1
  date > /root/autodl-tmp/gemini_ipcai/results/for_claude/CT20_TEST_FAMILY2_DONE
  echo "=== [CT20-F2-CONFIRM] COMPLETE (SEALED) at $(date) ==="
  exit 0
fi

echo "BLOCKED: Use --rehearsal-dry | --run-train | --run-locked-test --confirm-prereg-locked (with CT20_LOCKED_PREREG)"
exit 1
