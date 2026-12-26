#!/bin/bash
# run_confirm_ct20.sh dry|test GPU_A GPU_B -- prereg_ct20.md, from a self-contained copy of the repository.
# "test" needs CT20_LOCKED_PREREG. Finished runs are never overwritten.
SPLIT=$1; GPU_A=$2; GPU_B=$3; [ -n "$GPU_B" ] || exit 2
case $SPLIT in dry) SET=ct20dry; P=CT20dry; PROBE=PROBE_ct20dry_once;; test) SET=ct20test; P=CT20te; PROBE=PROBE_ct20te_once;; *) exit 2;; esac
if [ $SPLIT = test ] && [ ! -f "$CT20_LOCKED_PREREG" ]; then echo "test set is closed"; exit 1; fi
export MDSAM3_ROOT=$(cd "$(dirname "$0")/../.." && pwd); H=$MDSAM3_ROOT/scripts/sprint3
if [ $SPLIT = test ] && ! grep -qs "^SET_READY" $MDSAM3_ROOT/logs_preparation_test/status.log; then echo "test set is not ready"; exit 1; fi
export PYTHONPATH=/workspace/SAM3-DMS:$MDSAM3_ROOT/scripts:$MDSAM3_ROOT:$H OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY=/workspace/.venvs/mdsam3-verify/bin/python; R=/workspace/results/ipcai; M=/workspace/models/facebook/sam3/sam3.pt
L=$MDSAM3_ROOT/logs_$SPLIT; S=$L/status.log
ls -d $R/${P}_* >/dev/null 2>&1 && { echo "outputs of an earlier run exist"; exit 1; }
mkdir -p $L; : > $S
step() { local n=$1; shift; "$@" > $L/$n.log 2>&1 && echo "$n ok $(date +%T)" >> $S || { echo "$n FAILED" >> $S; return 1; }; }
infer() { local n=$1; shift; (cd $MDSAM3_ROOT && $PY src/inference_extra.py --model-path $M --output-dir $R/$n --seed 1 --device cuda --dataset ct20 --data-root /workspace/data/CT20 "$@"); }
probe() { (cd $MDSAM3_ROOT && $PY src/detector_probe.py --dataset ct20 --data-root /workspace/data/CT20 --split ${SPLIT}_gt --model-path $M --output-dir $R/$PROBE --threshold 0.05 --presence-once); }
cpu() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${T:-2} MKL_NUM_THREADS=${T:-2} OPENBLAS_NUM_THREADS=${T:-2} EVAL_WORKERS=5 G3_COST=8 "$@"; }
C2="--config C2 --tau-rel -1 --save-preds"; cd $H
whole_video_runs() {
  export CUDA_VISIBLE_DEVICES=$GPU_A
  step p1 infer ${P}_P1cm --split $SPLIT $C2 --first-appearance --save-class-masks || return 1
  step q50 infer ${P}_P1Q50cm --split $SPLIT --config C2-quant --prune-rate 0.5 --save-preds --first-appearance --save-class-masks
}
closed_loop_runs() {
  export CUDA_VISIBLE_DEVICES=$GPU_B
  step features infer ${P}_keepFeat --split ${SPLIT}_gt $C2 --save-features || return 1
  step probe probe || return 1
  step heads cpu $PY confirm_grasp.py heads $SET || return 1
  step closed_loop $PY verified_memory.py $SET VM50 VM50Q
}
whole_video_runs & closed_loop_runs & wait
grep -q FAILED $S && exit 1
for a in P1cm P1Q50cm VM50 VM50Q; do step gate_$a cpu $PY confirm_grasp.py gate $SET $a & done; wait
grep -q FAILED $S && exit 1
for a in P1cm P1Q50cm; do step controls_$a cpu $PY confirm_grasp.py controls $SET $a & done; wait
grep -q FAILED $S && exit 1
step random cpu $PY random_withdraw.py $SET /workspace/data/CT20 ${P}_P1cm ${P}_VM50Q ${P}_VM50Q_Gate3c8h || exit 1
echo READY_FOR_VERDICT >> $S
