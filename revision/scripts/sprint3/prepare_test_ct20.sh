#!/bin/bash
# prepare_test_ct20.sh trial|test SOURCE GPU_A GPU_B -- before any tracking: prepare the five test surgeries of
# prereg_ct20.md, check that they are complete and that their annotations belong to their images. "test" needs
# CT20_LOCKED_PREREG; "trial" runs the same steps on two training surgeries in a separate folder.
MODE=$1; SOURCE=$2; GPU_A=$3; GPU_B=$4; [ -n "$GPU_B" ] || exit 2
export MDSAM3_ROOT=$(cd "$(dirname "$0")/../.." && pwd); H=$MDSAM3_ROOT/scripts/sprint3
case $MODE in
  test) D=/workspace/data/CT20; SPLIT=test_gt; ON_A="VID06 VID07 VID39"; ON_B="VID92 VID111"; SEGMENTS=20;;
  trial) D=$MDSAM3_ROOT/trial_preparation; SPLIT=train_gt; ON_A=VID110; ON_B=VID23; SEGMENTS=6;;
  *) exit 2;;
esac
if [ $MODE = test ] && [ ! -f "$CT20_LOCKED_PREREG" ]; then echo "test set is closed"; exit 1; fi
export PYTHONPATH=/workspace/SAM3-DMS:$MDSAM3_ROOT/scripts:$MDSAM3_ROOT:$H OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY=/workspace/.venvs/mdsam3-verify/bin/python; M=/workspace/models/facebook/sam3/sam3.pt; L=$MDSAM3_ROOT/logs_preparation_$MODE; S=$L/status.log
for v in $ON_A $ON_B; do [ -e $D/frames/$v ] && { echo "$v is already prepared"; exit 1; }; done
[ -e $S ] && { echo "$S exists"; exit 1; }
mkdir -p $L; cd $H
fail() { echo "$1 FAILED" >> $S; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU_A $PY prepare_cholectrack20.py $SOURCE $D $ON_A > $L/a.log 2>&1 & A=$!
CUDA_VISIBLE_DEVICES=$GPU_B $PY prepare_cholectrack20.py $SOURCE $D $ON_B > $L/b.log 2>&1 & B=$!
wait $A; A_FAILED=$?; wait $B; B_FAILED=$?
[ $A_FAILED = 0 ] && [ $B_FAILED = 0 ] || fail prepare
CUDA_VISIBLE_DEVICES= $PY check_prepared_ct20.py $SOURCE $D $SPLIT $SEGMENTS $ON_A $ON_B > $L/complete.log 2>&1 || fail completeness
(cd $MDSAM3_ROOT && CUDA_VISIBLE_DEVICES=$GPU_A $PY src/detector_probe.py --dataset ct20 --data-root $D --split $SPLIT --model-path $M --output-dir $L/probe --threshold 0.05 --presence-once) > $L/probe.log 2>&1 || fail probe
CUDA_VISIBLE_DEVICES= $PY alignment_check.py $L/probe $SPLIT $D > $L/align.log 2>&1 || fail alignment
grep -q "segments $SEGMENTS ALIGNED" $L/align.log || fail alignment
echo "SET_READY $(date +%T)" >> $S
