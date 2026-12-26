#!/bin/bash
# january_test.sh cis|cat dry|test prepare|track|verdict|remedi|describe|seeds|whole_track|whole_score -- the one test run of prereg_january.md,
# stage by stage; "dry" rehearses it on a training surgery. "track", "remedi" and "whole_track" need a GPU and go through the task pool.
# A stage up to the verdict runs once; a failed descriptive stage may be repeated.
SET=$1; SPLIT=$2; STAGE=$3; W=/workspace/january; H=$MDSAM3_ROOT/scripts/sprint3; LOG=$W/logs_${SPLIT}_$SET; S=$LOG/status.log
export JANUARY_LOCKED_PREREG=$W/prereg_january_locked.md EVAL_WORKERS=${EVAL_WORKERS:-8}
case $SET in
  cis) SOURCE=/workspace/sealed_cholecinstanceseg; CASES="VID14 VID15 VID22 VID29";;
  cat) SOURCE=/workspace/sealed_cataract1k; CASES=$(for n in 5072 5104 5180 5299 5300 5301 5303 5304 5305 5309 5315 5316 5317 5319 5325 5329 5334 5335 5340 5353; do echo CASE$n; done);;
  *) exit 2;;
esac
case $SPLIT in dry) CASES=;; test);; *) exit 2;; esac
if [ $SPLIT = test ]; then
  [ -f "$JANUARY_LOCKED_PREREG" ] || { echo "the test set is closed"; exit 1; }
  (cd $MDSAM3_ROOT && sha256sum -c --quiet scripts/sprint3/january_code_sha256.txt) || { echo "code differs from the locked code"; exit 1; }
  (cd /workspace && xargs -a $W/january_inputs_sha256.txt -d '\n' -n 200 -P 8 bash -c 'printf "%s\n" "$@" | sha256sum -c --quiet' _) || { echo "inputs differ from the locked inputs"; exit 1; }
fi
mkdir -p $LOG; touch $S
after() { grep -q "^$1 ok" $S || { echo "$1 has not finished"; exit 1; }; }
once() { grep -q "^$STAGE " $S && { echo "$STAGE already ran"; exit 1; }; run "$@"; }
repeatable() { grep -q "^$STAGE ok" $S && { echo "$STAGE already ran"; exit 1; }; run "$@"; }
run() { echo "$STAGE started $(date '+%F %T')" >> $S; "$@" > $LOG/$STAGE.log 2>&1 && echo "$STAGE ok $(date '+%F %T')" >> $S || { echo "$STAGE FAILED $(date '+%F %T')" >> $S; exit 1; }; }
prepare() { { [ -z "$CASES" ] || python $H/prepare_january.py $SET $SOURCE /workspace/data/${SET^^} $CASES; } && CUDA_VISIBLE_DEVICES= python - <<END
import sys
sys.path.insert(0, "$H")
import absent_gate as G, confirm_grasp as C
from multimetric_offline import sequence_index
index = sequence_index("$SET$SPLIT", G.SETS["$SET$SPLIT"][0])
C.require_complete("$SET$SPLIT", index)
print(len(index), "segments", {tag: len(s[0]) for tag, s in index.items()})
END
}
track() { $H/january_track.sh $SET $SPLIT p1 && $H/january_track.sh $SET $SPLIT features; }
cd $MDSAM3_ROOT
case $STAGE in
  prepare) once prepare;;
  track) after prepare; once track;;
  verdict) after track; CUDA_VISIBLE_DEVICES= once python $H/confirm_january.py verdict $SET$SPLIT;;
  remedi) after track; repeatable $H/january_track.sh $SET $SPLIT remedi;;
  describe) after verdict; after remedi; CUDA_VISIBLE_DEVICES= repeatable python $H/confirm_january.py describe $SET$SPLIT;;
  seeds) after verdict; CUDA_VISIBLE_DEVICES= repeatable python $H/confirm_january.py seeds $SET$SPLIT;;
  whole_track) [ $SET = cis ] || exit 2; after verdict; repeatable python $H/whole_january.py track cis$SPLIT;;
  whole_score) after whole_track; CUDA_VISIBLE_DEVICES= repeatable python $H/whole_january.py score cis$SPLIT;;
  *) exit 2;;
esac
echo "STAGE_DONE $SET $SPLIT $STAGE"
