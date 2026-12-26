#!/bin/bash
# lane_init.sh small|grasp GPU -- batch 14 (first appearance without the ground-truth mask), one lane per GPU.
LANE=$1; export CUDA_VISIBLE_DEVICES=$2; C=/workspace/initexp; . $C/env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 EVAL_WORKERS=6; L=$C/logs; S=$L/status_$LANE.log; : > $S; cd $C/scripts/sprint3
step() { local n=$1; shift; "$@" > $L/$n.log 2>&1 && echo "$n ok $(date +%T)" >> $S || { echo "$n FAILED" >> $S; exit 1; }; }
base() { until grep -q "^BASE" $L/base_$1.log; do sleep 5; done; }
prepare() { base $1; [ -f $C/inits/$1/quality.json ] || step masks_$1 $PY init_prompts.py masks $1; step heads_$1 $PY init_prompts.py heads $1; }
reuse_gt() { for a in P1 VM50Q; do for g in "" _Gate3c8h; do src=${1}_$a$g; [ $a = P1 ] && src=${1}_P1cm$g; ln -sfn /workspace/results/ipcai/$src /workspace/results/ipcai/${1}_${a}_Igt$g; done; done; }
if [ $LANE = small ]; then
  for d in cholecdev ev17train sardev; do
    prepare $d; step track_$d $PY init_tracking.py $d gt box box20 click auto
    step gate_$d $PY init_eval.py gate $d gt box box20 click auto; step score_$d $PY init_eval.py score $d gt box box20 click auto
  done
  export INIT_EVERY=3; d=ct20train; prepare $d; reuse_gt CT20tr; step track_$d $PY init_tracking.py $d box20 click auto
  step gate_$d $PY init_eval.py gate $d box20 click auto; INIT_EVERY=1 SEQ_EVERY=3 step score_$d $PY init_eval.py score $d gt box20 click auto
  export INIT_EVERY=5; until [ -f $L/heads_grasptrain.log ] && grep -q "^HEADS" $L/heads_grasptrain.log; do sleep 5; done
  step track_grasp_auto $PY init_tracking.py grasptrain auto; step gate_grasp_auto $PY init_eval.py gate grasptrain auto
else
  export INIT_EVERY=5; d=grasptrain; prepare $d; reuse_gt GRASPtr
  step track_grasp_a $PY init_tracking.py $d box click; step track_grasp_b $PY init_tracking.py $d box20
  step gate_grasp $PY init_eval.py gate $d box click box20
  until grep -q "gate_grasp_auto\|FAILED" $L/status_small.log; do sleep 5; done
  INIT_EVERY=1 SEQ_EVERY=5 step score_$d $PY init_eval.py score $d gt box box20 click auto
fi
echo LANE_DONE >> $S
