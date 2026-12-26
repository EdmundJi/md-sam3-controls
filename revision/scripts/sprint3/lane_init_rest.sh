#!/bin/bash
# lane_init_rest.sh GPU -- the GraSP and CholecTrack20 parts of batch 14 on one GPU.
export CUDA_VISIBLE_DEVICES=$1; C=/workspace/initexp; . $C/env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 EVAL_WORKERS=6; L=$C/logs; S=$L/status_rest.log; : > $S; cd $C/scripts/sprint3
step() { local n=$1; shift; "$@" > $L/$n.log 2>&1 && echo "$n ok $(date +%T)" >> $S || { echo "$n FAILED" >> $S; exit 1; }; }
reuse_gt() { for a in P1 VM50Q; do for g in "" _Gate3c8h; do src=${1}_$a$g; [ $a = P1 ] && src=${1}_P1cm$g; ln -sfn /workspace/results/ipcai/$src /workspace/results/ipcai/${1}_${a}_Igt$g; done; done; }
until grep -q '^ *"ct20train"' $L/timing.log; do pgrep -f "^/workspace/.venvs/mdsam3-verify/bin/python stream_timing.py" > /dev/null || break; sleep 3; done
export INIT_EVERY=5; d=grasptrain; reuse_gt GRASPtr
step masks_$d $PY init_prompts.py masks $d; step heads_$d $PY init_prompts.py heads $d
step track_grasp_a $PY init_tracking.py $d box click
step track_grasp_b $PY init_tracking.py $d box20 auto
step gate_$d $PY init_eval.py gate $d box box20 click auto; INIT_EVERY=1 SEQ_EVERY=5 step score_$d $PY init_eval.py score $d gt box box20 click auto
export INIT_EVERY=3; d=ct20train; reuse_gt CT20tr
step masks_$d $PY init_prompts.py masks $d; step heads_$d $PY init_prompts.py heads $d
step track_$d $PY init_tracking.py $d box20 click auto
step gate_$d $PY init_eval.py gate $d box20 click auto; INIT_EVERY=1 SEQ_EVERY=3 step score_$d $PY init_eval.py score $d gt box20 click auto
echo LANE_DONE >> $S
