#!/bin/bash
# january_track.sh cis|cat train|dry|test p1|features|probe|remedi -- one GPU step of prereg_january.md, run through the task pool.
SET=$1; SPLIT=$2; STEP=$3; ROOT=/workspace/data/${SET^^}
case $SPLIT in train) P=${SET^^}tr;; dry) P=${SET^^}dry;; test) P=${SET^^}te; [ -f "$JANUARY_LOCKED_PREREG" ] || { echo "test set is closed"; exit 1; };; *) exit 2;; esac
R=/workspace/results/ipcai; M=/workspace/models/facebook/sam3/sam3.pt
infer() { python ${RUNNER:-src/inference_extra.py} --dataset $SET --data-root $ROOT --split $2 --model-path $M --output-dir $R/$1 --seed 1 --device cuda --config C2 --tau-rel -1 --save-preds "${@:3}"; }
fresh() { [ ! -e $R/$1 ] || { echo "$1 exists"; exit 1; }; }
case $STEP in
  p1) fresh ${P}_P1cm; infer ${P}_P1cm $SPLIT --first-appearance --save-class-masks;;
  features) fresh ${P}_keepFeat; infer ${P}_keepFeat ${SPLIT}_gt --save-features;;
  probe) fresh PROBE_${P}_once; python src/detector_probe.py --dataset $SET --data-root $ROOT --split ${SPLIT}_gt --model-path $M --output-dir $R/PROBE_${P}_once --threshold 0.05 --presence-once &&
         python scripts/sprint3/double_presence.py $R/PROBE_${P}_once $R/PROBE_$P;;
  remedi) fresh ${P}_REMEDI; RUNNER=scripts/sprint3/remedi_track.py REMEDI_MEMORY=rm_om REMEDI_SLOTS=7 infer ${P}_REMEDI $SPLIT --first-appearance --save-class-masks &&
          python scripts/sprint3/remedi_identity.py $R/${P}_REMEDI $R/${P}_REMEDI_fused --no-reid;;
  *) exit 2;;
esac && echo STEP_DONE
