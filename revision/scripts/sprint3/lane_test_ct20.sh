#!/bin/bash
# lane_test_ct20.sh SOURCE -- the one test run of prereg_ct20_locked.md: fingerprints, preparation, family 1, verdict, backup.
SOURCE=$1; C=$(cd "$(dirname "$0")/../.." && pwd); S=$C/test_status.log; B=/root/autodl-fs/backup_20261222
[ -d "$SOURCE" ] && [ ! -e $S ] || { echo "no source or already started"; exit 1; }
export CT20_LOCKED_PREREG=$C/prereg_ct20_locked.md
stop() { echo "$1 FAILED" >> $S; exit 1; }
sha256sum -c --quiet $C/ct20_code_sha256.txt > $C/hash_check.log 2>&1 || stop hashes
echo "hashes ok $(date +%T)" >> $S
bash $C/scripts/sprint3/prepare_test_ct20.sh test $SOURCE 0 1 || stop preparation
echo "SET_READY $(date +%T)" >> $S
bash $C/scripts/sprint3/run_confirm_ct20.sh test 0 1
grep -q READY_FOR_VERDICT $C/logs_test/status.log || stop run
. $C/env.sh; cd $C/scripts/sprint3
CUDA_VISIBLE_DEVICES= EVAL_WORKERS=8 $PY confirm_grasp.py verdict ct20test > $C/logs_test/verdict.json 2> $C/logs_test/verdict.err || stop verdict
echo "verdict ok $(date +%T)" >> $S
tar -cf $B/ct20_test_family1.tar --exclude="*keepFeat*" -C /workspace/results/ipcai $(ls /workspace/results/ipcai | grep "^CT20te_\|^PROBE_ct20te" | grep -v keepFeat) -C $C logs_test logs_preparation_test prereg_ct20_locked.md ct20_code_sha256.txt && echo "backup ok" >> $S
echo TEST_DONE >> $S
