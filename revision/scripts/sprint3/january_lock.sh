#!/bin/bash
# january_lock.sh code|inputs -- fingerprints for january_test.sh. "code" runs in the repository, "inputs" on the server after the training
# runs are finished and prereg_january_locked.md is in place.
set -eo pipefail
case $1 in
  code)
    cd "$(dirname "$0")/../.."
    find src scripts configs -type f \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" \) -not -name "._*" -not -path "*/__pycache__/*" | LC_ALL=C sort | xargs shasum -a 256 > scripts/sprint3/january_code_sha256.txt
    wc -l scripts/sprint3/january_code_sha256.txt;;
  inputs)
    cd /workspace
    { find SAM3-DMS/ -name "*.py" -not -path "*/__pycache__/*"; echo models/facebook/sam3/sam3.pt; echo january/prereg_january_locked.md
      for p in CIStr CATtr; do find results/ipcai/PROBE_$p results/ipcai/${p}_keepFeat/features results/ipcai/${p}_P1cm/{class_masks,object_logs.json,preds} -type f; done
      find data/CIS data/CAT -type f \( -path "*/VID01/*" -o -path "*/VID12/*" -o -path "*/VID18/*" -o -path "*/VID23/*" -o -path "*/VID25/*" -o -path "*/VID26/*" -o -path "*/VID27/*" -o -path "*/VID35/*" -o -path "*/VID43/*" -o -path "*/VID48/*" -o -path "*/VID52/*" -o -path "*/CASE501[34567]/*" -o -path "*/CASE5032/*" -o -path "*/CASE5051/*" -o -path "*/CASE505[78]/*" -o -path "*/CASE5063/*" \)
    } | LC_ALL=C sort | tr '\n' '\0' | xargs -0 -P 16 -n 200 sha256sum | LC_ALL=C sort -k2 > january/january_inputs_sha256.txt
    for part in SAM3-DMS models/facebook/sam3/sam3.pt january/prereg_january_locked.md data/CIS data/CAT results/ipcai/{PROBE_CIStr,CIStr_keepFeat,CIStr_P1cm,PROBE_CATtr,CATtr_keepFeat,CATtr_P1cm}; do
      n=$(grep -c "  $part" january/january_inputs_sha256.txt) || { echo "nothing listed for $part"; exit 1; }; echo "$n $part"
    done;;
  *) exit 2;;
esac
