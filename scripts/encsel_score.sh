#!/usr/bin/env bash
# Score every finished fine-tuned checkpoint, one pass per set (one lock per set). A checkpoint is deleted only once
# its run has all six sets and the run folder (checkpoint included) is on Drive and passes rclone check.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
for s in ${SETS:-vif_val aigvd_val vif_test aigvd_int aigvd_full_t2 aigvd_full_t1}; do
  flock "$LOCK" python -m deepvision.encsel.score --sets "$s" 2>&1 | tee -a "$LOGS/score_$s.log"
done
for d in "$HOME"/deepvision_runs/encsel_ft_*; do
  [ -f "$d/ckpt/best.pt" ] || continue
  python -c 'import json,sys; need={"vif_val","aigvd_val","vif_test","aigvd_int","aigvd_full_t2","aigvd_full_t1"}; sys.exit(not need <= set(json.load(open(sys.argv[1]))["sets"]))' "$d/final.json" || continue
  if bash scripts/encsel_upload.sh "${d##*/}"; then
    rm "$d/ckpt/best.pt"
  fi
done
echo SCORE_DONE
