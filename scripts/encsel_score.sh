#!/usr/bin/env bash
# Score every finished fine-tuned checkpoint, one pass per set (one lock per set).
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
for s in ${SETS:-vif_val vif_test aigvd_int aigvd_full_t2 aigvd_full_t1}; do
  flock "$LOCK" python -m deepvision.encsel.score --sets "$s" 2>&1 | tee -a "$LOGS/score_$s.log"
done
echo SCORE_DONE
