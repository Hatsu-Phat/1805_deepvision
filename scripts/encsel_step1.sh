#!/usr/bin/env bash
# Step 1: frozen features (one lock per set, so other jobs can run in between), then the probe heads.
# SETS="..." overrides the sets; ENCODERS="..." the encoders; TRAIN_ON="vif aigvd" the probe training sets.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
ENC=${ENCODERS:-clip_b16 xclip_b16 dinov2_b14 vit_b16}
for s in ${SETS:-vif_train vif_test aigvd_int aigvd_full_t2 aigvd_full_t1}; do
  flock "$LOCK" python -m deepvision.encsel.extract --sets "$s" --encoders $ENC 2>&1 | tee -a "$LOGS/extract_$s.log"
done
for t in ${TRAIN_ON:-vif}; do
  flock "$LOCK" python -m deepvision.encsel.probe --train-on "$t" --encoders $ENC 2>&1 | tee -a "$LOGS/probe_$t.log"
done
echo STEP1_DONE
