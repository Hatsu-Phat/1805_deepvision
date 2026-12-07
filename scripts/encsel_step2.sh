#!/usr/bin/env bash
# Step 2 (after R0 approval): full fine-tuning on ViF, one lock per run. SEEDS / ENCODERS override.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
for s in ${SEEDS:-0 1 2}; do
  for e in ${ENCODERS:-clip_b16 xclip_b16 dinov2_b14 vit_b16}; do
    flock "$LOCK" python -m deepvision.encsel.finetune --train-on vif --encoders "$e" --seeds "$s" 2>&1 | tee -a "$LOGS/ft_vif_${e}_s$s.log"
  done
done
echo STEP2_DONE
