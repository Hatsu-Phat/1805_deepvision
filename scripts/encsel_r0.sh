#!/usr/bin/env bash
# Gate R0: built configuration, data checks, overfit, one ViF epoch, cost. One lock per encoder.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
for e in ${ENCODERS:-clip_b16 xclip_b16 dinov2_b14 vit_b16}; do
  flock "$LOCK" python -m deepvision.encsel.r0 --encoders "$e" 2>&1 | tee -a "$LOGS/r0_$e.log"
done
echo R0_DONE
