#!/usr/bin/env bash
# Step 2 (R0 approved 2026-12-10): full fine-tuning on ViF, one lock per run. SEEDS / ENCODERS override.
# Safe to start again after an incident: finished runs are skipped, unfinished ones resume from ckpt/last.pt.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
RUNS="$HOME/deepvision_runs"
flock "$LOCK" python scripts/run_tests.py tests/test_encsel_metrics.py tests/test_encsel_train.py 2>&1 | tee "$LOGS/tests_step2.log"
for s in ${SEEDS:-0 1 2}; do
  for e in ${ENCODERS:-clip_b16 xclip_b16 dinov2_b14 vit_b16}; do
    run="encsel_ft_vif_${e}_s$s"
    ok=0
    for attempt in 1 2 3; do
      if flock "$LOCK" python -m deepvision.encsel.finetune --train-on vif --encoders "$e" --seeds "$s" 2>&1 | tee -a "$LOGS/ft_vif_${e}_s$s.log"; then
        ok=1
        break
      fi
      [ -e "$RUNS/$run/NONFINITE" ] && break
      echo "WARN $run: attempt $attempt failed"
      sleep 60
    done
    if [ "$ok" = 1 ]; then
      bash scripts/encsel_upload.sh "$run" &  # does not hold up the next run
    else
      echo "FAILED $run"
    fi
  done
done
wait
echo STEP2_DONE
