#!/usr/bin/env bash
# Step 3 (only after R0 step 3 is approved): full fine-tuning of the top-2 encoders on AIGVD-train, seed 0.
# Safe to start again after an incident (same as encsel_step2.sh). Score afterwards with encsel_score.sh.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
RUNS="$HOME/deepvision_runs"
flock "$LOCK" python scripts/run_tests.py tests/test_encsel_metrics.py tests/test_encsel_train.py 2>&1 | tee "$LOGS/tests_step3.log"
for e in ${ENCODERS:?set ENCODERS to the top-2 of report.top_two}; do
  run="encsel_ft_aigvd_${e}_s0"
  ok=0
  for attempt in 1 2 3; do
    if flock "$LOCK" python -m deepvision.encsel.finetune --train-on aigvd --encoders "$e" --seeds 0 2>&1 | tee -a "$LOGS/ft_aigvd_${e}_s0.log"; then
      ok=1
      break
    fi
    [ -e "$RUNS/$run/NONFINITE" ] && break
    echo "WARN $run: attempt $attempt failed"
    sleep 60
  done
  if [ "$ok" = 1 ]; then
    bash scripts/encsel_upload.sh "$run" &
  else
    echo "FAILED $run"
  fi
done
wait
echo STEP3_DONE
