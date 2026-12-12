#!/usr/bin/env bash
# Step 3 pre-run record: config, data and one AIGVD-train epoch per encoder (weights thrown away), one lock each.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
flock "$LOCK" python scripts/run_tests.py tests/test_encsel_metrics.py tests/test_encsel_train.py 2>&1 | tee "$LOGS/tests_step3.log"
stages="config data epoch"
for e in ${ENCODERS:?set ENCODERS to the top-2 of report.top_two}; do
  flock "$LOCK" python -m deepvision.encsel.r0 --train-on aigvd --stages $stages --encoders "$e" 2>&1 | tee -a "$LOGS/r0_step3_$e.log"
  stages="config epoch"
done
echo R0_STEP3_DONE
