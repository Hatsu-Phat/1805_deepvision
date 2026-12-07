#!/usr/bin/env bash
# All encoder-selection tests, under the shared GPU lock.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
flock "$LOCK" python scripts/run_tests.py tests/test_encsel_metrics.py tests/test_encsel_train.py tests/test_encsel_models.py 2>&1 | tee "$LOGS/tests.log"
