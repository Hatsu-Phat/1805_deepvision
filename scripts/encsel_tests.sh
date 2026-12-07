#!/usr/bin/env bash
# All encoder-selection tests, under the shared GPU lock. ENCODERS="..." limits the pretrained-model tests.
set -euo pipefail
source "$(dirname "$0")/encsel_env.sh"
ENC=${ENCODERS:-clip_b16 xclip_b16 dinov2_b14 vit_b16}
flock "$LOCK" bash -c "python scripts/run_tests.py tests/test_encsel_metrics.py tests/test_encsel_train.py && python tests/test_encsel_models.py $ENC" 2>&1 | tee "$LOGS/tests.log"
echo TESTS_DONE
