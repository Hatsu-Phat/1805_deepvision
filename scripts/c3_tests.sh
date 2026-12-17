#!/usr/bin/env bash
# C3 unit tests on the CPU (no GPU lock needed: CUDA hidden), then the two pretrained encoders against the libraries.
#   bash scripts/c3_tests.sh            -> ~/deepvision_runs/c3_logs/tests.log, ends with C3_TESTS_DONE
set -euo pipefail
source "$(dirname "$0")/c3_env.sh"
need_ram 1500
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
{ nice -n 10 python scripts/run_tests.py tests/test_c3.py tests/test_c3_env.py && nice -n 10 python tests/test_c3_encoder.py vit_b16 clip_b16; } 2>&1 | tee "$LOGS/tests.log"
echo C3_TESTS_DONE | tee -a "$LOGS/tests.log"
