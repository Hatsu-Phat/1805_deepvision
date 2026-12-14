#!/usr/bin/env bash
# R0 parts that need no GPU and no token cache: model tables (§7.1) and data checks (§7.3, reads shard indexes on Drive).
set -euo pipefail
source "$(dirname "$0")/c3_env.sh"
need_ram 1000
export CUDA_VISIBLE_DEVICES=""
{ python -m deepvision.c3.r0 model && python -m deepvision.c3.r0 data; } 2>&1 | tee "$LOGS/r0_static.log"
echo C3_R0_STATIC_DONE | tee -a "$LOGS/r0_static.log"
