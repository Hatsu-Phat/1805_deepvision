#!/usr/bin/env bash
# R0 parts that need the GPU (R0-C1 review 16/12; short job, queued on the GPU lock). Run from a worktree of
# feature/c3-model (not from ~/1805_deepvision, where the baseline jobs run):   bash scripts/c3_r0_gpu.sh
#   1. cache a label-balanced sample of 500 ViF keys (original + the 5 training variants) into ~/deepvision_cache/c3_r0
#      (streams the ViF variant shards from Drive, ~8 GiB read, ~1.3 GiB of tokens kept);
#   2. r0 cache   : cached tokens = recomputed tokens, bf16 vs fp32 tokens, preprocessing = encoder config;
#   3. r0 overfit : 64 real cached clips, train AUROC > 0.99;
#   4. r0 smoke   : 1 epoch of A0 on the sample (pairs, balance, checkpoint, metrics, VRAM);
#   5. on success: remove the sample cache and the smoke checkpoint (kept on failure, to look at).
# Results: ~/deepvision_runs/c3_r0/c3_r0_{cache,overfit,smoke}.json, log ~/deepvision_runs/c3_r0/r0_gpu.log.
# The full cache waits until the baseline seed runs are finished (review 16/12).
set -euo pipefail
source "$(dirname "$0")/c3_env.sh"
CACHE="$HOME/deepvision_cache/c3_r0"
OUT="$HOME/deepvision_runs/c3_r0"
mkdir -p "$OUT"
export -f need_ram
flock "$LOCK" bash -c "
  set -euo pipefail
  need_ram 2500
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv
  git --no-pager log -1 --format='commit %H'
  python -m deepvision.c3.cache --encoder vit_b16 --group vif --sample 500 --precision fp32 --out '$CACHE'
  du -sh '$CACHE'
  python -m deepvision.c3.r0 cache --cache '$CACHE' --n 32 --out '$OUT'
  python -m deepvision.c3.r0 overfit --cache '$CACHE' --out '$OUT'
  python -m deepvision.c3.r0 smoke --cache '$CACHE' --epochs 1 --out '$OUT'
" 2>&1 | tee "$OUT/r0_gpu.log"
rm -rf "$CACHE" "$HOME/deepvision_runs/c3_r0_smoke_vit_b16_vif/ckpt"
echo "sample cache and smoke checkpoint removed" | tee -a "$OUT/r0_gpu.log"
echo C3_R0_GPU_DONE | tee -a "$OUT/r0_gpu.log"
