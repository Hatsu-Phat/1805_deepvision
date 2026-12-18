#!/usr/bin/env bash
# Second GPU R0 run (18/12), after the first one (scripts/c3_r0_gpu.sh, 17/12) passed cache + overfit and ran out of
# memory in the smoke epoch (the pair forwards ran the whole head: ~11 GiB of activations at batch 32 > the 7.74 GiB
# per-process cap; now each pair runs only its branch, ~5.8 GiB [CPU estimate]):
#   1. r0 smoke   : 1 epoch of A0 on the 500-video sample cache left by the first run (~/deepvision_cache/c3_r0, bf16
#                   tokens: enough to test the training mechanics);
#   2. fp32 check : cache 32 ViF keys with the new default --precision fp32 into ~/deepvision_cache/c3_r0_fp32 and run
#                   r0 cache on them (cached = recomputed fp32 tokens; bf16 vs fp32 cosine quantiles);
#   3. on success : remove both sample caches and the smoke run's checkpoints.
#   bash scripts/c3_r0_smoke.sh   -> ~/deepvision_runs/c3_r0/r0_smoke.log, ends with C3_R0_SMOKE_DONE
set -euo pipefail
source "$(dirname "$0")/c3_env.sh"
CACHE="$HOME/deepvision_cache/c3_r0"
CACHE32="$HOME/deepvision_cache/c3_r0_fp32"
OUT="$HOME/deepvision_runs/c3_r0"
SMOKE="$HOME/deepvision_runs/c3_r0_smoke_vit_b16_vif"
mkdir -p "$OUT/fp32"
[ -d "$CACHE/vit_b16/vif_train" ] || { echo "no sample cache in $CACHE: run scripts/c3_r0_gpu.sh"; exit 1; }
export -f need_ram
flock "$LOCK" bash -c "
  set -euo pipefail
  need_ram 2500
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv
  git --no-pager log -1 --format='commit %H'
  rm -rf '$SMOKE'
  python -m deepvision.c3.r0 smoke --cache '$CACHE' --epochs 1 --out '$OUT'
  python -m deepvision.c3.cache --encoder vit_b16 --sets vif_train --sample 32 --precision fp32 --out '$CACHE32'
  python -m deepvision.c3.r0 cache --cache '$CACHE32' --n 32 --out '$OUT/fp32'
" 2>&1 | tee "$OUT/r0_smoke.log"
rm -rf "$CACHE" "$CACHE32" "$SMOKE/ckpt"
echo "sample caches and smoke checkpoints removed" | tee -a "$OUT/r0_smoke.log"
echo C3_R0_SMOKE_DONE | tee -a "$OUT/r0_smoke.log"
