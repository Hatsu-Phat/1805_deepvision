#!/usr/bin/env bash
# Copy one run (results and best checkpoint) to Drive and verify it. Exit 1 if either step fails.
set -uo pipefail
source "$(dirname "$0")/encsel_env.sh"
run=$1
if flock "$HOME/deepvision_runs/.upload.lock" bash -c '
    nice -n 10 rclone copy "$1" "gdrive:DeepVision/runs/$2" --transfers 2 --exclude "ckpt/last.pt*" &&
    nice -n 10 rclone check "$1" "gdrive:DeepVision/runs/$2" --one-way --exclude "ckpt/last.pt*"
  ' _ "$HOME/deepvision_runs/$run" "$run" >> "$LOGS/upload_ft.log" 2>&1; then
  echo "uploaded and checked $run" >> "$LOGS/upload_ft.log"
else
  echo "WARN upload $run failed, nothing deleted" | tee -a "$LOGS/upload_ft.log"
  exit 1
fi
