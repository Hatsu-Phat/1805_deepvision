# sourced by the encsel_*.sh scripts
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=src HF_HOME="$HOME/deepvision_cache/hf" TORCH_HOME="$HOME/deepvision_cache/torch" PYTHONUNBUFFERED=1
LOCK="$HOME/deepvision_runs/.gpu.lock"
LOGS="$HOME/deepvision_runs/encsel_logs"
mkdir -p "$LOGS"
