# sourced by the c3_*.sh scripts
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=src HF_HOME="$HOME/deepvision_cache/hf" TORCH_HOME="$HOME/deepvision_cache/torch" PYTHONUNBUFFERED=1
LOCK="$HOME/deepvision_runs/.gpu.lock"
LOGS="$HOME/deepvision_runs/c3_logs"
mkdir -p "$LOGS"
# container RAM guard (4 GiB cgroup shared with running jobs): refuse to start below NEED_MIB free
need_ram() {
  local cur max free
  cur=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo 0)
  max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
  [ "$max" = "max" ] && return 0
  free=$(( (max - cur) / 1048576 ))
  if [ "$free" -lt "$1" ]; then echo "only ${free} MiB free in the container, need $1 MiB: not started"; exit 1; fi
  echo "container RAM free: ${free} MiB"
}
