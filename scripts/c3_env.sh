# sourced by the c3_*.sh scripts
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=src HF_HOME="$HOME/deepvision_cache/hf" TORCH_HOME="$HOME/deepvision_cache/torch" PYTHONUNBUFFERED=1
LOCK="$HOME/deepvision_runs/.gpu.lock"
LOGS="$HOME/deepvision_runs/c3_logs"
mkdir -p "$LOGS"
# container RAM guard (4 GiB cgroup shared with running jobs): refuse to start below NEED_MIB free.
# memory.current also counts the page cache, which the kernel reclaims under pressure (17/12: current 4.29 GB of which
# file 2.76 GB, anon 1.29 GB -> the old guard refused a start by mistake). Used = anon + shmem + 300 MiB reserve; without
# memory.stat it falls back to memory.current. CGROUP_DIR overrides /sys/fs/cgroup (tests).
need_ram() {
  local d="${CGROUP_DIR:-/sys/fs/cgroup}" cur max anon shmem file used free reserve=$((300 * 1048576))
  cur=$(cat "$d/memory.current" 2>/dev/null || echo 0)
  max=$(cat "$d/memory.max" 2>/dev/null || echo max)
  [ "$max" = "max" ] && return 0
  anon=$(awk '$1=="anon"{print $2}' "$d/memory.stat" 2>/dev/null)
  shmem=$(awk '$1=="shmem"{print $2}' "$d/memory.stat" 2>/dev/null)
  file=$(awk '$1=="file"{print $2}' "$d/memory.stat" 2>/dev/null)
  if [ -n "$anon" ]; then used=$(( anon + ${shmem:-0} + reserve )); else used=$cur; fi
  free=$(( (max - used) / 1048576 ))
  echo "container RAM: max $(( max / 1048576 )) MiB, current $(( cur / 1048576 )) MiB, anon $(( ${anon:-0} / 1048576 )) MiB, shmem $(( ${shmem:-0} / 1048576 )) MiB, file cache $(( ${file:-0} / 1048576 )) MiB -> free ${free} MiB (need $1)"
  if [ "$free" -lt "$1" ]; then echo "only ${free} MiB free in the container, need $1 MiB: not started"; exit 1; fi
}
