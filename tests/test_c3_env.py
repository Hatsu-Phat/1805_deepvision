"""scripts/c3_env.sh need_ram: the RAM guard counts anon + shmem (+300 MiB), not the reclaimable page cache."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

ENV = Path(__file__).resolve().parents[1] / "scripts" / "c3_env.sh"
MIB = 1048576


def _need_ram(need: int, current: int, maxv, stat: dict | None) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as tmp:
        cg = Path(tmp) / "cg"
        cg.mkdir()
        (cg / "memory.current").write_text(f"{current}\n")
        (cg / "memory.max").write_text(f"{maxv}\n")
        if stat is not None:
            (cg / "memory.stat").write_text("".join(f"{k} {v}\n" for k, v in stat.items()))
        env = dict(os.environ, HOME=tmp, CGROUP_DIR=str(cg))
        return subprocess.run(["bash", "-c", f'source "{ENV.as_posix()}"; need_ram {need}; echo STARTED'],
                              capture_output=True, text=True, env=env)


def test_need_ram_ignores_page_cache():
    # the 17/12 case: 4 GiB limit, current 4.29 GB with 2.76 GB file cache and 1.29 GB anon -> about 2.3 GiB free
    r = _need_ram(2000, 4_290_000_000, 4 * 1024 * MIB, {"anon": 1_290_000_000, "file": 2_760_000_000, "shmem": 0})
    assert "STARTED" in r.stdout and "anon 1230 MiB" in r.stdout and "file cache 2632 MiB" in r.stdout
    free = int(r.stdout.split("free ")[1].split(" MiB")[0])
    assert free == (4 * 1024 * MIB - 1_290_000_000 - 300 * MIB) // MIB


def test_need_ram_refuses_when_anon_is_high():
    r = _need_ram(2500, 3_900_000_000, 4 * 1024 * MIB, {"anon": 3_000_000_000, "file": 500_000_000, "shmem": 0})
    assert r.returncode == 1 and "STARTED" not in r.stdout and "not started" in r.stdout


def test_need_ram_shmem_counts_and_fallbacks():
    r = _need_ram(2500, 1_000_000_000, 4 * 1024 * MIB, {"anon": 500_000_000, "file": 0, "shmem": 1_500_000_000})
    assert r.returncode == 1  # 4096 - 477 - 1430 - 300 < 2500
    r = _need_ram(2500, 3_000_000_000, 4 * 1024 * MIB, None)  # no memory.stat: memory.current as before
    assert r.returncode == 1 and "not started" in r.stdout
    r = _need_ram(99999, 1, "max", {"anon": 1})  # no limit: always starts
    assert "STARTED" in r.stdout
