#!/bin/bash
set -euo pipefail

printf -v started '%(%s)T' -1 2>/dev/null || started="$(date +%s)"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
output='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0007/attempt-01'
python="$main/.venv/bin/python"

test "$(git -C "$audit" rev-parse HEAD)" = '383983421f40f2b5e8e6f463e4d7d2511620245f'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
"$python" -B - "$output" "$audit" <<'STORAGE'
import os
import subprocess
import sys
from pathlib import Path

output, audit = map(Path, sys.argv[1:])
volume = Path("/Volumes/Causal Set Silo")
root = output.parents[1]
assert volume.is_mount() and root.resolve(strict=True) == root
assert root.stat().st_dev == volume.stat().st_dev != audit.stat().st_dev
fs = os.statvfs(root)
available = fs.f_bavail * fs.f_frsize
assert available >= 500 * 1024**2
assert output.is_dir() and not any(output.iterdir())
assert output.resolve(strict=True) == output and output.stat().st_dev == volume.stat().st_dev
mount = next(line for line in subprocess.check_output(["/sbin/mount"], text=True).splitlines()
             if " on /Volumes/Causal Set Silo (" in line)
probe = (f"{mount}\nresolved attempt {output}\narchive device {output.stat().st_dev}\n"
         f"worktree device {audit.stat().st_dev}\navailable bytes {available}\n"
         "write/fsync/read-back verified\n").encode()
path = output / "storage-preflight.log"
with path.open("xb") as file:
    file.write(probe)
    file.flush()
    os.fsync(file.fileno())
assert path.read_bytes() == probe
STORAGE
mkdir "$output/tmp" "$output/cache"
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{
    printf '/bin/bash %q\n' "$source_dir/run_attempt.sh"
    printf 'export TMPDIR=%q XDG_CACHE_HOME=%q TORCH_HOME=%q PYTHONPATH=%q\n' \
        "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$PYTHONPATH"
    printf 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n'
    printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output"
    printf '> %q 2>&1\n' "$output/run.log"
    printf '%q ' "$python" -B "$source_dir/seal.py" "$output" "$started"
    printf '\n'
} > "$output/commands.txt"
"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output" > "$output/run.log" 2>&1 &
runner=$!
(sleep 1740 && kill -TERM "$runner" 2>/dev/null) &
timer=$!
trap 'kill "$timer" "$runner" 2>/dev/null || true' EXIT
wait "$runner"
kill "$timer" 2>/dev/null || true
wait "$timer" 2>/dev/null || true
trap - EXIT
"$python" -B "$source_dir/seal.py" "$output" "$started"
