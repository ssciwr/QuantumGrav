#!/bin/bash
set -euo pipefail

source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
output='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0008/attempt-02'
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = 'c3a69b2d558848d2672ae20202fdb4485746cb8b'
"$python" -B - "$output" "$audit" <<'STORAGE'
import os, subprocess, sys
from pathlib import Path
output, audit = map(Path, sys.argv[1:])
volume = Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and output.resolve(strict=True) == output
assert output.stat().st_dev == volume.stat().st_dev != audit.stat().st_dev
assert os.statvfs(output).f_bavail * os.statvfs(output).f_frsize >= 500 * 1024**2
probe = (output / 'storage-preflight.log').read_bytes()
assert b'independent 4096-byte write/fsync/read-back/unlink/fsync-dir probe verified' in probe
assert next(line for line in subprocess.check_output(['/sbin/mount'], text=True).splitlines()
            if ' on /Volumes/Causal Set Silo (' in line).encode().split(b' on ')[0] in probe
STORAGE
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{
    printf 'resume command: %q ' "$python" -B "$source_dir/run_experiment.py" \
        --main-checkout "$main" --output "$output" --resume-fits
    printf '\nlogs appended to %q; all original attempt-02 files retained\n' "$output/run.log"
    printf 'export TMPDIR=%q XDG_CACHE_HOME=%q TORCH_HOME=%q PYTHONPATH=%q\n' \
        "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$PYTHONPATH"
    printf 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n'
} > "$output/resume-command-02.txt"
"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output" --resume-fits \
    >> "$output/run.log" 2>&1 &
runner=$!
(sleep 1740 && kill -TERM "$runner" 2>/dev/null) &
timer=$!
trap 'kill "$timer" "$runner" 2>/dev/null || true' EXIT
wait "$runner"
kill "$timer" 2>/dev/null || true
wait "$timer" 2>/dev/null || true
trap - EXIT
started=$("$python" -B -c 'import os,sys; print(int(os.stat(sys.argv[1]).st_birthtime))' "$output/run.log")
"$python" -B "$source_dir/seal.py" "$output" "$started"
