#!/bin/bash
set -euo pipefail
started="$(date +%s)"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
output="$archive/E0030/attempt-01"
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = '9cb7132f448110930adfcc6a03ccf502f795c8a2'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')" = 'cef01f6e318cd2d761c758c7140a0733c2b3e89bef6cb92a00df2960e23e9d6c'
test "$(shasum -a 256 "$source_dir/../E0019/run_experiment.py" | awk '{print $1}')" = '3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
test "$(shasum -a 256 "$source_dir/../E0029/run_experiment.py" | awk '{print $1}')" = 'b3781d3b8f5c28b699c3f34909c7a07264028608ab9efa5b97077f3603564579'
test "$(shasum -a 256 "$source_dir/../E0029/run_attempt.sh" | awk '{print $1}')" = '9ec2f36b596258b7e68a6f7d6fd43e1f270221ab0f0a78d2a8f427cc09cfebe7'
test "$(shasum -a 256 "$source_dir/../E0029/seal.py" | awk '{print $1}')" = '95db69ca98d9d6918a81091a58773570dcc85c67fd285fc24d703a693e9f86fe'
test "$(shasum -a 256 "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py" | awk '{print $1}')" = '6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
test -x "$python"; test -d "$archive/E0019"
mkdir -p "$archive/E0030"; test ! -e "$output"; mkdir "$output"
target="$output"; mkdir "$target/tmp" "$target/cache"
export TMPDIR="$target/tmp" XDG_CACHE_HOME="$target/cache" TORCH_HOME="$target/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cp "$source_dir/plan.md" "$output/launch-plan.md"
cp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
cp "$source_dir/run_attempt.sh" "$output/launch-run_attempt.sh"
cp "$source_dir/seal.py" "$output/launch-seal.py"
{
  printf '1. launch: bash %q\n' "$source_dir/run_attempt.sh"
  printf '2. runner: %q -B %q --main-checkout %q --archive-root %q --output %q\n' "$python" "$source_dir/run_experiment.py" "$main" "$archive" "$output"
  printf '3. seal: %q -B %q %q %s\n' "$python" "$source_dir/seal.py" "$output" "$started"
  printf '\nlaunch_head=%s\nplan_sha256=%s\n' "$(git -C "$audit" rev-parse HEAD)" "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')"
  shasum -a 256 "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/run_attempt.sh" "$source_dir/seal.py" "$source_dir/../E0019/run_experiment.py" "$source_dir/../../baseline/run.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
  printf '\npython=%s\npython_version=%s\nTMPDIR=%s\nXDG_CACHE_HOME=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$("$python" -B -c 'import sys;print(sys.version)')" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
  printf 'external_volume=/Volumes/Causal Set Silo\narchive_root=%s\nstart_epoch=%s\n' "$archive" "$started"
} > "$output/commands.txt"
"$python" -B - "$output" "$audit" <<'STORAGE' > "$output/storage-preflight.log" 2>&1
import os, subprocess, sys
from pathlib import Path
out,audit=map(Path,sys.argv[1:]); volume=Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True)==out
assert out.stat().st_dev==volume.stat().st_dev!=audit.stat().st_dev
assert os.statvfs(out).f_bavail*os.statvfs(out).f_frsize>=500*1024**2
mount=next(x for x in subprocess.check_output(['/sbin/mount'],text=True).splitlines() if ' on /Volumes/Causal Set Silo (' in x)
probe=out/'.e0030-probe'; data=b'E0030 archive fsync/read-back probe\n'
fd=os.open(probe,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
try: os.write(fd,data); os.fsync(fd)
finally: os.close(fd)
assert probe.read_bytes()==data; probe.unlink()
print(mount); print('resolved attempt',out); print('archive device',out.stat().st_dev); print('worktree device',audit.stat().st_dev); print('available bytes',os.statvfs(out).f_bavail*os.statvfs(out).f_frsize); print('external write/fsync/read-back probe passed')
STORAGE
shasum -a 256 "$source_dir/run_experiment.py" > "$output/launch-runner.sha256"
set +e
"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --archive-root "$archive" --output "$output" > "$output/run.log" 2>&1 & runner=$!
(sleep 1740 && kill -TERM "$runner" 2>/dev/null || true) & timer=$!
wait "$runner"; rc=$?
kill "$timer" 2>/dev/null || true; wait "$timer" 2>/dev/null || true
set -e
echo "runner exit code $rc" >> "$output/run.log"
test "$rc" = 0
"$python" -B "$source_dir/seal.py" "$output" "$started"
