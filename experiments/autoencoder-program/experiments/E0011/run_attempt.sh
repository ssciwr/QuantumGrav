#!/bin/bash
set -euo pipefail
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
output='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0011/attempt-01'
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = '88a1402300c48b024e6174b5b1c7cab5b40299c9'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')" = '420969ffdae57471f04e3ebd0002d0c3dbdc51972a67fa4eee82910c48470aa1'
test "$(shasum -a 256 "$source_dir/../E0006/run_experiment.py" | awk '{print $1}')" = '552eaf10a124d2bd1098f058ab3958de70515f1b13ff01013acd02c8a633ba26'
test "$(shasum -a 256 "$source_dir/../E0009/run_experiment.py" | awk '{print $1}')" = 'fec33d7d383ba7270a906c9c1287451195ef2e702d437a9ce5190830a83713e6'
test ! -e "$output/artifact-manifest.json"
test ! -e "$output/summary.json"
test ! -e "$output/run.log"
test ! -d "$output/7"
test ! -d "$output/17"
"$python" -B - "$output" "$audit" <<'STORAGE'
import os, subprocess, sys
from pathlib import Path
out, audit = map(Path, sys.argv[1:])
volume = Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True) == out
assert out.stat().st_dev == volume.stat().st_dev != audit.stat().st_dev
assert os.statvfs(out).f_bavail * os.statvfs(out).f_frsize >= 500 * 1024**2
mount = next(line for line in subprocess.check_output(['/sbin/mount'], text=True).splitlines()
             if ' on /Volumes/Causal Set Silo (' in line)
probe = (f'{mount}\nresolved attempt {out}\narchive device {out.stat().st_dev}\n'
         f'worktree device {audit.stat().st_dev}\navailable bytes '
         f'{os.statvfs(out).f_bavail * os.statvfs(out).f_frsize}\nexternal write/fsync/read-back probe passed\n').encode()
path = out / 'storage-preflight.log'
with path.open('xb') as f:
    f.write(probe); f.flush(); os.fsync(f.fileno())
assert path.read_bytes() == probe
(out / 'tmp').mkdir()
(out / 'cache').mkdir()
STORAGE
cp "$source_dir/plan.md" "$output/plan.md"
cp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
cp "$source_dir/run_attempt.sh" "$output/launch-run_attempt-02.sh"
cp "$source_dir/seal.py" "$output/launch-seal.py"
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
started="$(date +%s)"
{
  printf 'attempt_wrapper_command=bash %s/run_attempt.sh\nprevious_setup_failure=%s/launch-setup-failure-01.log\n' "$source_dir" "$output"
  printf 'launch_head=%s\nplan_sha256=%s\n' "$(git -C "$audit" rev-parse HEAD)" "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')"
  printf 'plan=%s\nrunner=%s\nseal=%s\n' "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/seal.py"
  shasum -a 256 "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/run_attempt.sh" "$source_dir/seal.py" "$source_dir/../E0006/run_experiment.py" "$source_dir/../E0009/run_experiment.py" "$source_dir/../E0002/run_experiment.py" "$source_dir/../E0003/run_experiment.py" "$source_dir/../E0004/run_experiment.py" "$source_dir/../../baseline/run.py" "$main/analysis/atom_tables/autoencoder/train.py" "$main/analysis/atom_tables/autoencoder/test_parent_scorer.py" "$main/analysis/atom_tables/autoencoder/evaluate_decoding.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
  printf 'python=%s\ntmpdir=%s\ncache=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
  printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output"
  printf '> %q 2>&1\n' "$output/run.log"
  printf '%q ' "$python" -B "$source_dir/seal.py" "$output" "$started"
  printf '\n'
} > "$output/commands.txt"
shasum -a 256 "$source_dir/run_experiment.py" > "$output/launch-runner.sha256"
"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output" > "$output/run.log" 2>&1 &
runner=$!
(sleep 1740 && kill -TERM "$runner" 2>/dev/null || true) & timer=$!
trap 'kill "$timer" "$runner" 2>/dev/null || true' EXIT
wait "$runner"
kill "$timer" 2>/dev/null || true
wait "$timer" 2>/dev/null || true
trap - EXIT
"$python" -B "$source_dir/seal.py" "$output" "$started"
