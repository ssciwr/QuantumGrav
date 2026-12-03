#!/bin/bash
set -euo pipefail
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
output='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0018/attempt-01'
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = 'f922fd7a4c98ff93b37942ec9c29ca4077a20629'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(sha256sum "$source_dir/plan.md" | awk '{print $1}')" = '332ec8bdd9d8ff3bf84fa0abdbcad747ab82ba4fd344eb2af8203a48c823f652'
test "$(sha256sum "$source_dir/../E0017/run_experiment.py" | awk '{print $1}')" = '53291d55ce7d9d75bb9301f464ad66dae4ecaf71f2c7cec1c6ec2a94cd6faeb4'
"$python" -B - "$output" "$audit" <<'STORAGE'
import os, subprocess, sys
from pathlib import Path
out, audit = map(Path, sys.argv[1:])
volume = Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True) == out
assert out.stat().st_dev == volume.stat().st_dev != audit.stat().st_dev
assert os.statvfs(out).f_bavail * os.statvfs(out).f_frsize >= 500 * 1024**2
assert not (out / 'artifact-manifest.json').exists()
mount = next(line for line in subprocess.check_output(['/sbin/mount'], text=True).splitlines()
             if ' on /Volumes/Causal Set Silo (' in line)
probe = (f'{mount}\nresolved attempt {out}\narchive device {out.stat().st_dev}\n'
         f'worktree device {audit.stat().st_dev}\navailable bytes '
         f'{os.statvfs(out).f_bavail * os.statvfs(out).f_frsize}\nexternal write/fsync/read-back probe passed\n').encode()
path = out / 'storage-preflight.log'
with path.open('wb') as f:
    f.write(probe); f.flush(); os.fsync(f.fileno())
assert path.read_bytes() == probe
(out / 'tmp').mkdir(exist_ok=True)
(out / 'cache').mkdir(exist_ok=True)
STORAGE
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
started="$(date +%s)"
{
  printf 'launch_head=%s\nplan_sha256=%s\n' "$(git -C "$audit" rev-parse HEAD)" "$(sha256sum "$source_dir/plan.md" | awk '{print $1}')"
  printf 'plan=%s\nrunner=%s\nseal=%s\n' "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/seal.py"
  sha256sum "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/run_attempt.sh" "$source_dir/seal.py" "$source_dir/../E0017/run_experiment.py" "$source_dir/../E0016/run_experiment.py" "$source_dir/../E0004/run_experiment.py" "$audit/experiments/autoencoder-program/baseline/run.py" "$main/analysis/atom_tables/autoencoder/train.py" "$main/analysis/atom_tables/autoencoder/test_parent_scorer.py" "$main/analysis/atom_tables/autoencoder/evaluate_decoding.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
  printf 'python=%s\ntmpdir=%s\ncache=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
  printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output"
  printf '> %q 2>&1\n' "$output/run.log"
  printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output/preflight" --archive-root "$(dirname "$(dirname "$output")")" --preflight-only
  printf '> %q 2>&1\n' "$output/preflight/run.log"
  printf '%q ' "$python" -B "$source_dir/seal.py" "$output" "$started"
  printf '\n'
} > "$output/commands.txt"
cp "$source_dir/plan.md" "$output/launch-plan.md"
cp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
cp "$source_dir/run_attempt.sh" "$output/launch-run_attempt.sh"
cp "$source_dir/seal.py" "$output/launch-seal.py"
mkdir -p "$output/preflight"
"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output/preflight" --archive-root "$(dirname "$(dirname "$output")")" --preflight-only > "$output/preflight/run.log" 2>&1
"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output" > "$output/run.log" 2>&1 &
runner=$!
(sleep 1740 && kill -TERM "$runner" 2>/dev/null || true) & timer=$!
trap 'kill "$timer" "$runner" 2>/dev/null || true' EXIT
wait "$runner"
kill "$timer" 2>/dev/null || true
wait "$timer" 2>/dev/null || true
trap - EXIT
"$python" -B "$source_dir/seal.py" "$output" "$started"
