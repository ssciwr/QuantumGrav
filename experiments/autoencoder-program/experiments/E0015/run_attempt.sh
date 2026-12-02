#!/bin/bash
set -euo pipefail
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive_root='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
output="$archive_root/E0015/attempt-03"
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = '25fd8bd497d6c0692b255368f6c9973f9fe93b65'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')" = '9caf858bcecfa21eb4e6e2f2906dc62f8b5c959afb1fc19e4fdc8757879ed699'
test "$(shasum -a 256 "$source_dir/../E0011/run_experiment.py" | awk '{print $1}')" = 'd4baea4377b3ca0932fc5e9fbfbe8ff482c5ea69685093eef0a7211bbcdcffe9'
test "$(shasum -a 256 "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py" | awk '{print $1}')" = '6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
test ! -e "$output/artifact-manifest.json"
test ! -e "$output/summary.json"
test ! -e "$output/run.log"
test ! -e "$output/7"
test ! -e "$output/17"
"$python" -B - "$output" "$audit" <<'STORAGE'
import os, subprocess, sys
import hashlib, json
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
for attempt in ('attempt-01', 'attempt-02'):
    prior = out.parent / attempt
    prior_files = []
    for source in sorted(prior.rglob('*')):
        if source.is_file():
            data = source.read_bytes()
            prior_files.append({'path': str(source.relative_to(prior)), 'size_bytes': len(data),
                                'sha256': hashlib.sha256(data).hexdigest()})
    snapshot = json.dumps({'attempt': str(prior), 'files': prior_files}, indent=2) + '\n'
    snapshot_path = out / f'preserved-{attempt}.json'
    with snapshot_path.open('xb') as f:
        f.write(snapshot.encode()); f.flush(); os.fsync(f.fileno())
    assert snapshot_path.read_text() == snapshot
(out / 'tmp').mkdir(); (out / 'cache').mkdir()
STORAGE
cp "$source_dir/plan.md" "$output/plan.md"
cp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
cp "$source_dir/reference_audit.py" "$output/launch-reference_audit.py"
cp "$source_dir/run_attempt.sh" "$output/launch-run_attempt.sh"
cp "$source_dir/seal.py" "$output/launch-seal.py"
cmp "$source_dir/plan.md" "$output/plan.md"
cmp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
cmp "$source_dir/reference_audit.py" "$output/launch-reference_audit.py"
cmp "$source_dir/run_attempt.sh" "$output/launch-run_attempt.sh"
cmp "$source_dir/seal.py" "$output/launch-seal.py"
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
started="$(date +%s)"
{
  printf 'attempt_wrapper_command=bash %s/run_attempt.sh\nlaunch_head=%s\nplan_sha256=%s\n' "$source_dir" "$(git -C "$audit" rev-parse HEAD)" "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')"
  printf 'plan=%s\nrunner=%s\nreference_audit=%s\nseal=%s\n' "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/reference_audit.py" "$source_dir/seal.py"
  shasum -a 256 "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/reference_audit.py" "$source_dir/run_attempt.sh" "$source_dir/seal.py" "$source_dir/../E0011/run_experiment.py" "$source_dir/../E0006/run_experiment.py" "$source_dir/../E0002/run_experiment.py" "$source_dir/../E0003/run_experiment.py" "$source_dir/../E0004/run_experiment.py" "$source_dir/../../baseline/run.py" "$main/analysis/atom_tables/autoencoder/train.py" "$main/analysis/atom_tables/autoencoder/test_parent_scorer.py" "$main/analysis/atom_tables/autoencoder/evaluate_decoding.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
  printf 'python=%s\ntmpdir=%s\ncache=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
  printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output"
  printf '> %q 2>&1\n' "$output/run.log"
  printf '%q ' "$python" -B "$source_dir/reference_audit.py" --main-checkout "$main" --archive-root "$archive_root" --output "$output"
  printf '> %q 2>&1\n' "$output/reference-audit.log"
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
"$python" -B "$source_dir/reference_audit.py" --main-checkout "$main" --archive-root "$archive_root" --output "$output" > "$output/reference-audit.log" 2>&1
"$python" -B "$source_dir/seal.py" "$output" "$started"
