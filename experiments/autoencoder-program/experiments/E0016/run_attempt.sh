#!/bin/bash
set -euo pipefail
mode="${1:?use preflight or fit}"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
output="$archive/E0016/attempt-01"
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = '78bd6aead3be9b341c84b39550dbdb5056ea494f'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')" = '67aa4235f53313a519e1200b81ba976bc285deb829fda2a3e32c0b4bd82605ec'
test "$(shasum -a 256 "$source_dir/../E0011/run_experiment.py" | awk '{print $1}')" = 'd4baea4377b3ca0932fc5e9fbfbe8ff482c5ea69685093eef0a7211bbcdcffe9'
test "$(shasum -a 256 "$source_dir/../E0014/reference_audit.py" | awk '{print $1}')" = 'c69440b715683b7ce48ca15be601b8d7d6ba0c8a46d5a858a579179a26634c85'
test "$(shasum -a 256 "$source_dir/../E0006/run_experiment.py" | awk '{print $1}')" = '552eaf10a124d2bd1098f058ab3958de70515f1b13ff01013acd02c8a633ba26'
test "$(shasum -a 256 "$source_dir/../E0002/run_experiment.py" | awk '{print $1}')" = 'f0fd1a383397677df6730ef2dd99011ae845f0f81fb9aaac3ab13bd33c537571'
test "$(shasum -a 256 "$source_dir/../../baseline/run.py" | awk '{print $1}')" = '441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
test "$(shasum -a 256 "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py" | awk '{print $1}')" = '6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
test -x "$python"
test -d "$output"
test "$(stat -f '%d' "$output")" != "$(stat -f '%d' "$audit")"
test "$(stat -f '%d' "$output")" = "$(stat -f '%d' '/Volumes/Causal Set Silo')"
if [ "$mode" = preflight ]; then
  mkdir -p "$output/preflight/tmp" "$output/preflight/cache"
  target="$output/preflight"
else
  test "$mode" = fit
  test ! -e "$output/artifact-manifest.json"
  test ! -e "$output/summary.json"
  test ! -e "$output/run.log"
  test ! -d "$output/7"
  test ! -d "$output/17"
  mkdir -p "$output/tmp" "$output/cache"
  target="$output"
fi
export TMPDIR="$target/tmp" XDG_CACHE_HOME="$target/cache" TORCH_HOME="$target/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ "$mode" = preflight ]; then
  "$python" -B - "$output" "$audit" <<'STORAGE'
import os, subprocess, sys
from pathlib import Path
out, audit = map(Path, sys.argv[1:])
volume = Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True) == out
assert out.stat().st_dev == volume.stat().st_dev != audit.stat().st_dev
statvfs = os.statvfs(out)
available = statvfs.f_bavail * statvfs.f_frsize
assert available >= 500 * 1024**2
mount = next(line for line in subprocess.check_output(['/sbin/mount'], text=True).splitlines()
             if ' on /Volumes/Causal Set Silo (' in line)
probe = out / '.e0016-preflight-probe'
data = b'E0016 archive fsync/read-back probe\n'
fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
try:
    os.write(fd, data); os.fsync(fd)
finally:
    os.close(fd)
assert probe.read_bytes() == data
probe.unlink()
record = (f'{mount}\nresolved attempt {out}\narchive device {out.stat().st_dev}\n'
          f'worktree device {audit.stat().st_dev}\navailable bytes {available}\n'
          'external write/fsync/read-back probe passed\n').encode()
path = out / 'storage-preflight.log'
with path.open('xb') as f:
    f.write(record); f.flush(); os.fsync(f.fileno())
assert path.read_bytes() == record
STORAGE
  cp "$source_dir/plan.md" "$output/plan.md"
  cp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
  cp "$source_dir/run_attempt.sh" "$output/launch-run_attempt.sh"
  cp "$source_dir/seal.py" "$output/launch-seal.py"
  {
    printf 'mode=preflight\ncommand=bash %s/run_attempt.sh preflight\nlaunch_head=%s\nplan_sha256=%s\n' "$source_dir" "$(git -C "$audit" rev-parse HEAD)" "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')"
    shasum -a 256 "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/run_attempt.sh" "$source_dir/seal.py" "$source_dir/../E0011/run_experiment.py" "$source_dir/../E0014/reference_audit.py" "$source_dir/../E0006/run_experiment.py" "$source_dir/../E0002/run_experiment.py" "$source_dir/../../baseline/run.py" "$main/analysis/atom_tables/autoencoder/train.py" "$main/analysis/atom_tables/autoencoder/test_parent_scorer.py" "$main/analysis/atom_tables/autoencoder/evaluate_decoding.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
    printf 'python=%s\ntmpdir=%s\ncache=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
    printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --archive-root "$archive" --output "$target" --preflight-only
    printf '> %q/run.log 2>&1\n' "$target"
  } > "$output/preflight/commands.txt"
  "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --archive-root "$archive" --output "$target" --preflight-only > "$target/run.log" 2>&1
else
  cp "$source_dir/plan.md" "$output/plan.md"
  cp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
  cp "$source_dir/run_attempt.sh" "$output/launch-run_attempt.sh"
  cp "$source_dir/seal.py" "$output/launch-seal.py"
  started="$(date +%s)"
  {
    printf 'mode=fit\ncommand=bash %s/run_attempt.sh fit\nlaunch_head=%s\nplan_sha256=%s\n' "$source_dir" "$(git -C "$audit" rev-parse HEAD)" "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')"
    shasum -a 256 "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/run_attempt.sh" "$source_dir/seal.py" "$source_dir/../E0011/run_experiment.py" "$source_dir/../E0014/reference_audit.py" "$source_dir/../E0006/run_experiment.py" "$source_dir/../E0002/run_experiment.py" "$source_dir/../../baseline/run.py" "$main/analysis/atom_tables/autoencoder/train.py" "$main/analysis/atom_tables/autoencoder/test_parent_scorer.py" "$main/analysis/atom_tables/autoencoder/evaluate_decoding.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
    printf 'python=%s\ntmpdir=%s\ncache=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
    printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --archive-root "$archive" --output "$output"
    printf '> %q/run.log 2>&1\n' "$output"
    printf '%q ' "$python" -B "$source_dir/seal.py" "$output" "$started"
    printf '\n'
  } > "$output/commands.txt"
  shasum -a 256 "$source_dir/run_experiment.py" > "$output/launch-runner.sha256"
  "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --archive-root "$archive" --output "$output" > "$output/run.log" 2>&1 &
  runner=$!
  (sleep 1740 && kill -TERM "$runner" 2>/dev/null || true) & timer=$!
  trap 'kill "$timer" "$runner" 2>/dev/null || true' EXIT
  wait "$runner"
  kill "$timer" 2>/dev/null || true
  wait "$timer" 2>/dev/null || true
  trap - EXIT
  "$python" -B "$source_dir/seal.py" "$output" "$started"
fi
