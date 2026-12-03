#!/bin/bash
set -euo pipefail
mode="${1:?use preflight or fit}"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
output="$archive/E0019/attempt-01"
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = 'f4c0f00674b104d65be7fc009be1d5046d84442a'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')" = '7871fb87da5052b5e18091d7fc01a7a51b0fedec8174dda6291472e3ca68d9bc'
test "$(shasum -a 256 "$source_dir/../E0016/run_experiment.py" | awk '{print $1}')" = '34eed62db63301f0273df0990efc6f8fad64732a8ab921ff42ddfe9894569308'
test "$(shasum -a 256 "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py" | awk '{print $1}')" = '6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
test -x "$python"
test -d "$output"
test "$(stat -f '%d' "$output")" = "$(stat -f '%d' '/Volumes/Causal Set Silo')"
test "$(stat -f '%d' "$output")" != "$(stat -f '%d' "$audit")"
if [ "$mode" = preflight ]; then
  mkdir -p "$output/preflight/tmp" "$output/preflight/cache"
  target="$output/preflight"
else
  test "$mode" = fit
  test ! -e "$output/artifact-manifest.json"
  test ! -e "$output/summary.json"
  test ! -e "$output/run.log"
  test ! -d "$output/7" && test ! -d "$output/17"
  mkdir -p "$output/tmp" "$output/cache"
  target="$output"
fi
export TMPDIR="$target/tmp" XDG_CACHE_HOME="$target/cache" TORCH_HOME="$target/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ "$mode" = preflight ]; then
  "$python" -B - "$output" "$audit" <<'STORAGE'
import os, subprocess, sys, time
from pathlib import Path
out, audit = map(Path, sys.argv[1:])
volume=Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True)==out
assert out.stat().st_dev==volume.stat().st_dev!=audit.stat().st_dev
assert os.statvfs(out).f_bavail*os.statvfs(out).f_frsize >= 500*1024**2
mount=next(x for x in subprocess.check_output(['/sbin/mount'],text=True).splitlines() if ' on /Volumes/Causal Set Silo (' in x)
probe=out/'.e0019-probe'; data=b'E0019 archive fsync/read-back probe\n'
fd=os.open(probe,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
try: os.write(fd,data); os.fsync(fd)
finally: os.close(fd)
assert probe.read_bytes()==data; probe.unlink()
record=(f'{mount}\nresolved attempt {out}\narchive device {out.stat().st_dev}\nworktree device {audit.stat().st_dev}\navailable bytes {os.statvfs(out).f_bavail*os.statvfs(out).f_frsize}\nexternal write/fsync/read-back probe passed\n').encode()
path=out/f'storage-preflight-{time.time_ns()}.log'
with path.open('xb') as f: f.write(record); f.flush(); os.fsync(f.fileno())
assert path.read_bytes()==record
STORAGE
  cp "$source_dir/plan.md" "$output/launch-plan.md"
  cp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
  cp "$source_dir/run_attempt.sh" "$output/launch-run_attempt.sh"
  cp "$source_dir/seal.py" "$output/launch-seal.py"
  {
    printf '1. preflight command: bash %q preflight\n' "$source_dir/run_attempt.sh"
    printf '2. runner command: %q -B %q --main-checkout %q --archive-root %q --output %q --preflight-only\n' "$python" "$source_dir/run_experiment.py" "$main" "$archive" "$target"
    printf '3. fit command: bash %q fit\n' "$source_dir/run_attempt.sh"
    printf '4. runner command: %q -B %q --main-checkout %q --archive-root %q --output %q\n' "$python" "$source_dir/run_experiment.py" "$main" "$archive" "$output"
    printf '5. seal command: %q -B %q %q START_EPOCH_SECONDS\n' "$python" "$source_dir/seal.py" "$output"
    printf '\nlaunch_head=%s\nplan_sha256=%s\n' "$(git -C "$audit" rev-parse HEAD)" "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')"
    shasum -a 256 "$source_dir/plan.md" "$source_dir/run_experiment.py" "$source_dir/run_attempt.sh" "$source_dir/seal.py" "$source_dir/../E0016/run_experiment.py" "$source_dir/../E0002/run_experiment.py" "$source_dir/../../baseline/run.py" "$main/analysis/atom_tables/autoencoder/train.py" "$main/analysis/atom_tables/autoencoder/test_parent_scorer.py" "$main/analysis/atom_tables/autoencoder/evaluate_decoding.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
    printf 'python=%s\npython_version=%s\nTMPDIR=%s\nXDG_CACHE_HOME=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$("$python" -B -c 'import sys;print(sys.version)')" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
    printf 'external_volume=/Volumes/Causal Set Silo\narchive_root=%s\n' "$archive"
  } > "$output/commands.txt"
  "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --archive-root "$archive" --output "$target" --preflight-only > "$target/run.log" 2>&1
else
  cp "$source_dir/plan.md" "$output/plan.md"
  cp "$source_dir/run_experiment.py" "$output/launch-run_experiment.py"
  cp "$source_dir/run_attempt.sh" "$output/launch-run_attempt.sh"
  cp "$source_dir/seal.py" "$output/launch-seal.py"
  started="$(date +%s)"
  sed "s/START_EPOCH_SECONDS/$started/" "$output/commands.txt" > "$output/commands.actual.txt"
  mv "$output/commands.actual.txt" "$output/commands.txt"
  shasum -a 256 "$source_dir/run_experiment.py" > "$output/launch-runner.sha256"
  "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --archive-root "$archive" --output "$output" > "$output/run.log" 2>&1 & runner=$!
  (sleep 1740 && kill -TERM "$runner" 2>/dev/null || true) & timer=$!
  trap 'kill "$timer" "$runner" 2>/dev/null || true' EXIT
  wait "$runner"
  kill "$timer" 2>/dev/null || true; wait "$timer" 2>/dev/null || true; trap - EXIT
  "$python" -B "$source_dir/seal.py" "$output" "$started"
fi
