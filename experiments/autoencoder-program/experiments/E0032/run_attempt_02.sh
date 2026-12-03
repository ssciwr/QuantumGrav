#!/bin/bash
set -euo pipefail
mode="${1:?use preflight or fit}"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
output="$archive/E0032/attempt-02"
a1="$archive/E0032/attempt-01"
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = '096bae7fa4a045865ed9bf446aa4138e2a883d9e'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')" = '1d61fff6bd0bfccb0b1f63ea36835c703a101ae7d802632a71da7ff15816c1ac'
test "$(shasum -a 256 "$source_dir/../E0019/run_experiment.py" | awk '{print $1}')" = '3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
test "$(shasum -a 256 "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py" | awk '{print $1}')" = '6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
test "$(shasum -a 256 "$source_dir/amendment.md" | awk '{print $1}')" = '0d4410c33ebcd5a1c528ea192960f5664a826635d9c4f1b410de495bb168129c'
test "$(shasum -a 256 "$a1/artifact-manifest.json" | awk '{print $1}')" = '2568e1215805384c0bb4011d5efc4919292cac4cd6cb8e4e3866f52ab8021ad0'
test -x "$python"
if [ "$mode" = preflight ]; then test ! -e "$output"; mkdir -p "$(dirname "$output")"; mkdir "$output"; else test -d "$output"; test ! -e "$output/artifact-manifest.json"; fi
if [ "$mode" = preflight ]; then
  target="$output/preflight"; mkdir -p "$target/tmp" "$target/cache"
else
  test "$mode" = fit
  target="$output"; mkdir -p "$target/tmp" "$target/cache"
fi
export TMPDIR="$target/tmp" XDG_CACHE_HOME="$target/cache" TORCH_HOME="$target/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ "$mode" = preflight ]; then
  date +%s > "$output/start_epoch_seconds.txt"
  cp "$source_dir/plan.md" "$output/launch-plan.md"
  cp "$source_dir/amendment.md" "$output/launch-amendment.md"
  cp "$source_dir/run_experiment_attempt02.py" "$output/launch-run_experiment_attempt02.py"
  cp "$source_dir/run_attempt_02.sh" "$output/launch-run_attempt_02.sh"
  cp "$source_dir/seal_02.py" "$output/launch-seal_02.py"
  {
    printf '1. preflight: bash %q preflight\n' "$source_dir/run_attempt_02.sh"
    printf '2. preflight runner: %q -B %q --main-checkout %q --archive-root %q --attempt01 %q --output %q --preflight-only --start-epoch START_EPOCH_SECONDS\n' "$python" "$source_dir/run_experiment_attempt02.py" "$main" "$archive" "$a1" "$target"
    printf '3. fit launch: bash %q fit\n' "$source_dir/run_attempt_02.sh"
    printf '4. fit runner: %q -B %q --main-checkout %q --archive-root %q --attempt01 %q --output %q --start-epoch START_EPOCH_SECONDS\n' "$python" "$source_dir/run_experiment_attempt02.py" "$main" "$archive" "$a1" "$output"
    printf '5. seal: %q -B %q %q START_EPOCH_SECONDS\n' "$python" "$source_dir/seal_02.py" "$output"
    printf '\nlaunch_head=%s\nplan_sha256=%s\n' "$(git -C "$audit" rev-parse HEAD)" "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')"
    shasum -a 256 "$source_dir/plan.md" "$source_dir/run_experiment_attempt02.py" "$source_dir/run_attempt_02.sh" "$source_dir/seal_02.py" "$source_dir/../E0019/run_experiment.py" "$source_dir/../E0002/run_experiment.py" "$source_dir/../../baseline/run.py" "$main/analysis/atom_tables/autoencoder/train.py" "$main/analysis/atom_tables/autoencoder/test_parent_scorer.py" "$main/analysis/atom_tables/autoencoder/evaluate_decoding.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
    printf '\npython=%s\npython_version=%s\nTMPDIR=%s\nXDG_CACHE_HOME=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$("$python" -B -c 'import sys;print(sys.version)')" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
    printf 'external_volume=/Volumes/Causal Set Silo\narchive_root=%s\n' "$archive"
  } > "$output/commands.txt"
  "$python" -B - "$output" "$audit" <<'STORAGE' > "$output/storage-preflight.log" 2>&1
import os, subprocess, sys
from pathlib import Path
out,audit=map(Path,sys.argv[1:]); volume=Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True)==out
assert out.stat().st_dev==volume.stat().st_dev!=audit.stat().st_dev
assert os.statvfs(out).f_bavail*os.statvfs(out).f_frsize>=500*1024**2
mount=next(x for x in subprocess.check_output(['/sbin/mount'],text=True).splitlines() if ' on /Volumes/Causal Set Silo (' in x)
probe=out/'.e0032-probe'; data=b'E0032 archive fsync/read-back probe\n'
fd=os.open(probe,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
try: os.write(fd,data); os.fsync(fd)
finally: os.close(fd)
assert probe.read_bytes()==data; probe.unlink()
print(mount); print('resolved attempt',out); print('archive device',out.stat().st_dev); print('worktree device',audit.stat().st_dev); print('available bytes',os.statvfs(out).f_bavail*os.statvfs(out).f_frsize); print('external write/fsync/read-back probe passed')
STORAGE
  "$python" -B "$source_dir/run_experiment_attempt02.py" --main-checkout "$main" --archive-root "$archive" --attempt01 "$a1" --output "$target" --preflight-only --start-epoch "$(cat "$output/start_epoch_seconds.txt")" > "$target/run.log" 2>&1
  cp "$target/cohort.json" "$output/cohort.json"
else
  started="$(cat "$output/start_epoch_seconds.txt")"
  sed "s/START_EPOCH_SECONDS/$started/" "$output/commands.txt" > "$output/commands.actual.txt"
  mv "$output/commands.actual.txt" "$output/commands.txt"
  shasum -a 256 "$source_dir/run_experiment_attempt02.py" > "$output/launch-runner.sha256"
  "$python" -B "$source_dir/run_experiment_attempt02.py" --main-checkout "$main" --archive-root "$archive" --attempt01 "$a1" --output "$output" --start-epoch "$started" > "$output/run.log" 2>&1 & runner=$!
  (sleep $((1740-($(date +%s)-started))) && kill -TERM "$runner" 2>/dev/null || true) & timer=$!
  trap 'kill "$timer" "$runner" 2>/dev/null || true' EXIT
  wait "$runner"
  kill "$timer" 2>/dev/null || true; wait "$timer" 2>/dev/null || true; trap - EXIT
  "$python" -B "$source_dir/seal_02.py" "$output" "$started" > "$archive/E0032/attempt-02-seal.log" 2>&1; cat "$archive/E0032/attempt-02-seal.log"
fi
