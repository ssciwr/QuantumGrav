#!/bin/bash
# E0033 launcher. Usage: run_attempt.sh setup | run STAGE... | seal
set -euo pipefail
mode="${1:?use setup, run or seal}"; shift || true
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
output="$archive/E0033/attempt-01"
data="$archive/data/train-extra-01"
python="$main/.venv/bin/python"
if [ "$mode" = setup ]; then
  test "$(git -C "$audit" rev-parse HEAD)" = 'a44453fe7ff6e8cb0da5ba2a83f7d1fd71a8e0b6' || test "$(git -C "$audit" rev-parse --short HEAD)" = 'a44453f'
  test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
  test "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')" = '155f403c494ad37a30f51c29949989c5e1c43282a77cb0e445270fcdf66fd15a'
  test "$(shasum -a 256 "$source_dir/generate.jl" | awk '{print $1}')" = 'd7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3'
  test "$(shasum -a 256 "$source_dir/../E0019/run_experiment.py" | awk '{print $1}')" = '3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
  test "$(shasum -a 256 "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py" | awk '{print $1}')" = '6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
  test -x "$python"; test ! -e "$output"; test ! -e "$data"
  mkdir -p "$(dirname "$output")"; mkdir "$output"; mkdir -p "$output/tmp" "$output/cache"
  export TMPDIR="$output/tmp"
  date +%s > "$output/start_epoch_seconds.txt"
  for f in plan.md generate.jl run_experiment.py run_attempt.sh pipeline.sh check_data.py seal.py; do cp "$source_dir/$f" "$output/launch-$f"; done
  {
    printf '1. setup: bash %q setup\n' "$source_dir/run_attempt.sh"
    printf '2. stages: bash %q run gen checks preflight fit score   (stage commands are in pipeline.sh; every stage is logged under logs/ and data-checks/)\n' "$source_dir/run_attempt.sh"
    printf '3. seal: bash %q seal\n' "$source_dir/run_attempt.sh"
    printf '\nlaunch_head=%s\nbranch=%s\nplan_sha256=155f403c494ad37a30f51c29949989c5e1c43282a77cb0e445270fcdf66fd15a\n' "$(git -C "$audit" rev-parse HEAD)" "$(git -C "$audit" branch --show-current)"
    shasum -a 256 "$source_dir/plan.md" "$source_dir/generate.jl" "$source_dir/run_experiment.py" "$source_dir/run_attempt.sh" "$source_dir/pipeline.sh" "$source_dir/check_data.py" "$source_dir/seal.py" "$source_dir/../E0019/run_experiment.py" "$source_dir/../E0002/run_experiment.py" "$source_dir/../E0003/run_experiment.py" "$source_dir/../E0032/run_experiment.py" "$source_dir/../E0032/run_experiment_attempt02.py" "$audit/experiments/autoencoder-program/baseline/run.py" "$main/analysis/atom_tables/autoencoder/train.py" "$main/analysis/atom_tables/autoencoder/test_parent_scorer.py" "$main/analysis/atom_tables/autoencoder/evaluate_decoding.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
    printf '\npython=%s\npython_version=%s\ntorch=%s\nTMPDIR=%s\nXDG_CACHE_HOME=%s\nOMP/MKL/OPENBLAS=1\nPYTHONDONTWRITEBYTECODE=1\nJULIA_DEPOT_PATH=%s:/Users/fabianwagner/.julia\nJULIA_PKG_OFFLINE=true\n' "$python" "$("$python" -B -c 'import sys;print(sys.version)')" "$("$python" -B -c 'import torch;print(torch.__version__)')" "$output/tmp" "$output/cache" "$output/julia_depot"
    printf 'external_volume=/Volumes/Causal Set Silo\narchive_root=%s\ndata_dir=%s\n' "$archive" "$data"
  } > "$output/commands.txt"
  "$python" -B - "$output" "$audit" <<'STORAGE' > "$output/storage-preflight.log" 2>&1
import os, subprocess, sys
from pathlib import Path
out,audit=map(Path,sys.argv[1:]); volume=Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True)==out
assert out.stat().st_dev==volume.stat().st_dev!=audit.stat().st_dev
assert os.statvfs(out).f_bavail*os.statvfs(out).f_frsize>=1024**3
mount=next(x for x in subprocess.check_output(['/sbin/mount'],text=True).splitlines() if ' on /Volumes/Causal Set Silo (' in x)
probe=out/'.e0033-probe'; data=b'E0033 archive fsync/read-back probe\n'
fd=os.open(probe,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
try: os.write(fd,data); os.fsync(fd)
finally: os.close(fd)
assert probe.read_bytes()==data; probe.unlink()
print(mount); print('resolved attempt',out); print('archive device',out.stat().st_dev); print('worktree device',audit.stat().st_dev); print('available bytes',os.statvfs(out).f_bavail*os.statvfs(out).f_frsize); print('external write/fsync/read-back probe passed')
STORAGE
  cat "$output/storage-preflight.log"
elif [ "$mode" = run ]; then
  started="$(cat "$output/start_epoch_seconds.txt")"
  printf 'run %s: %s\n' "$*" "$(date -u +%FT%TZ)" >> "$output/commands.txt"
  set -m
  bash "$source_dir/pipeline.sh" "$output" "$started" "$@" >> "$output/pipeline.log" 2>&1 & pipe=$!
  remaining=$((17400-($(date +%s)-started))); if [ $remaining -lt 1 ]; then remaining=1; fi
  (sleep $remaining && echo "KILL TIMER (4h50) FIRED $(date -u +%FT%TZ)" >> "$output/pipeline.log" && kill -TERM -- -$pipe 2>/dev/null && sleep 30 && kill -KILL -- -$pipe 2>/dev/null || true) & timer=$!
  rc=0; wait $pipe || rc=$?
  kill $timer 2>/dev/null || true; wait $timer 2>/dev/null || true
  echo "pipeline exit code $rc" | tee -a "$output/pipeline.log"; exit $rc
else
  test "$mode" = seal
  started="$(cat "$output/start_epoch_seconds.txt")"
  "$python" -B "$source_dir/seal.py" "$output" "$started" "$data" > "$archive/E0033/attempt-01-seal.log" 2>&1; cat "$archive/E0033/attempt-01-seal.log"
fi
