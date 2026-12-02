#!/bin/bash
set -euo pipefail
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
output='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0009/attempt-01'
python="$main/.venv/bin/python"
"$python" -B - "$output" "$audit" <<'STORAGE'
import os, sys
from pathlib import Path
out, audit = map(Path, sys.argv[1:])
volume = Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True) == out
assert out.stat().st_dev == volume.stat().st_dev != audit.stat().st_dev
assert os.statvfs(out).f_bavail * os.statvfs(out).f_frsize >= 500 * 1024**2
assert not (out / 'artifact-manifest.json').exists()
STORAGE
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
started="$(tail -1 "$output/commands.txt" | sed 's/[[:space:]]*$//' | awk '{print $NF}')"
test "${#started}" -eq 10
resume_log="$output/resume-02.log"
resume_commands="$output/resume-commands-02.txt"
{
  printf 'resume mode: reuse completed seed-7 fits, score them, then perform only missing registered seed-17 fits and scoring.\n'
  printf 'prior run.log preserved; first-run setup failure log preserved.\n'
  printf 'plan_sha256=%s\nrunner_sha256=%s\nresume_runner_sha256=%s\nseal_sha256=%s\n' \
    "$(sha256sum "$source_dir/plan.md" | awk '{print $1}')" \
    "$(sha256sum "$source_dir/run_experiment.py" | awk '{print $1}')" \
    "$(sha256sum "$source_dir/resume_attempt.sh" | awk '{print $1}')" \
    "$(sha256sum "$source_dir/seal.py" | awk '{print $1}')"
  printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output" --resume-fits
  printf '> %q 2>&1\n' "$output/resume.log"
  printf '%q ' "$python" -B "$source_dir/seal.py" "$output" "$started"
  printf '\n'
} > "$resume_commands"
"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output" --resume-fits > "$resume_log" 2>&1
"$python" -B "$source_dir/seal.py" "$output" "$started"
