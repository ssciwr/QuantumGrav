#!/bin/bash
set -euo pipefail
REPO=/private/tmp/quantumgrav-autoencoder-audit-fixes
MAIN='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
OUT='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0012/attempt-02'
PY="$MAIN/.venv/bin/python"
mkdir -p "$OUT/tmp" "$OUT/cache" "$OUT/launch"
export TMPDIR="$OUT/tmp" XDG_CACHE_HOME="$OUT/cache" TORCH_HOME="$OUT/cache/torch"
export PYTHONPATH="$REPO/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$REPO"
cp experiments/autoencoder-program/experiments/E0012/plan.md "$OUT/launch/plan.md"
cp experiments/autoencoder-program/experiments/E0012/repair.md "$OUT/launch/repair.md"
cp experiments/autoencoder-program/experiments/E0012/run_experiment.py "$OUT/launch/run_experiment.py"
cp experiments/autoencoder-program/experiments/E0012/run_attempt.sh "$OUT/launch/run_attempt.sh"
cp experiments/autoencoder-program/experiments/E0012/seal.py "$OUT/launch/seal.py"
cp "$OUT/attempt-01-preservation-snapshot.json" "$OUT/launch/attempt-01-preservation-snapshot.json"
{
  printf 'cd %q\n' "$REPO"
  printf '/bin/bash %q\n' "$REPO/experiments/autoencoder-program/experiments/E0012/run_attempt.sh"
  printf 'export TMPDIR=%q XDG_CACHE_HOME=%q TORCH_HOME=%q PYTHONPATH=%q\n' "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$PYTHONPATH"
  printf 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n'
  printf '%q -B %q --main-checkout %q --output %q\n' "$PY" "$REPO/experiments/autoencoder-program/experiments/E0012/run_experiment.py" "$MAIN" "$OUT"
  printf '%q -B %q --output %q\n' "$PY" "$REPO/experiments/autoencoder-program/experiments/E0012/seal.py" "$OUT"
} > "$OUT/commands.txt"
{
  printf 'head='; git rev-parse HEAD
  printf 'branch='; git branch --show-current
  printf 'plan_sha256='; shasum -a 256 experiments/autoencoder-program/experiments/E0012/plan.md
  printf 'repair_sha256='; shasum -a 256 experiments/autoencoder-program/experiments/E0012/repair.md
  printf 'runner_sha256='; shasum -a 256 experiments/autoencoder-program/experiments/E0012/run_experiment.py
  printf 'shell_sha256='; shasum -a 256 experiments/autoencoder-program/experiments/E0012/run_attempt.sh
  printf 'seal_sha256='; shasum -a 256 experiments/autoencoder-program/experiments/E0012/seal.py
  printf 'python='; "$PY" --version
  printf 'python_path=%s\n' "$PY"
  printf 'TMPDIR=%s\nXDG_CACHE_HOME=%s\nTORCH_HOME=%s\nPYTHONPATH=%s\n' "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$PYTHONPATH"
  printf 'OMP_NUM_THREADS=%s\nMKL_NUM_THREADS=%s\nOPENBLAS_NUM_THREADS=%s\n' "$OMP_NUM_THREADS" "$MKL_NUM_THREADS" "$OPENBLAS_NUM_THREADS"
} > "$OUT/launch/environment.txt"
{
  mount | rg 'Causal Set Silo'
  df -h '/Volumes/Causal Set Silo'
  stat -f 'worktree dev=%d fs=%T' "$REPO"
  stat -f 'archive dev=%d fs=%T' "$OUT"
  shasum -a 256 "$OUT/.e0012-attempt-02-write-probe"
} > "$OUT/storage-preflight.txt"
"$PY" -B experiments/autoencoder-program/experiments/E0012/run_experiment.py --main-checkout "$MAIN" --output "$OUT" 2>&1 | tee "$OUT/run.log"
"$PY" -B experiments/autoencoder-program/experiments/E0012/seal.py --output "$OUT"
