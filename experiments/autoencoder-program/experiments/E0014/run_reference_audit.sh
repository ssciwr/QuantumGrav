#!/bin/bash
set -euo pipefail
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
fit="$archive/E0014/attempt-01"
out="$fit/reference-audit-02"
python="$main/.venv/bin/python"
test "$(shasum -a 256 "$fit/artifact-manifest.json" | awk '{print $1}')" = '42936263a69126bf9b05fc19d98c5bbb715366b85d70992cc073bb6d42082e12'
mkdir "$out"
cp "$source_dir/reference_audit.py" "$out/launch-reference_audit.py"
cp "$source_dir/seal_reference_audit.py" "$out/launch-seal.py"
cp "$fit/artifact-manifest.json" "$out/fit-artifact-manifest.snapshot.json"
export TMPDIR="$fit/tmp" XDG_CACHE_HOME="$fit/cache" TORCH_HOME="$fit/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
{
  printf 'command=bash %s/run_reference_audit.sh\n' "$source_dir"
  printf 'fit_manifest_sha256=%s\n' "$(shasum -a 256 "$fit/artifact-manifest.json" | awk '{print $1}')"
  shasum -a 256 "$source_dir/reference_audit.py" "$source_dir/seal_reference_audit.py" "$fit/artifact-manifest.json"
  printf 'python=%s\nPYTHONPATH=%s\ntmpdir=%s\ncache=%s\n' "$python" "$PYTHONPATH" "$TMPDIR" "$XDG_CACHE_HOME"
  printf '%q ' "$python" -B "$source_dir/reference_audit.py" --main-checkout "$main" --archive-root "$archive" --output "$out/reference-replay.json"
  printf '> %q 2>&1\n' "$out/run.log"
  printf '%q %q %q\n' "$python" "$source_dir/seal_reference_audit.py" "$out"
} > "$out/commands.txt"
"$python" -B "$source_dir/reference_audit.py" --main-checkout "$main" --archive-root "$archive" --output "$out/reference-replay.json" > "$out/run.log" 2>&1
"$python" -B "$source_dir/seal_reference_audit.py" "$out"
# The original fit seal must remain byte-identical.
test "$(shasum -a 256 "$fit/artifact-manifest.json" | awk '{print $1}')" = '42936263a69126bf9b05fc19d98c5bbb715366b85d70992cc073bb6d42082e12'
