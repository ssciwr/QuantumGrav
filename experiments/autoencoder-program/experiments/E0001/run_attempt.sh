#!/bin/bash
set -euo pipefail

printf -v started '%(%s)T' -1 2>/dev/null || started="$(date +%s)"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
output='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0001/attempt-01'
python="$main/.venv/bin/python"

test "$(git -C "$audit" rev-parse HEAD)" = 'a6b54808e6340e252744ed56c5e88efaa6fb6249'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(stat -f %d "$output")" = "$(stat -f %d '/Volumes/Causal Set Silo')"
test "$(stat -f %d "$output")" != "$(stat -f %d "$audit")"
test -f "$output/storage-probe.txt"
test ! -e "$output/commands.txt"
mkdir "$output/tmp" "$output/cache"
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{
    printf '/bin/bash %q\n' "$source_dir/run_attempt.sh"
    printf 'export TMPDIR=%q XDG_CACHE_HOME=%q TORCH_HOME=%q PYTHONPATH=%q\n' \
        "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$PYTHONPATH"
    printf 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n'
    printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output"
    printf '> %q 2>&1\n' "$output/run.log"
    printf '%q ' "$python" -B "$source_dir/seal.py" "$output" "$started"
    printf '\n'
} > "$output/commands.txt"
{
    mount | awk 'index($0," on /Volumes/Causal Set Silo ("){print; n++} END{exit n!=1}'
    stat -f '%d %N' "$output" '/Volumes/Causal Set Silo' "$audit"
    df -k "$output"
    test "$(cd "$output" && pwd -P)" = "$output"
    cat "$output/storage-probe.txt"
} > "$output/storage-preflight.log"
"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output" > "$output/run.log" 2>&1 &
runner=$!
(sleep 1740 && kill -TERM "$runner" 2>/dev/null) &
timer=$!
trap 'kill "$timer" "$runner" 2>/dev/null || true' EXIT
wait "$runner"
kill "$timer" 2>/dev/null || true
wait "$timer" 2>/dev/null || true
trap - EXIT
"$python" -B "$source_dir/seal.py" "$output" "$started"
