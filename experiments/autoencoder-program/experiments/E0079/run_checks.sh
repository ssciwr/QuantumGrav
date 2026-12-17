#!/bin/bash
# Usage: run_checks.sh NAME   (runs mk_gen_info.py and check_data.py; seals the data directory)
set -euo pipefail
name="$1"; src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; repo="$(cd "$src/../../../.." && pwd -P)"
A='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0079/attempt-01/data-gen'
D='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data'
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH="$repo/QuantumGravPy/src"
"$repo/QuantumGravPy/.venv-intel/bin/python" -B "$src/mk_gen_info.py" "$A/$name"
"$repo/QuantumGravPy/.venv-intel/bin/python" -B "$src/check_data.py" "$D/$name" "$A/$name" "$A/$name/gen-info.json" "$repo" "$name" > "$A/$name/check_data.log" 2>&1 || { tail -60 "$A/$name/check_data.log"; exit 1; }
tail -3 "$A/$name/check_data.log"
