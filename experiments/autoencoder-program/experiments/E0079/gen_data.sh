#!/bin/bash
# E0079 data generation (adapted from E0039/pipeline.sh stage_gen). Usage: gen_data.sh NAME BASE_SEED  (NAME = train-extra-04 | train-extra-05)
set -euo pipefail
name="$1"; seed="$2"
src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
att='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0079/attempt-01'
data="/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/$name"
jc="$HOME/.cache/quantumgrav-e0079-julia"; julia=/Users/fabian/.juliaup/bin/julia
d="$att/data-gen/$name"; mkdir -p "$d/data-checks"
export JULIA_DEPOT_PATH="$jc/depot:/Users/fabian/.julia" JULIA_PKG_OFFLINE=true JULIA_PKG_PRECOMPILE_AUTO=0 TMPDIR="$jc/tmp"
test "$(shasum -a 256 "$src/generate.jl" | awk '{print $1}')" = 'd7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3'
threads=6
mkdir "$data"   # fails if it exists: never overwrite
cmd="JULIA_NUM_THREADS=$threads $julia --startup-file=no --project=$jc/env $src/generate.jl $data/links.bin 6144 64 $seed"
echo "$cmd" > "$d/gen-command.txt"; echo $threads > "$d/gen-threads.txt"; $julia --version > "$d/julia-version.txt"
JULIA_NUM_THREADS=$threads $julia --startup-file=no --project="$jc/env" "$src/generate.jl" "$data/links.bin" 6144 64 "$seed" > "$data/generation.log" 2>&1
cat "$data/generation.log"
JULIA_NUM_THREADS=1 $julia --startup-file=no --project="$jc/env" "$src/generate.jl" "$d/data-checks/threads1_first64.bin" 64 64 "$seed" > "$d/data-checks/threads1.log" 2>&1
echo done
