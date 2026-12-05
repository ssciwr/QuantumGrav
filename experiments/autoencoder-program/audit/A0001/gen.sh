#!/bin/bash
# A0001 draw (adapted from E0039/pipeline.sh). Usage: gen.sh ATTEMPT_DIR   Draws 256 graphs, base seed 200000, 2 Julia threads (E0058 holds 2 of the 4-thread budget).
set -euo pipefail
out="$1"; started=$(date +%s)
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
data="$archive/data/audit-01"
julia='/Users/fabianwagner/.julia/juliaup/julia-1.13.4+0.aarch64.apple.darwin14/Julia-1.13.app/Contents/Resources/julia/bin/julia'
cs='/Users/fabianwagner/.codex/worktrees/sparse-links-causets/CausalSets.jl'
jc=/Users/fabianwagner/.cache/quantumgrav-a0001-julia
threads=2
export TMPDIR="$out/tmp" JULIA_DEPOT_PATH="$jc/depot:/Users/fabianwagner/.julia" JULIA_PKG_OFFLINE=true JULIA_PKG_PRECOMPILE_AUTO=0
say() { echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - started ))s] $*"; }
test "$(git -C "$cs" rev-parse HEAD | cut -c1-7)" = '67c21ae'
test -z "$(git -C "$cs" status --porcelain --untracked-files=no)"
git -C "$cs" rev-parse HEAD > "$out/causalsets-head.txt"; git -C "$cs" status --porcelain > "$out/causalsets-status-porcelain.txt" || true
shasum -a 256 "$cs/Project.toml" "$cs/Manifest.toml" > "$out/data-checks/readonly-inputs-before.sha256"
test "$(shasum -a 256 "$source_dir/generate.jl" | awk '{print $1}')" = 'd7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3'
"$julia" --version | tee "$out/julia-version.txt"
say "build Julia env (develop local CausalSets.jl)"
mkdir -p "$jc/env" "$jc/depot" "$jc/tmp"
TMPDIR="$jc/tmp" "$julia" --startup-file=no --project="$jc/env" -e 'using Pkg; Pkg.develop(path=ARGS[1]); Pkg.status(); Pkg.precompile()' "$cs" > "$out/logs/julia-env.log" 2>&1 || { cat "$out/logs/julia-env.log"; exit 1; }
mkdir -p "$out/julia_env_record"; cp "$jc/env/Project.toml" "$jc/env/Manifest.toml" "$out/julia_env_record/"
shasum -a 256 "$out/julia_env_record/Project.toml" "$out/julia_env_record/Manifest.toml" > "$out/julia_env-sha256.txt"
TMPDIR="$jc/tmp" "$julia" --startup-file=no --project="$jc/env" -e 'using InteractiveUtils, CausalSets; versioninfo(); println("pkgdir(CausalSets) = ", pkgdir(CausalSets))' > "$out/julia_env_record/versioninfo_and_pkgdir.txt" 2>&1
cp "$out/causalsets-head.txt" "$out/causalsets-status-porcelain.txt" "$out/julia_env_record/"
echo "$threads" > "$out/gen-threads.txt"
mkdir "$data"
cmd="JULIA_NUM_THREADS=$threads $julia --startup-file=no --project=$jc/env $source_dir/generate.jl $data/links.bin 256 64 200000"
echo "$cmd" > "$out/gen-command.txt"
say "DRAW: $cmd"
TMPDIR="$jc/tmp" JULIA_NUM_THREADS="$threads" "$julia" --startup-file=no --project="$jc/env" "$source_dir/generate.jl" "$data/links.bin" 256 64 200000 > "$data/generation.log" 2>&1 || { cat "$data/generation.log"; exit 1; }
cat "$data/generation.log"
say "thread-invariance sample with one thread"
TMPDIR="$jc/tmp" JULIA_NUM_THREADS=1 "$julia" --startup-file=no --project="$jc/env" "$source_dir/generate.jl" "$out/data-checks/threads1_first64.bin" 64 64 200000 > "$out/data-checks/threads1.log" 2>&1
shasum -a 256 "$cs/Project.toml" "$cs/Manifest.toml" > "$out/data-checks/readonly-inputs-after.sha256"
diff "$out/data-checks/readonly-inputs-before.sha256" "$out/data-checks/readonly-inputs-after.sha256"
test -z "$(git -C "$cs" status --porcelain --untracked-files=no)"
python="/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav/.venv/bin/python"
CS_COMMIT="$(cat "$out/causalsets-head.txt")" CS_STATUS="$(cat "$out/causalsets-status-porcelain.txt")" CS_CMD="$cmd" CS_THREADS="$threads" CS_JULIA="$(cat "$out/julia-version.txt")" CS_PATH="$cs" \
  "$python" -B -c '
import json,os
print(json.dumps({"generator_sha256":"d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3","plan_sha256":"7328567b490a67af1c510e5ec6b1c3906a04f31b7df59effcd3c31fe38045c58","causalsets_path":os.environ["CS_PATH"],"causalsets_commit":os.environ["CS_COMMIT"],"causalsets_status":os.environ["CS_STATUS"],"julia_version":os.environ["CS_JULIA"],"command":os.environ["CS_CMD"],"threads":int(os.environ["CS_THREADS"])},indent=2))' > "$out/gen-info.json"
say "draw done"
