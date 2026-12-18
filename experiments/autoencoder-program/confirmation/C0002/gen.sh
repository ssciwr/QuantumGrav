#!/bin/bash
# C0002 generator wrapper (adapted from A0001/gen.sh and E0079/gen_data.sh; paths as E0079 set them up on this host).
# Usage: gen.sh ATT_DIR DATA_DIR COUNT BASE_SEED
#   ATT_DIR  existing attempt directory (gets data-checks/, gen-*.txt, gen-info.json, julia_env_record/)
#   DATA_DIR new data directory (created here with mkdir: fails if it exists, never overwritten)
# Generator: experiments/E0039/generate.jl (SHA-256 d7776277...) with CausalSets.jl commit 67c21ae2... exported by `git archive`
# from the local clone, which stays on main (no checkout, no worktree). Julia env and TMPDIR live under ~/.cache/quantumgrav-c0002-julia/.
set -euo pipefail
att="$1"; data="$2"; count="$3"; seed="$4"
src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
gen="$(cd "$src/../../experiments/E0039" && pwd -P)/generate.jl"
cs='/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/CausalSets.jl'
commit=67c21ae2f462326e6a27aa8470f06c466da59cbe; tree=803a38246018b0ad3114c8a6491940e60b1e9a23
jc="$HOME/.cache/quantumgrav-c0002-julia"; julia=/Users/fabian/.julia/juliaup/julia-1.13.2+0.x64.apple.darwin14/Julia-1.13.app/Contents/Resources/julia/bin/julia; threads=4   # pinned to the 1.13.2 binary E0079 and the smoke runs used (not the juliaup launcher)
export TMPDIR="$jc/tmp" JULIA_DEPOT_PATH="$jc/depot:$HOME/.julia" JULIA_PKG_OFFLINE=true JULIA_PKG_PRECOMPILE_AUTO=0
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$jc/depot" "$jc/tmp" "$att/data-checks" "$att/julia_env_record"
test "$("$julia" --version)" = 'julia version 1.13.2'
test "$(shasum -a 256 "$gen" | awk '{print $1}')" = 'd7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3'
test "$(git -C "$cs" branch --show-current)" = main
test "$(git -C "$cs" rev-parse "$commit^{tree}")" = "$tree"
dir="$jc/CausalSets.jl-67c21ae"
if [ ! -d "$dir" ]; then
  git -C "$cs" archive --format=tar --prefix=CausalSets.jl-67c21ae/ "$commit" > "$jc/CausalSets.jl-67c21ae.tar"
  shasum -a 256 "$jc/CausalSets.jl-67c21ae.tar" > "$jc/archive.sha256"
  tar -xf "$jc/CausalSets.jl-67c21ae.tar" -C "$jc"
fi
if [ ! -f "$jc/env/Manifest.toml" ]; then
  say "build Julia env (develop the exported CausalSets.jl)"
  mkdir -p "$jc/env"
  "$julia" --startup-file=no --project="$jc/env" -e 'using Pkg; Pkg.develop(path=ARGS[1]); Pkg.status(); Pkg.precompile()' "$dir" > "$jc/env-setup.log" 2>&1 || { cat "$jc/env-setup.log"; exit 1; }
fi
cp "$jc/env/Project.toml" "$jc/env/Manifest.toml" "$jc/env-setup.log" "$jc/archive.sha256" "$att/julia_env_record/" 2>/dev/null || true
shasum -a 256 "$jc/env/Project.toml" "$jc/env/Manifest.toml" > "$att/julia_env-sha256.txt"
# compare the resolved package set with E0079's environment (same generator recipe), ignoring the path of the developed package
e79="$HOME/.cache/quantumgrav-e0079-julia/env/Manifest.toml"
if [ -f "$e79" ]; then
  diff <(sed -e 's#quantumgrav-e0079-julia#X#g;/^manifest_format/d;/^project_hash/d' "$e79") <(sed -e 's#quantumgrav-c0002-julia#X#g;/^manifest_format/d;/^project_hash/d' "$jc/env/Manifest.toml") > "$att/julia_env_record/manifest-diff-vs-E0079.txt" && echo identical >> "$att/julia_env_record/manifest-diff-vs-E0079.txt" || true
fi
# enforced: the export must be identical to E0079's export tree (same generator recipe); any difference or a missing reference stops before the draw
e79x="$HOME/.cache/quantumgrav-e0079-julia/CausalSets.jl-67c21ae"
test -d "$e79x" || { echo "E0079 export tree missing: cannot enforce the export comparison"; exit 1; }
if diff -r "$e79x" "$dir" > "$att/julia_env_record/export-diff-vs-E0079.txt"; then echo identical >> "$att/julia_env_record/export-diff-vs-E0079.txt"; else echo "export tree differs from E0079's"; exit 1; fi
"$julia" --version | tee "$att/julia-version.txt"
echo "$threads" > "$att/gen-threads.txt"
git -C "$cs" rev-parse HEAD > "$att/causalsets-clone-head.txt"; git -C "$cs" branch --show-current > "$att/causalsets-clone-branch.txt"
mkdir "$data"   # fails if it exists: never overwrite
cmd="JULIA_NUM_THREADS=$threads $julia --startup-file=no --project=$jc/env $gen $data/links.bin $count 64 $seed"
echo "$cmd" > "$att/gen-command.txt"
say "DRAW: $cmd"
/usr/bin/time -l -o "$att/gen-time.txt" env JULIA_NUM_THREADS="$threads" "$julia" --startup-file=no --project="$jc/env" "$gen" "$data/links.bin" "$count" 64 "$seed" > "$data/generation.log" 2>&1 || { cat "$data/generation.log"; exit 1; }
cat "$data/generation.log"
n1=$(( count < 64 ? count : 64 ))
say "thread-invariance sample (1 thread, first $n1)"
/usr/bin/time -l -o "$att/data-checks/threads1-time.txt" env JULIA_NUM_THREADS=1 "$julia" --startup-file=no --project="$jc/env" "$gen" "$att/data-checks/threads1_first64.bin" "$n1" 64 "$seed" > "$att/data-checks/threads1.log" 2>&1
cat > "$att/gen-info.json" <<EOF
{"generator": "experiments/E0039/generate.jl", "generator_sha256": "d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3",
 "causalsets_commit": "$commit", "causalsets_tree": "$tree", "causalsets_export": "$dir (git archive of the local clone, which stayed on $(cat "$att/causalsets-clone-branch.txt"))",
 "causalsets_archive_tar_sha256": "$(awk '{print $1}' "$jc/archive.sha256")", "julia_version": "$(cat "$att/julia-version.txt")", "command": "$cmd", "threads": $threads,
 "count": $count, "base_seed": $seed, "thread_invariance_samples": $n1}
EOF
say "generation done"
