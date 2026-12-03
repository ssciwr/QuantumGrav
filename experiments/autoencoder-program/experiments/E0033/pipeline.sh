#!/bin/bash
# E0033 pipeline stages. Usage: pipeline.sh ATTEMPT_DIR START_EPOCH stage [stage...]   (stages: gen checks preflight fit score)
# Started by run_attempt.sh, which supplies the kill timer. Any failing command stops the pipeline.
set -euo pipefail
out="$1"; started="$2"; shift 2
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
data="$archive/data/train-extra-01"
python="$main/.venv/bin/python"
julia='/Users/fabianwagner/.julia/juliaup/julia-1.13.4+0.aarch64.apple.darwin14/Julia-1.13.app/Contents/Resources/julia/bin/julia'
cs='/Users/fabianwagner/.codex/worktrees/sparse-links-causets/CausalSets.jl'
zoology='/Users/fabianwagner/Desktop/git_projects/Causal sets/CausalSetZoology'
pilot="$main/experiments/minkowski64-pilot"
mkdir -p "$out/tmp" "$out/cache" "$out/logs" "$out/data-checks"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" TORCH_HOME="$out/cache/torch"
export PYTHONPATH="$main/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
jc=/Users/fabianwagner/.cache/quantumgrav-e0033-julia  # amendment.md: space-free build-cache path
export JULIA_DEPOT_PATH="$jc/depot:/Users/fabianwagner/.julia" JULIA_PKG_OFFLINE=true JULIA_PKG_PRECOMPILE_AUTO=0
say() { echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - started ))s] $*"; }
runner_args=(--main-checkout "$main" --archive-root "$archive" --output "$out" --data-dir "$data" --start-epoch "$started")

stage_gen() {
  say "gen: verify CausalSets worktree"
  test "$(git -C "$cs" rev-parse HEAD | cut -c1-7)" = '67c21ae'
  test "$(git -C "$cs" branch --show-current)" = 'sparse_links_causets'
  test -z "$(git -C "$cs" status --porcelain --untracked-files=no)"
  git -C "$cs" rev-parse HEAD > "$out/causalsets-head.txt"; git -C "$cs" status --porcelain > "$out/causalsets-status-porcelain.txt" || true
  shasum -a 256 "$zoology/Project.toml" "$zoology/Manifest.toml" "$cs/Project.toml" "$cs/Manifest.toml" > "$out/data-checks/readonly-inputs-before.sha256"
  test "$(shasum -a 256 "$source_dir/generate.jl" | awk '{print $1}')" = 'd7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3'
  "$julia" --version | tee "$out/julia-version.txt"
  say "gen: build fresh Julia environment in the attempt (develop local CausalSets.jl)"
  mkdir -p "$jc/env" "$jc/depot" "$jc/tmp"
  TMPDIR="$jc/tmp" "$julia" --startup-file=no --project="$jc/env" -e 'using Pkg; Pkg.develop(path=ARGS[1]); Pkg.status(); Pkg.precompile()' "$cs" > "$out/logs/julia-env.log" 2>&1 || { cat "$out/logs/julia-env.log"; exit 1; }
  mkdir -p "$out/julia_env_record"; cp "$jc/env/Project.toml" "$jc/env/Manifest.toml" "$out/julia_env_record/"
  shasum -a 256 "$out/julia_env_record/Project.toml" "$out/julia_env_record/Manifest.toml" > "$out/julia_env-sha256.txt"
  TMPDIR="$jc/tmp" "$julia" --startup-file=no --project="$jc/env" -e 'using InteractiveUtils, CausalSets; versioninfo(); println("pkgdir(CausalSets) = ", pkgdir(CausalSets))' > "$out/julia_env_record/versioninfo_and_pkgdir.txt" 2>&1
  cp "$out/causalsets-head.txt" "$out/julia_env_record/causalsets-head.txt"; cp "$out/causalsets-status-porcelain.txt" "$out/julia_env_record/causalsets-status-porcelain.txt"
  load="$(sysctl -n vm.loadavg | awk '{print $2}')"; ncpu="$(sysctl -n hw.ncpu)"
  threads="$(awk -v l="$load" -v n="$ncpu" 'BEGIN{t=n-int(l+0.999); if(t>6)t=6; if(t<2)t=2; print t}')"
  say "gen: loadavg=$load ncpu=$ncpu threads=$threads"; echo "$threads" > "$out/gen-threads.txt"
  mkdir -p "$archive/data"; mkdir "$data"
  cmd="JULIA_NUM_THREADS=$threads $julia --startup-file=no --project=$jc/env $source_dir/generate.jl $data/links.bin 2688 64 100000"
  echo "$cmd" > "$out/gen-command.txt"
  TMPDIR="$jc/tmp" JULIA_NUM_THREADS="$threads" "$julia" --startup-file=no --project="$jc/env" "$source_dir/generate.jl" "$data/links.bin" 2688 64 100000 > "$data/generation.log" 2>&1 || { cat "$data/generation.log"; exit 1; }
  cat "$data/generation.log"
  say "gen: thread-invariance sample with one thread"
  TMPDIR="$jc/tmp" JULIA_NUM_THREADS=1 "$julia" --startup-file=no --project="$jc/env" "$source_dir/generate.jl" "$out/data-checks/threads1_first64.bin" 64 64 100000 > "$out/data-checks/threads1.log" 2>&1
  say "gen: unchanged pilot generator, first 64 seeds (pinned CausalSetZoology project, read-only use)"
  test "$(shasum -a 256 "$pilot/generate.jl" | awk '{print $1}')" = '473b79a628389447e0a2f08e96fe767ba85db21d494b6895554dd545d7196a75'
  set +e
  TMPDIR="$jc/tmp" JULIA_NUM_THREADS=1 "$julia" --startup-file=no --compiled-modules=existing --pkgimages=existing --project="$zoology" "$pilot/generate.jl" "$out/data-checks/pilot_generator_first64.bin" 64 64 100000 > "$out/data-checks/pilot_generator.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "pilot generator with existing-only flags failed (rc=$rc); retrying with normal precompilation into the attempt depot" >> "$out/data-checks/pilot_generator.log"
    TMPDIR="$jc/tmp" JULIA_NUM_THREADS=1 "$julia" --startup-file=no --project="$zoology" "$pilot/generate.jl" "$out/data-checks/pilot_generator_first64.bin" 64 64 100000 >> "$out/data-checks/pilot_generator.log" 2>&1
    echo "retry rc=$?" >> "$out/data-checks/pilot_generator.log"
  fi
  set -e
  shasum -a 256 "$zoology/Project.toml" "$zoology/Manifest.toml" "$cs/Project.toml" "$cs/Manifest.toml" > "$out/data-checks/readonly-inputs-after.sha256"
  diff "$out/data-checks/readonly-inputs-before.sha256" "$out/data-checks/readonly-inputs-after.sha256"
  test -z "$(git -C "$cs" status --porcelain --untracked-files=no)"
  CS_COMMIT="$(cat "$out/causalsets-head.txt")" CS_STATUS="$(cat "$out/causalsets-status-porcelain.txt")" CS_CMD="$cmd" CS_THREADS="$threads" CS_JULIA="$(cat "$out/julia-version.txt")" CS_PATH="$cs" \
    "$python" -B -c '
import json,os
print(json.dumps({"generator_sha256":"d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3","plan_sha256":"155f403c494ad37a30f51c29949989c5e1c43282a77cb0e445270fcdf66fd15a","causalsets_path":os.environ["CS_PATH"],"causalsets_commit":os.environ["CS_COMMIT"],"causalsets_branch":"sparse_links_causets","causalsets_status":os.environ["CS_STATUS"],"julia_version":os.environ["CS_JULIA"],"command":os.environ["CS_CMD"],"threads":int(os.environ["CS_THREADS"])},indent=2))' > "$out/gen-info.json"
}
stage_checks() {
  say "checks: data checks 1-5 and sealing of $data"
  "$python" -B "$source_dir/check_data.py" "$data" "$out" "$out/gen-info.json" "$main" > "$out/data-checks/check_data.log" 2>&1 || { tail -80 "$out/data-checks/check_data.log"; exit 1; }
  tail -3 "$out/data-checks/check_data.log"
}
stage_preflight() { say "preflight"; "$python" -B "$source_dir/run_experiment.py" --mode preflight "${runner_args[@]}" > "$out/logs/preflight.log" 2>&1 || { tail -60 "$out/logs/preflight.log"; exit 1; }; tail -5 "$out/logs/preflight.log"; }
stage_fit() {
  say "fit: seeds 7 and 17 in parallel processes"
  "$python" -B "$source_dir/run_experiment.py" --mode fit --seed 7 "${runner_args[@]}" > "$out/logs/fit-7.log" 2>&1 & p7=$!
  "$python" -B "$source_dir/run_experiment.py" --mode fit --seed 17 "${runner_args[@]}" > "$out/logs/fit-17.log" 2>&1 & p17=$!
  r7=0; r17=0; wait $p7 || r7=$?; wait $p17 || r17=$?
  say "fit exit codes: seed7=$r7 seed17=$r17"
  if [ $r7 -ne 0 ] || [ $r17 -ne 0 ]; then tail -30 "$out/logs/fit-7.log" "$out/logs/fit-17.log"; exit 1; fi
}
stage_score() { say "score"; "$python" -B "$source_dir/run_experiment.py" --mode score "${runner_args[@]}" > "$out/logs/score.log" 2>&1 || { tail -60 "$out/logs/score.log"; exit 1; }; tail -3 "$out/logs/score.log"; }
for s in "$@"; do "stage_$s"; done
say "stages done: $*"
