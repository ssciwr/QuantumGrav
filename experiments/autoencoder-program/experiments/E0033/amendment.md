# E0033 amendment: put the Julia build cache on a path without spaces

**Problem.** Attempt-01 stopped in the `gen` stage, before generating any data. `Pkg.develop` and `Pkg.precompile` failed while precompiling Pkg into the attempt's fresh depot. Julia's Downloads library rejects a `file://` URL that contains a space, and the archive volume `/Volumes/Causal Set Silo` has spaces. So any Julia depot, project or TMPDIR on that volume fails.

**Change.** Julia's depot, its project environment and its TMPDIR move to `/Users/fabianwagner/.cache/quantumgrav-e0033-julia/`. That path is on the internal disk, has no spaces, and is outside `/tmp`. The path holds only build caches and has no evidential role.

**Provenance.** Copy the environment's `Project.toml` and `Manifest.toml` into the attempt's `julia_env_record/`, together with:
- `versioninfo()`;
- `pkgdir(CausalSets)`;
- the CausalSets worktree's `git rev-parse HEAD` and `git status --porcelain`.

**Unchanged.**
- The generated data still goes to `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/train-extra-01/`. Writing a file to a path with spaces is not affected.
- All Python outputs, TMPDIR and caches stay in the attempt, as before.

**Failure evidence.** Keep the failed `julia_depot/` and empty `julia_env/` (9.8 MiB) in attempt-01 untouched. Rename `pipeline.log` to `pipeline.try1.log` and `logs/julia-env.log` to `logs/julia-env.try1.log`. Delete nothing, and create no symlinks.

**Continuation.**
- Continue in attempt-01. No data or results exist yet.
- The launch HEAD becomes this amendment's commit. Record both commits.
- The pipeline's launch copy is re-archived as `launch-pipeline.v2.sh`. The original `launch-pipeline.sh` stays as it is.
- The 5-hour cap still counts from the original start, 1796301225.
- Everything else in the plan is unchanged.
