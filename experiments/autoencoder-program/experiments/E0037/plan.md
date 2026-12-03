# E0037 doubled training pool at a fixed update budget

## Question and control

E0033's 3,072-graph pool gave the largest single gain of the program, +0.0118660 over E0032 at the same update budget. Does doubling the pool again, to 6,144 graphs, help further at the same 17,280 updates? The control is the sealed E0033 raw pair.

**Pool.** Rows 0–3071 are E0033's pool in its exact row order. Rows 3072–6143 are 3,072 new graphs, in sample order.

**Schedule.**
- Each pass is a fresh per-seed `randperm(6144)` from the same per-seed order generator as E0033.
- A pass is 192 batches of 32, and the run makes 90 passes, so 17,280 updates.
- Duals are presented on even passes (1-based), as in E0033.
- Each graph therefore gets 45 presentations in each orientation.

Validation falls every 12 updates, for 1,441 looks. Everything else is E0033's: optimizer, rate, clip, loss, EMA, selection and scoring. The pool size and its consequences (fewer repeats per graph, 192-update orientation blocks) are the factor.

## Inputs and ownership

- **Checkout.** Use the ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Base `5ece9a4`; record the launch commit and this plan's SHA-256. Do not create a worktree or switch branches.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0037/`. The coordinator owns Git and the ledger. Never stage, move or delete the untracked `analysis/` folder.
- **References.**
  - E0033's `generate.jl` (SHA-256 `d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3`), `check_data.py` and `pipeline.sh`.
  - E0036's runner (`run_experiment.py`, SHA-256 `2ac81b74a2d7754835ba0073ad77003e92f8f06ecc0051e255640afa2819453d`), together with its `launch.py`, `seal.py` and `verify_seal.py`.
  - Use E0036's runner with the E0033 orientation rule: whole passes in one orientation. Copying the generator unchanged is preferred, and a copy must keep its bytes. Keep historical sources and archives read-only.
- **Archive.** Use `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Lock these manifests and verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |

  Retain the transitive input locks in E0036.
- **Control.** The E0033 raw checkpoint hashes are `a5907a2f59541461b86f3252ca1383f9a81cd8f365f4cb17fb6164429b1c800b` (seed 7) and `ad76361a56d6951d404f4d9cd24cd8e49149bb6aeceee130fbff6bb5f98ff2d0` (seed 17). The locked `(look, cutoff, F1)` values are `(1425, 0.60, 0.8941283617168665)` and `(1434, 0.56, 0.8956108475103974)`.
- **Fit setup.**
  - Seeds 7 and 17 start at their exact E0023 weights with fresh Adam moments.
  - Unchanged from E0033: batch 32, clip 10, negative-pair coefficient 0.25, the frozen decoder and likelihood caches, EMA decay 0.99, and constant Adam 0.001 with no weight decay.
  - Use the same 64 development recipients in exact order.
  - Run deterministic CPU with one thread per seed. The two seeds may run in parallel processes.
  - Keep the historical test payloads and metrics unread.

## New data

- **Draw.** 3,072 graphs of 64 atoms with base seed 102688. Sample k uses `Xoshiro(102688 + k)` for k = 1…3,072, so the seeds are 102689–105760. They are disjoint from the pilot seeds, from train-extra-01 (100001–102688) and from the confirmation range starting at 1,000,000.
- **Generator.** Run the E0033 generator with the user's local CausalSets.jl, `~/.codex/worktrees/sparse-links-causets/CausalSets.jl`, at commit 67c21ae. Before generating, record its `git rev-parse HEAD` and `git status --porcelain`; it must be clean at 67c21ae. Use Julia 1.13.4 with `--startup-file=no` and at most 6 threads.
- **Julia environment.** Following the E0033 amendment, the Julia depot, environment and TMPDIR go on the space-free internal path `/Users/fabianwagner/.cache/quantumgrav-e0037-julia/`. Copy `Project.toml`, `Manifest.toml`, `versioninfo()` and `pkgdir(CausalSets)` into the attempt's `julia_env_record/`.
- **Output.** Write the data only to `data/train-extra-02/` on the external volume. Seal it there separately with its own `artifact-manifest.json`, and read it back. Generated data does not count toward the 500 MiB run cap.
- **Data checks.** Stop before any fit if any of these fails. They are E0033's checks, extended to the larger pool:
  1. **Thread invariance.** Generate the first 64 samples single-threaded; the bytes must equal the threaded file's corresponding records exactly.
  2. **Validity.** Every graph passes the generator's assertions, and the binary parses into 3,072 graphs of 64 atoms.
  3. **Disjointness.** No new graph's ordered-cover fingerprint equals:
     - another new graph's;
     - one of the 3,072 E0033 pool graphs', or one of their duals';
     - one of the 64 development graphs';
     - one of the new duals'.

     Report self-dual new graphs. Do not read the pilot test fold.
  4. **Distribution.** Compare the new graphs with the 384 pilot training graphs. Use two-sample Kolmogorov–Smirnov tests on the link count, maximum in-degree, maximum out-degree and longest chain. Stop if any p-value is below 0.001.
  5. **Seed range (descriptive).** Report the seed range and confirm it does not overlap train-extra-01's.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Run a create, write, fsync, read-back and remove probe.
   - Use a new `E0037/attempt-01/` for every run file, log, scratch file and cache, except the Julia build cache described above.
   - Use `.venv/bin/python -B`, with TMPDIR set inside the attempt.
   - Before each launch, save snapshots of the executed sources, dependency hashes, plan identifiers, the environment and the command lines. Preserve the bytes and logs of any failed launch.
2. **Generation and data checks,** as above. Seal `data/train-extra-02/`.
3. **Preflight.**
   - **Pool-size equivalence.** With the pool restricted to E0033's 3,072 rows, run 24 updates per seed through the candidate code path. It must agree exactly with E0033: batches, sources, raw state hashes, and raw/EMA validation NLL at looks 0–2.
   - **Full pool, 24 updates.** Each pass must be a permutation of 0–6143. Assert that the new rows load and that every dual row equals the flipped and transposed original.
   - **Inherited checks.** Check frozen tensors. Run perturb-and-restore with cached versus uncached validation vectors, both while perturbed and at look zero.
   - **Control replay.** Replay both E0033 raw states at their locked cutoffs, within `1e-6` mean F1, with per-graph grids equal to the archived grids.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously from E0023: one Adam, 17,280 calls.
   - Save the full batch-index trace and the per-pass orientation. Assert that every pass covers all 6,144 rows once, and that each graph gets 45 presentations per orientation.
   - At the end, record each initialized parameter's actual Adam step count and assert that it is 17,280. Assert one group, zero weight decay and constant rate 0.001.
   - Decoder tensors must stay bitwise frozen. Save both trajectories, the selected states and timings before scoring.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.** Identical to E0036:
   - Primary selection is the earliest raw-NLL minimum over looks 0–1,440. Track the EMA minimum separately.
   - Calibrate cutoffs 0.01–0.99, breaking ties toward the lowest. Score E0033 at its locked cutoffs.
   - Run the callback equivalence, free target substitution, cyclic-shuffle and cover-validity checks.
   - Save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary contrast.** Candidate raw minus E0033 raw: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondary contrasts.** EMA minus control raw; EMA minus own raw; raw matched minus shuffled.
   - **Threshold diagnostics.** Threshold-only split-half cross-fitting (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed.
   - **NLL medians.** Raw development NLL medians over looks 600–720 and 1,320–1,440, beside E0033's.
   - **Caps.** Wall limit five hours from the first launch, generation included; run-stage deadline four hours fifty minutes; 500 MiB for the attempt.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal the attempt and read it back.
   - **Report.** Commands, paths and digests (attempt and data manifests), runtime and bytes, every gate, the data-check statistics, all contrasts, any deviations, and the first unresolved failure if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from three to four. Any future C0002 cohort must also be checked for overlap with train-extra-02 and its duals.
