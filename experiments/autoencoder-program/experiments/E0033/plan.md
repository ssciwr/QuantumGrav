# E0033: an eight-times-larger fresh training pool at E0032's update budget

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan.

- **Worker:** a fresh Claude Sonnet 5.5 at low effort. It reads `AGENTS_claude.md` and `guidelines_claude.md` first, and records the plan's commit and SHA-256 in the attempt.
- **Where it writes:** new source only under `experiments/autoencoder-program/experiments/E0033/`. Generated data goes only to the external drive.
- **Ownership:** the coordinator owns Git and the ledger.

The user decided the conditions for this record on 2026-12-03 (see the ledger's program state):

- extra training data may be generated;
- generation uses the local CausalSets.jl with its own `SparseLinksCauset` and no CausalSetZoology;
- generated data is stored on the external drive only;
- the time cap is 5 hours;
- independent work may run in parallel processes.

## Question and the single change

E0032 cut overfitting by presenting each training graph's time reversal. Its development NLL was still falling at epoch 1,440. The training set is only 384 graphs.

**Does training on 3,072 graphs improve the E0032 incumbent by the qualifying margin?** The pool is the 384 originals plus 2,688 fresh independent sprinklings from the same distribution. The comparison keeps E0032's recipe and its exact update budget.

**The single change is the training pool,** from 384 to 3,072 graphs. The time-reversal augmentation stays: every graph, original or new, is presented as its order dual in even-numbered passes. Everything else matches E0032:

- the start from the E0023 states, with seeds 7 and 17;
- batch 32 and 17,280 updates;
- Adam at a constant 1e-3, unmodified and observed by the step pre-hook;
- clip 10;
- negative-pair coefficient 0.25 with `e0003.omitted_pairs`;
- likelihood caches from the E0019 reference model, built the same way for every pool graph and its dual;
- EMA tracking at decay 0.99;
- the validation callback on the original 64 development graphs.

**Order and cadence.** `e0002.fit` hardcodes `randperm(384)` and validates once per pass. The runner therefore uses its own loop, `fit_pool`, which copies `e0002.fit`'s update semantics exactly.

- A pass is `randperm(3072, generator=order)` split into 96 batches, with `order = torch.Generator().manual_seed(seed)`.
- Even-numbered passes use duals.
- Over 180 passes this gives 17,280 updates.
- Validation, the raw and EMA curve points, state hashes and selection candidates fall every 12 updates. That gives 1,441 looks, 0 to 1,440, the same number of selection looks as E0032.

## Equivalence gate for `fit_pool`

Run this before the main fit. With the pool restricted to the original 384 graphs and validation every 12 updates, `fit_pool` must reproduce E0032 exactly for each seed's first 24 updates (epochs 0–2):

- the batch trace;
- the dual and original source pattern;
- the raw-state hashes at looks 0, 1 and 2;
- the development NLL values.

The E0032 reference files:

- seed 7: under `E0032/attempt-01/7/`;
- seed 17: under `E0032/attempt-02/17/`.

Take their digests from the respective manifests. Stop if any of these fails.

## New training data

**Generator:** `experiments/autoencoder-program/experiments/E0033/generate.jl`. It is the pilot generator with two changes:

- the links come from `CausalSets.SparseLinksCauset`;
- samples are generated in threads and written in sample order.

It keeps every validity assertion.

**Julia environment:**

- Build a fresh environment inside the attempt. In it, `Pkg.develop(path=...)` the user's local `~/.codex/worktrees/sparse-links-causets/CausalSets.jl`, at commit 67c21ae and branch `sparse_links_causets`.
- Record its `git rev-parse HEAD` and `git status --porcelain`. Stop if HEAD is not 67c21ae or tracked files are modified.
- Use a writable depot inside the attempt, with the existing user depot appended read-only.
- Never modify the CausalSets.jl worktree, CausalSetZoology or their manifests.
- Use Julia 1.13.4 with `--startup-file=no` and `JULIA_NUM_THREADS` set to the free cores, at most 6.

**Draw:** 2,688 graphs, 64 atoms, base seed 100000. Sample k therefore uses `Xoshiro(100000 + k)` for k = 1…2,688. These seeds are disjoint from the pilot seeds 64001–64512 and from the confirmation range starting at 1,000,000.

**Destination:** write the binary to `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/train-extra-01/`, outside the attempt. Seal that directory with its own `artifact-manifest.json`, recording:

- the generator SHA-256;
- the CausalSets commit and path;
- the Julia version;
- the command and thread count;
- per-graph seeds, ordered-cover fingerprints computed as in B0000, and edge counts.

The 500 MiB cap does not apply to this directory. It should be a few MiB in any case.

**Data checks.** Stop before any fit if any of these fails.

1. **Thread invariance.** Generate the first 64 samples with `JULIA_NUM_THREADS=1`. The bytes must equal the threaded file's corresponding records exactly.
2. **Validity.** Every graph passes the generator's assertions, and the binary parses into 2,688 graphs of 64 atoms.
3. **Disjointness.** Compare ordered-cover fingerprints:
   - no new graph's fingerprint equals another new graph's;
   - none equals one of the 384 pilot training or 64 development fingerprints;
   - none equals one of the 2,688 new duals;
   - none equals one of the 384 pilot training duals.
   Report any self-dual new graphs. Do not read the pilot test fold.
4. **Distribution.** Compare the new graphs with the 384 pilot training graphs on:
   - the number of cover links;
   - the maximum in-degree and out-degree;
   - the longest-chain length.
   Use two-sample Kolmogorov–Smirnov tests. Stop and report if any p-value is below 0.001. In that case, report means and quantiles too.
5. **Implementation agreement (descriptive).** For the first 64 new seeds, also run the unchanged pilot generator, `experiments/minkowski64-pilot/generate.jl`, with its pinned environment. Use the same writable-depot setup, and do not update or modify any package. Report whether its edge lists are byte-identical to the local generator's. Either outcome is allowed. If they differ, the distribution check is the gate.

## Fit and selection

Run the two seeds as two parallel processes, each with deterministic CPU and one thread. Each process saves the following before scoring:

- the trace and the per-batch source log;
- the raw and EMA curves at 1,441 looks;
- the raw-state hashes;
- the per-update learning rates;
- both selected checkpoints;
- the fit timing.

Put `fit_pool`'s internal outputs, if any, in `fit/ema_selected_internal/` with a README line.

**Selection:**

- **Primary:** the earliest minimum of raw development NLL over looks 0–1,440. Calibrate its threshold on 0.01–0.99, taking the highest development mean F1 and breaking ties toward the lowest threshold.
- **Secondary:** the EMA minimum, calibrated in the same way.

## Contrasts

Average the seed differences within each graph, then bootstrap the 64 graphs 10,000 times with `default_rng(20261202)`.

- **Primary:** raw candidate − E0032 raw (the incumbent) under the standard rule.
- **Secondary:**
  - EMA − E0032 raw;
  - EMA − raw;
  - matched − shuffled for the primary.
- **Descriptive:**
  - threshold-only cross-fitted and leave-one-out versions of the primary, from the 99-threshold per-graph grids, using E0030's preregistered split `default_rng(20261204).permutation(64)`;
  - development NLL block medians over looks 600–720 and 1,320–1,440, next to E0032's.

**Counting policy, fixed in advance.** A qualifying result promotes the candidate and resets the count. Any other valid result counts as a non-improvement, raising the count from 0 to 1.

**Confirmation note.** Any future C0002 cohort must also be checked for overlap with the new training graphs.

## Scoring speed-up and timing (no evidential role)

**Process pool for grids.** Compute the 99-threshold grids with a process pool over thresholds. Each job is one rollout of the 64-graph batch at one threshold, so the batches are unchanged. Gate: the pooled grids for the replayed E0032 raw states must equal E0032's archived grids exactly. If they do not, fall back to the sequential path and report it.

**Timing benchmark.** On one E0032 raw state, time:

- the full 99-threshold grid four ways: sequential CPU, the process pool, a stacked 6,336-row batch on CPU, and a stacked batch on MPS;
- 100 training updates at batch 32 on CPU and on MPS.

Report wall times and the maximum absolute F1 difference from the sequential grid. These numbers only inform the coordinator. Nothing evidential runs on MPS.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify every digest before loading.

**E0032, the incumbent.** Seed 7 comes from attempt-01 and seed 17 from attempt-02.

| Item | SHA-256 |
| --- | --- |
| `E0032/attempt-01/artifact-manifest.json` | `2568e1215805384c0bb4011d5efc4919292cac4cd6cb8e4e3866f52ab8021ad0` |
| `E0032/attempt-02/artifact-manifest.json` | `149cf763253fb057de9cadffac998eeb9ef52100d845a38cda69384c643d244b` |

| Checkpoint | SHA-256 | Epoch | Locked threshold / F1 |
| --- | --- | ---: | --- |
| `attempt-01/7/raw/checkpoint.pt` | `0e773bc43c8e629d46104165f18f8a991b9ad50f2030b104ef777b1e59930bdf` | 1402 | 0.55 / 0.8850148404017091 |
| `attempt-02/17/raw/checkpoint.pt` | `2d3a67bccb24639e86e7d5e2dee27ce8c1df717c90a024bab505d52791d98848` | 1415 | 0.56 / 0.8809924004599452 |

**E0023, the start.**

| Item | SHA-256 | Locked threshold / F1 |
| --- | --- | --- |
| `E0023/attempt-01/artifact-manifest.json` | `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6` | |
| `7/candidate/checkpoint.pt` | `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee` | 0.56 / 0.8632742138579488 |
| `17/candidate/checkpoint.pt` | `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9` | 0.56 / 0.8544828649610281 |

**Frozen sources.**

| Source | SHA-256 |
| --- | --- |
| `E0032/run_experiment.py` (starting point) | `467fde3f07fbe893d78ce7d2a58296cab8141c4af539e2df9360b785e2c8e85a` |
| `E0032/run_experiment_attempt02.py` (starting point) | `4c8ba6764300a43de0f353545d7a8c7d64e7ce79e8921cb004d096aa42dcd0bb` |
| `E0019/run_experiment.py` (imported unchanged) | `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5` |
| decoder | `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf` |
| B0000 `artifact-manifest.json` | `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036` |
| `baseline/run.py` | `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a` |
| split | `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` |
| pilot `generate.jl` | `473b79a628389447e0a2f08e96fe767ba85db21d494b6895554dd545d7196a75` |

Record the E0033 `generate.jl` SHA-256 from this commit.

**Data access.**

- Fit on the 384 pilot training graphs, the 2,688 new graphs and all their duals.
- Use the 64 development graphs only for validation and scoring.
- Never touch the pilot test fold or any confirmation data.

## Runner requirements

Start from E0032's attempt-02 runner. Keep:

- strict loading;
- frozen-tensor equality to the cache model for every scored state;
- the altered-target assertion;
- computed flags;
- correct E0033 IDs;
- the launch copy equal to the executed runner, asserted at start;
- the full 99-threshold per-graph grids saved for every scored state;
- a storage probe named for E0033;
- every bookkeeping file kept inside the attempt;
- the sealer's own output kept outside the manifested set;
- a failed launch's directory preserved rather than deleted. Use `attempt-02` for a relaunch.

## Ordered execution

1. **Archive setup.**
   - Probe the mount, device and capacity, and write, fsync and read back in a new, unused `E0033/attempt-01/`.
   - Send all outputs, scratch, temporary files, caches and the Julia depot there.
   - Use `python -B`, with TMPDIR set inside the attempt. Write nothing to `/tmp` or `/private/tmp`.
   - Archive the launch bytes, commands, environment and the plan hash.
2. **Generation.** Generate the data and run data checks 1–5. Seal `data/train-extra-01/`.
3. **Preflight.**
   - Replay E0032 raw, E0032 EMA and E0023 at their locked values to within 1e-6.
   - Check the frozen tensors and run the epoch-zero diagnostics.
   - Run the `fit_pool` equivalence gate.
   - Run the process-pool grid gate and the timing benchmark.
   - Proceed autonomously on success.
4. **Fit.** Run both seeds in parallel. Expect several times E0032's per-seed time, because the caches cover 6,144 graphs. Validation and update counts are unchanged.
5. **Score and analyse,** as described above.
6. **Caps and seal.**
   - The caps are 5 hours of wall time for the whole record and 500 MiB for the attempt directory.
   - Use a kill timer of 4 h 50 min.
   - Seal `artifact-manifest.json` with ID E0033 and read back every artifact.
   - The report covers:
     - the CausalSets commit and environment;
     - the data-check results, including KS statistics and p-values, the self-dual count and implementation agreement;
     - the data manifest SHA-256;
     - the equivalence and pool gates;
     - the timing benchmark;
     - the selected epochs and thresholds;
     - all contrasts with intervals and seed deltas, and the standard-rule verdict;
     - the descriptive estimates and NLL block medians;
     - the source and manifest SHA-256s;
     - the wall time and size;
     - any deviations.
   - On failure, stop with the evidence saved and ask the coordinator before any replacement run.
   - Do not stage, commit, push or edit the ledger.
