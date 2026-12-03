# E0040 budget-only control: E0033's pool at E0038's update budget

## Question and control

E0038 promoted the joint recipe of 6,144 graphs and 34,560 updates. It gained +0.0080324 over E0033, which used 3,072 graphs and 17,280 updates. Pool size and budget changed together, so this record isolates the budget.

**Candidate.** E0033's 3,072-graph pool at 34,560 updates.

**Primary contrast.** Candidate raw minus E0038 raw.
- At equal budget, that contrast measures the effect of the pool size.
- E0038's gain over the candidate is the pool's contribution.
- The candidate's gain over E0033 is the budget's contribution.

**Promotion.** The candidate is promoted only under the standard rule against E0038. Otherwise it counts as a valid non-improvement.

**Schedule.**
- Each pass is a fresh per-seed `randperm(3072)` from E0033's per-seed order generator.
- A pass is 96 batches of 32. There are 360 passes, so 34,560 updates.
- Duals go on even passes, giving each graph 180 presentations in each orientation.
- Validation runs every 24 updates, for 1,441 looks (0–1,440). That matches E0038's selection cadence.

Everything else matches E0038: optimizer (constant Adam 0.001, no weight decay), clip, loss, EMA 0.99, selection and scoring.

## Inputs and ownership

- **Checkout.** Use the ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`, with base `a90abb7`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0040/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **References.**
  - The E0038 runner is the direct reference: `run_experiment.py`, SHA-256 `ecd4419c6ea8e98d00b53675db252dc514fe2dd0418babbbc33842103be50ae8`, with its `launch.py`, `seal.py` and `verify_seal.py`.
  - Use the 3,072-row pool, which is E0038's rows 0–3071 in exact order.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** On `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`, verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |

- **Control and comparator checkpoints.** Locked `(look, cutoff, F1)` values per seed:

  | Arm | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | --- | ---: | ---: | ---: |
  | E0038 raw (control) | 7 | `cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8` | 1428 | 0.60 | 0.9002167508006096 |
  | E0038 raw (control) | 17 | `7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481` | 1383 | 0.55 | 0.9055872308090329 |
  | E0033 raw (descriptive comparator) | 7 | `a5907a2f59541461b86f3252ca1383f9a81cd8f365f4cb17fb6164429b1c800b` | 1425 | 0.60 | 0.8941283617168665 |
  | E0033 raw (descriptive comparator) | 17 | `ad76361a56d6951d404f4d9cd24cd8e49149bb6aeceee130fbff6bb5f98ff2d0` | 1434 | 0.56 | 0.8956108475103974 |

- **Fit setup.**
  - Seeds 7 and 17 start at their exact E0023 weights with fresh Adam moments.
  - Deterministic CPU, one thread per seed. The two seeds run in parallel processes.
  - Use the same 64 development recipients in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free. Run the probe inside the new `E0040/attempt-01/` only.
   - Keep every file, log, scratch file and cache in the attempt.
   - Save launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve any failed launch.
   - Keep a wall clock that is consistent with the stage durations.
2. **Preflight.**
   - **Prefix equivalence with E0033.** The candidate uses E0033's permutation stream, so its first 17,280 batches must equal E0033's archived trace.
     - Run 24 updates per seed and assert that the batches, sources and raw state hashes equal E0033's.
     - Assert that raw/EMA NLL at candidate looks 0–1 equals E0033's at its looks 0 and 2. E0033 validates every 12 updates.
   - **Inherited checks.**
     - Frozen tensors.
     - Perturb-and-restore, with cached and uncached validation compared while perturbed and at look zero.
     - Replay of E0038 raw and E0033 raw at their locked cutoffs, within `1e-6` mean F1, with per-graph grids equal to the archives.
   - Halt on any unresolved gate.
3. **Fit.**
   - Run each seed once, continuously: one Adam, 34,560 calls.
   - Assert that the batch trace over updates 1–17,280 equals E0033's archived trace exactly.
   - Assert that every pass covers all 3,072 rows once, and that each graph gets 180 presentations per orientation.
   - At the end, assert that the Adam step count is 34,560 on every parameter, with one group, zero weight decay and a constant rate of 0.001. Assert that the decoder is bitwise frozen.
   - Save trajectories, selected states and timings before scoring.
   - The two parallel fits should take about 13–15 minutes.
   - Do not retry a failed fit without a coordinator decision.
4. **Select and score.**
   - Select on the earliest raw-NLL minimum over all 1,441 looks. Track the EMA minimum separately.
   - Calibrate on cutoffs 0.01–0.99, breaking ties toward the lowest cutoff.
   - Score E0038 raw and E0033 raw at their locked cutoffs.
   - Run the callback-equivalence, free-target-substitution, cyclic-shuffle and cover-validity checks.
   - Create every output directory before writing. Save all grids and per-graph rows.
5. **Analyse and seal.**
   - **Primary contrast.** Candidate raw minus E0038 raw: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Descriptive contrasts.**
     - candidate raw minus E0033 raw, the budget effect at 3,072 graphs;
     - E0038 raw minus candidate raw, the pool effect at 34,560 updates;
     - EMA minus E0038 raw;
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold-only diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed, for the primary and budget contrasts.
   - **Development NLL.** Raw development NLL medians over looks 600–720 and 1,320–1,440, beside E0038's (same cadence) and the minimum raw development NLL per seed.
   - **Caps.** Five hours wall time, a 4 h 50 min run-stage deadline and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.**
     - commands, paths, digests, runtime and bytes;
     - every gate;
     - all contrasts;
     - deviations;
     - the first unresolved failure, if any.

## Counting

Promote only if the valid primary gain over E0038 is at least 0.005, both seeds favor the candidate and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from one to two.

E0040 closes batch 08, which spans E0036–E0040. The batch-08 independent review follows before E0041.
