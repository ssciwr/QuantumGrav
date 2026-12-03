# E0041 extend E0038's trajectory to 69,120 updates

## Question and control

The batch-08 review attributes most of E0038's gain to the doubled update budget. In every run, development NLL is still falling at the last look. Does doubling the budget again on E0038's own 6,144-graph pool and stream, from 34,560 to 69,120 updates, improve free ordered cover-link F1? This is batch-08 follow-up 1. The control is the sealed E0038 raw pair.

**Single factor: the update budget.** The candidate uses E0038's:
- pool and row order;
- per-seed permutation stream;
- orientation rule (duals on even passes);
- optimizer (constant Adam 0.001, no weight decay), clip, loss and EMA 0.99;
- selection and scoring rules.

It runs 360 passes of 192 batches, for 69,120 updates, with validation every 48 updates (1,441 looks, 0–1,440). Its first 34,560 updates must reproduce E0038 bit for bit.

## Inputs and ownership

- **Checkout.** Use the ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`, base `7806723`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0041/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - The direct reference is E0038's runner, `run_experiment.py` (SHA-256 `ecd4419c6ea8e98d00b53675db252dc514fe2dd0418babbbc33842103be50ae8`), with its `launch.py`, `seal.py` and `verify_seal.py`.
  - E0039's `run_experiment.py` shows a parameterised validation interval.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests,** on `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest.

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |

- **Control checkpoints.** E0038 raw, with locked `(look, cutoff, F1)`:

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8` | 1428 | 0.60 | 0.9002167508006096 |
  | 17 | `7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481` | 1383 | 0.55 | 0.9055872308090329 |

- **Run setup.**
  - Seeds 7 and 17 start at their exact E0023 weights with fresh Adam moments.
  - Deterministic CPU, one thread per seed. The two seeds run in parallel processes.
  - Use the same 64 development recipients, in the same order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Run the probe inside the new `E0041/attempt-01/` only. Keep every file, log, scratch file and cache in the attempt.
   - Save the launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve any failed launch and its repairs, and list them in the sealed `deviations.json`.
   - Keep a wall clock consistent with the stage durations.
2. **Preflight.**
   - **Prefix equivalence with E0038.** The first 24 updates must equal E0038's archived trace and sources, and the raw state hash at update 24 must equal E0038's at its look 1.
   - **Inherited checks.**
     - frozen tensors;
     - perturb-and-restore, with cached against uncached validation, both while perturbed and at look zero;
     - replay of the E0038 raw states at their locked cutoffs, within `1e-6` mean F1, with per-graph grids equal to the archive.
   - Halt on any unresolved gate.
3. **Fit.**
   - Run each seed once, continuously: one Adam, 69,120 calls.
   - **Fit gates.**
     - The batch trace over updates 1–34,560 equals E0038's archived trace exactly.
     - The raw state hashes at candidate looks 0–720 equal E0038's at looks 0, 2, …, 1,440.
     - Every pass covers all 6,144 rows once, and each graph gets 180 presentations per orientation.
     - At the end, the Adam step count is 69,120 on every parameter, with one group, zero weight decay and a constant rate of 0.001.
     - The decoder stays bitwise frozen.
   - **Descriptive F1 curve, never used for selection.** At every 12th look (looks 0, 12, …, 1,440: 121 points), compute the raw state's free-rollout mean development F1 at each seed's E0038 locked cutoff (0.60 for seed 7, 0.55 for seed 17). Record it for the EMA state as well. Save the curves, but do not read them in selection or calibration. If computing them inside the fit is too slow, compute them afterwards from saved states at those looks.
   - Save trajectories, selected states and timings before scoring.
   - The parallel fits are expected to take about 30 minutes.
   - Do not retry a failed fit without a coordinator decision.
4. **Select and score.**
   - Select the earliest raw-NLL minimum over all 1,441 looks, and track the EMA minimum separately.
   - Calibrate cutoffs on 0.01–0.99, breaking ties toward the lowest cutoff. Score E0038 raw at its locked cutoffs.
   - Run the callback equivalence, free target substitution, cyclic-shuffle and cover-validity checks.
   - Create every output directory before writing. Save all grids and per-graph rows.
   - **Descriptive diagnostic.** True-prefix (teacher-forced) cover-link F1 at the selected cutoff, for the selected raw states of the candidate and of E0038. Keep it out of the free rollout, and do not use it in any selection.
5. **Analyse and seal.**
   - **Primary contrast.** Candidate raw minus E0038 raw, using graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondary contrasts.**
     - EMA minus E0038 raw;
     - EMA minus own raw;
     - raw matched minus shuffled;
     - the truncation contrast, which is descriptive. Take the candidate's earliest raw-NLL minimum within looks 0–720, calibrated by the same rule, minus E0038 raw. Those looks reproduce every second E0038 look, so the difference should be small.
   - **Threshold diagnostics.** Threshold-only split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed.
   - **NLL.** Raw development NLL medians over looks 600–720 and 1,320–1,440, beside E0038's, plus the per-seed minimum. Also report the NLL slope over the last 240 looks.
   - **Caps.** Wall limit five hours. Run-stage deadline 4 h 50 min. Artifacts at most 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.**
     - Commands, paths, digests, runtime and bytes.
     - Every gate.
     - All contrasts.
     - The two F1 curves, summarised: the maximum, the look of the maximum, and the value at the last look.
     - The true-prefix diagnostic.
     - Deviations, and the first unresolved failure if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from two to three. E0041 opens batch 09 (E0041–E0045).
