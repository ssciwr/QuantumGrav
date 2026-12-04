# E0053 constant learning rate 0.002 on E0051's recipe

## Question and control

Extra update budget has been the program's most reliable lever. E0027, E0029, E0038, E0044 and E0048 all gained from more updates. Lower or decaying rates trailed the constant rate (E0014, E0026, E0035 and E0043). The gradient clip at 10 is active at every update, with pre-clip norms of about 380–545, so each Adam step is taken on a rescaled gradient, and progress per update scales with the rate. The EMA primary arm absorbs the extra noise in the iterates.

Does a constant Adam rate of 0.002, instead of 0.001, improve free ordered cover-link F1 at a fixed budget? This is E0053 of [the batch-11 proposal](../../proposals/batch-11-12.md), re-based on E0051, the incumbent.

**Control.** E0051's EMA states.

**The single factor.** Adam's learning rate goes from 0.001 to 0.002, constant, in the single group. Everything else is E0051's recipe:
- the three-pass model;
- the first widening block (`first_wide`, generator `20261205 + seed`, and `second_wide`);
- the global causal-order block (`first_glob`, generator `20261207 + seed`, and `second_glob`);
- no pair-scorer branch (E0052 was not promoted);
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- no weight decay and clip 10;
- 720 passes of 192 batches, 138,240 updates, validated every 96 updates for 1,441 looks;
- the loss, EMA 0.99, and the scoring rules.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks. Its cutoff is calibrated on 0.01–0.99, with ties going to the lowest.

**Control.** E0051 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `decfb8277b096028c3d624b6ac267181a38b3da255eb773cbbbb30147ca50533` | 1419 | 0.66 | 0.9325244 |
| 17 | `725a1ae8bc9b24fd0cd3a8d64fa4f300d1a8b602ff35978451021324bc894714` | 1417 | 0.59 | 0.9300437 |

The mean is 0.9312840.

**Registered secondary.** E0053 raw minus E0051 raw, at E0051's locked raw values:
- seed 7 at look 1426 and cutoff 0.64 (`27cad0df…`);
- seed 17 at look 1288 and cutoff 0.48 (`6fa4ea3d…`).

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.**
  - The worker owns new source under `experiments/autoencoder-program/experiments/E0053/`.
  - The coordinator owns Git and the ledger.
  - Never stage, move or delete `analysis/`.
- **Reference code.**
  - Use E0051's `run_experiment.py` (SHA-256 `1d3f64c9a8e5e8b862e31a5bb3465589c663ebf7daf251ea0d16869bd22c0e7f`), with its `launch.py`, `seal.py` and `verify_seal.py`. Change only the rate, the control and the labels.
  - Drop the E0048 diagnostics ridge probe; the diagnostics below replace it.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests, together with every manifest E0051's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0051/attempt-01/artifact-manifest.json` | `abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab` |
  | `E0048/attempt-01/artifact-manifest.json` | `15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6` |

- **Run setup.** Deterministic CPU, with one thread per seed and the two seeds as parallel processes. Use the same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a device distinct from the checkout's, at least 500 MiB free, and the write probe inside `E0053/attempt-01/`.
   - Set every `experiment_id` label to E0053 before the first launch.
   - Scan the copied sources for:
     - stale E0051 labels;
     - stale control constants (E0048 as the control);
     - any remaining hard-coded `0.001` rate in the training path.
   - Save launch snapshots, hashes, environment and command lines.
   - Preserve every failed launch directory, smoke ones included. Never edit archived files in place; use sidecar files.
   - If this plan is inconsistent or impossible as written, stop before launch and report to the coordinator.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON when it is written, or as a sidecar.
3. **Preflight.**
   - **Start identity against E0051, all bitwise:**
     - the model state after construction;
     - the encoder output;
     - look-0 raw and EMA NLL;
     - the global RNG state after construction.
   - **Optimizer.** One Adam group of exactly 22 tensors, with `lr` equal to 0.002 and zero weight decay.
   - **Update 1.**
     - The gradient at update 1 is bitwise equal to E0051's rebuilt in memory, because the rate does not enter it.
     - Log the pre-clip norm and clip coefficient.
     - Divergence from update 1 is declared: the parameters after update 1 differ from E0051's.
     - Report the ratio of each tensor's update-1 step to E0051's. It is expected to be exactly 2 up to float rounding.
   - **Batches.** The batches and orientation of the first 48 updates, taken from the actual dual flags, equal E0051's.
   - **Inherited checks:**
     - frozen tensors, and the closure and input gates;
     - perturb-and-restore on all 22 parameters;
     - replay of E0051 raw and EMA at their locked cutoffs within `1e-6`, with grids equal to the archive.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 138,240 Adam calls.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - Watch for numerical instability: log any non-finite loss or parameter. A non-finite value is a valid failure of the factor. Seal and report it; do not retry.
   - **Post-fit checks:**
     - the full batch trace and orientation equal E0051's;
     - every pass covers all 6,144 rows once, with 360 presentations per orientation;
     - every parameter took 138,240 Adam steps at a constant 0.002 with zero weight decay;
     - the decoder stayed bitwise frozen.
   - **Descriptive outputs**, never used for selection:
     - free F1 at E0051's EMA cutoffs (0.66 and 0.59), every 12th look, for the raw and EMA states;
     - mean training loss and development NLL per look;
     - the pre-clip gradient norm and clip coefficient, summarized per look;
     - the norms of `second_glob`, `first_glob`, `second_wide` and the third pass at every look.
   - Expect about 60–70 minutes. Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the EMA state at its earliest EMA-NLL minimum as the primary, and the raw state at its earliest raw-NLL minimum as the secondary. Calibrate both on 0.01–0.99, with ties going to the lowest.
   - Score E0051 EMA and raw at their locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Diagnostics (descriptive, never used for selection).** Run these on the selected E0053 EMA states at their own cutoffs, using E0051's taxonomy definitions exactly as sealed in its `protocol-deviations.json`:
     - true-prefix against free-rollout F1, with the paired gap;
     - the error taxonomy with margins.

     E0051's own values come from E0052's sealed `diagnostics_E0051_ema/`. Recompute and check them only if that is cheap.
   - Create every output directory before writing. Save all grids, stored as graphs × cutoffs (64 × 99), and all per-graph rows.
6. **Analyse and seal.**
   - **Primary.** E0053 EMA minus E0051 EMA. Use graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries:**
     - raw minus E0051 raw (registered);
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out on the threshold only, with checkpoints fixed, for the primary and the raw secondary.
   - **Curves and NLL:**
     - raw and EMA development NLL medians over looks 600–720 and 1,320–1,440, against E0051's;
     - training-loss medians over the same blocks;
     - per-seed minima and their looks;
     - F1-curve slopes over looks 960–1,440;
     - norm trajectories.
   - **Caps.** Five hours, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.**
     - Keep the sealer's stdout outside the manifested set.
     - The sealer checks that every launch directory named in `repair-log.json` exists.
     - Include `base_commit` and `launch_commit` in the manifest.
     - List checkpoint SHA-256s in the report.
     - Seal, then read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations, and the first unresolved failure. Send it once, and leave no background processes or watchers. Run the fit in the foreground of your session, or wait on it through to completion, so that you can finish the whole run yourself.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favor the candidate;
- the paired interval's lower bound is positive.

Promotion resets the count to zero. Any other valid completion, including a numerically unstable fit, raises it from one to two.

E0055's combination rule, registered in the batch-11 proposal, uses this record's primary contrast.
