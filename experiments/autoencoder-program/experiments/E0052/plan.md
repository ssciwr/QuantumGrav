# E0052 a parallel pair-scorer branch on E0051's recipe

## Question and control

The pair scorer that forms the residual `r` is small. It feeds `cat(child, parent, child·parent)` through 32 tanh units to one output, beside the bilinear `key(codes) @ query(codes)ᵀ` term. E0051 promoted an encoder that now carries global causal-order information. The diagnostics on E0048 found that most false proposals are spacelike pairs, decided at small margins. The readout may now limit how well pairs are told apart.

Does a second, parallel pair-scorer branch improve free ordered cover-link F1? This is E0052 of [the batch-11 proposal](../../proposals/batch-11-12.md), re-based on E0051, the incumbent since this proposal was written.

**Control.** E0051's EMA states.

**The single factor.** One added pair-scorer branch. Everything else is E0051's recipe:
- the three-pass model;
- the first widening block (`first_wide`, generator `20261205 + seed`, and `second_wide`);
- the global causal-order block (`first_glob`, generator `20261207 + seed`, and `second_glob`);
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- constant Adam at 0.001, no weight decay, clip 10;
- 720 passes of 192 batches, 138,240 updates, validated every 96 updates for 1,441 looks;
- the loss, EMA 0.99, and the scoring rules.

## Construction

- **Branch input.** The branch takes exactly the tensor that the existing scorer MLP's first linear layer receives. The proposal expects this to be the 48-dimensional `cat(child, parent, child·parent)`. The worker must read the width from the code, use the actual width `d`, and report it. If the existing scorer's input includes a birth-gap term or anything else the proposal did not name, stop and report before launch.
- **`branch_in`.** A new `nn.Linear(d, 32)` built with `torch.nn.utils.skip_init`. Fill it uniform on ±1/√d, weight then bias, from a dedicated `torch.Generator` seeded `20261208 + seed`. Draw nothing from the global RNG.
- **`branch_out`.** A new bias-free `(1, 32)` parameter, initialized to zero.
- **Forward.** `b = F.linear(tanh(branch_in(x)), branch_out)`. Add `b` to the existing scorer MLP's output at the point where that output enters the residual, so that the rest of the scorer, including any birth-gap term, is unchanged. Widening the existing MLP is not allowed, because it would reorder summations and break the bitwise start.
- **Optimizer.** E0051's 22 trainable tensors plus `branch_in.weight`, `branch_in.bias` and `branch_out` make 25 tensors, with 32·d + 64 new values (1,600 if d = 48), all in the single Adam group.
- **Scope.** The branch runs wherever the existing scorer runs: in training, in validation, in the free rollout and in the descriptive F1 curve. The decoder stays frozen.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks. Its cutoff is calibrated on 0.01–0.99, with ties going to the lowest.

**Control.** E0051 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `decfb8277b096028c3d624b6ac267181a38b3da255eb773cbbbb30147ca50533` | 1419 | 0.66 | 0.9325244 |
| 17 | `725a1ae8bc9b24fd0cd3a8d64fa4f300d1a8b602ff35978451021324bc894714` | 1417 | 0.59 | 0.9300437 |

The mean is 0.9312840. The exact per-seed values come from the E0051 archive.

**Registered secondary.** E0052 raw minus E0051 raw, at E0051's locked raw values:
- seed 7 at look 1426 and cutoff 0.64 (`27cad0df…`);
- seed 17 at look 1288 and cutoff 0.48 (`6fa4ea3d…`).

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0052/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - E0051's runner, `run_experiment.py` (SHA-256 `1d3f64c9a8e5e8b862e31a5bb3465589c663ebf7daf251ea0d16869bd22c0e7f`), with its `launch.py`, `seal.py` and `verify_seal.py`. It has the same structure: an added zero-output block, the start-identity and update-1 gates, the diagnostics and the seal. Change only the new branch, its generator seed, the control and the labels.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests, together with every manifest E0051's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0051/attempt-01/artifact-manifest.json` | `abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab` |
  | `E0048/attempt-01/artifact-manifest.json` | `15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6` |

- **Run setup.**
  - Deterministic CPU, one thread per seed, with the two seeds as parallel processes.
  - The same 64 development recipients, in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a device distinct from the checkout's, at least 500 MiB free, and the write probe inside `E0052/attempt-01/`.
   - Set every `experiment_id` label to E0052 before the first launch.
   - Scan the copied sources for stale E0051 labels and stale control constants (E0048 as the control, or E0051 as the candidate).
   - Save launch snapshots, hashes, environment and command lines.
   - Preserve every failed launch directory, smoke ones included. Never edit archived files in place; use sidecar files.
   - If this plan is inconsistent or impossible as written, stop before launch and report to the coordinator.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON when it is written, or as a sidecar.
3. **Preflight.**
   - **Start identity against E0051, all bitwise:**
     - the encoder output after three passes;
     - the full development residual matrix `r`;
     - look-0 raw and EMA NLL;
     - the global RNG state after construction;
     - `first_wide`, `first_glob` and `branch_in` equal to their own generator draws;
     - `branch_out` all zero.
   - **Optimizer.** One Adam group of exactly 25 tensors.
   - **Update 1.**
     - `branch_out` has a finite, nonzero gradient, and `branch_in`'s weight and bias have gradients that are exactly zero.
     - Log the pre-clip norm and clip coefficient for the candidate and for E0051 rebuilt in memory.
     - Report which tensors still equal E0051's after update 1.
     - The batches and orientation of the first 48 updates, taken from the actual dual flags, equal E0051's.
   - **Inherited checks:**
     - the frozen tensors and the closure and input gates;
     - perturb-and-restore on all 25 parameters;
     - replay of E0051 raw and EMA at their locked cutoffs within `1e-6`, with grids equal to the archive.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 138,240 Adam calls.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - **Post-fit checks:**
     - the full batch trace and orientation equal E0051's;
     - every pass covers all 6,144 rows once, with 360 presentations per orientation;
     - every parameter took 138,240 Adam steps at a constant 0.001 with zero weight decay;
     - the decoder stayed bitwise frozen.
   - **Descriptive outputs**, never used for selection:
     - free F1 at E0051's EMA cutoffs (0.66 and 0.59), every 12th look, for the raw and EMA states;
     - mean training loss and development NLL per look;
     - the norms of `branch_out`, `branch_in`, `second_glob`, `second_wide` and the third pass at every look.
   - Expect about 65–80 minutes. Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the EMA state at its earliest EMA-NLL minimum; this is the primary. Select the raw state at its earliest raw-NLL minimum; this is the secondary.
   - Calibrate both on 0.01–0.99, with ties going to the lowest.
   - Score E0051 EMA and raw at their locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** Zero `branch_out` at each selected state, score, and restore exactly.
   - **Diagnostics (descriptive, never used for selection).** Run these on E0051's frozen EMA states and on the selected E0052 EMA states, each at its own cutoff, with E0051's definitions exactly as sealed in its `protocol-deviations.json`:
     1. true-prefix against free-rollout F1, with the paired gap;
     2. the error taxonomy with margins, pooled and per seed.
   - Create every output directory before writing. Save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary.** E0052 EMA minus E0051 EMA, using graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries:**
     - raw minus E0051 raw (registered);
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out on threshold only, with checkpoints fixed, for the primary and the raw secondary.
   - **Curves and NLL.**
     - Raw and EMA development NLL medians over looks 600–720 and 1,320–1,440, against E0051's.
     - Training-loss medians over the same blocks.
     - Per-seed minima.
     - F1-curve slopes over looks 960–1,440.
     - Norm trajectories.
   - **Caps.** Five hours, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.**
     - Keep the sealer's stdout outside the manifested set.
     - Have the sealer check that every launch directory named in `repair-log.json` exists.
     - Include `base_commit` and `launch_commit` in the manifest.
     - Seal, then read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations, and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if all three hold: the primary EMA gain is at least 0.005, both seeds favor the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero. Any other valid completion raises it from zero to one.

E0055's combination rule, registered in the batch-11 proposal, uses this record's primary contrast.
