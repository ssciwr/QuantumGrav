# E0051 a global causal-order input block on E0048's recipe

## Question and control

The encoder's inputs are local: in-degree, out-degree, longest-chain depths to the past and future, and position. It aggregates by mean over cover parents and cover children. It never sees the size of an atom's causal past or causal future.

For a sprinkle into a 1+1D diamond, those sizes are about N·u·v and N·(1−u)(1−v). Together they fix the atom's light-cone coordinates up to the left–right swap. At true prefixes, the decoder's decision for an unblocked candidate is causal precedence versus spacelike separation, and in 1+1D that is a comparison of exactly those coordinates.

Does an encoder block that reads global causal-order inputs improve free ordered cover-link F1? This is the lead experiment of [the batch-11 proposal](../../proposals/batch-11-12.md). E0051 opens batch 11 (E0051–E0055) and is the first record under the EMA-primary amendment.

**Control.** E0048's EMA states.

**The single factor.** One added encoder block with global causal-order inputs. Everything else is E0048's recipe:
- the three-pass model and the first widening block (`first_wide` as `nn.Linear(15, 48)` from a generator seeded `20261205 + seed`, and `second_wide`);
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- constant Adam at 0.001, no weight decay, clip 10;
- 720 passes of 192 batches, 138,240 updates, validated every 96 updates for 1,441 looks;
- the loss, EMA 0.99, and the scoring rules.

**Capacity-matched comparator.** E0050 added a block of the same size (48 units and a 16 × 144 projection) with local inputs, and gained nothing. E0051 minus E0050, compared EMA to EMA, is the information effect at matched added capacity. It is descriptive.

## Construction

- **Causal matrix.** For each graph, compute `C`, the transitive closure of the input cover, as a Boolean matrix in which `C[i, j]` means i precedes j. It is a deterministic function of the encoder's own input. No target information enters the decoder or the rollout.
- **Features.**
  - `|past| = C.sum(0)` and `|future| = C.sum(1)`, each divided by 63.
  - `g = cat(the five existing features, |past|/63, |future|/63)`, 7 dimensions.
  - `P̄` is `Cᵀ` with each row divided by `max(1, row sum)`, so that `P̄@g` averages `g` over the causal past. `F̄` is `C` normalized in the same way, averaging over the causal future.
  - `x_g = cat(g, P̄@g, F̄@g)`, 21 dimensions.
- **`first_glob`.** A new `nn.Linear(21, 48)` built with `torch.nn.utils.skip_init`. Fill it uniform on ±1/√21, weight then bias, from a dedicated `torch.Generator` seeded `20261207 + seed`. Draw nothing from the global RNG.
- **`second_glob`.** A new bias-free `(16, 144)` parameter, initialized to zero.
- **Forward.** `h_g = tanh(first_glob(x_g))` and `H_g = cat(h_g, parents@h_g, children@h_g)`, using the existing cover-mean matrices. The base output becomes `z0 + F.linear(H2, second_wide) + F.linear(H_g, second_glob)`. The three residual passes then run as in E0048.
- **Optimizer.** E0048's 19 trainable tensors plus `first_glob.weight`, `first_glob.bias` and `second_glob.weight` make 22 tensors (3,360 new values), all in the single Adam group.
- **Precomputation.** The global inputs may be precomputed once per graph and orientation, for originals and duals alike. The dual's closure is the transpose. The decoder and the free rollout are unchanged.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks. Its cutoff is calibrated on 0.01–0.99, with ties toward the lowest.

**Control.** E0048 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff |
| --- | --- | ---: | ---: |
| 7 | `8eb857946a22c8535932a055f93486eef794190a12824ff046d049e3348f3454` | 1427 | 0.58 |
| 17 | `856e25706fd2ad3a330c526fa44a6fa11bcefdfc36851475af1377e876f382d2` | 1415 | 0.55 |

The two seeds' F1 average 0.9225319, and the exact per-seed values come from the E0048 archive.

**Registered secondary.** Raw minus E0048 raw, at its locked values: seed 7 at look 1370 and cutoff 0.64 (`ba0b929b…`), seed 17 at look 1320 and cutoff 0.66 (`bf2633fc…`).

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0051/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - E0050's runner, `run_experiment.py` (SHA-256 `9b1c2cf8aff5830655ddbdbb86c481b287486fa6dfbee7ff2c2ea0aeebbbdbb7`). It has the same structure of a second block, the start-identity and update-1 gates, and the seal. Change only the inputs to the new block, the generator seed and the labels.
  - E0048's runner for the control's EMA arm.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests, together with every manifest E0050's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0048/attempt-01/artifact-manifest.json` | `15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6` |
  | `E0050/attempt-01/artifact-manifest.json` | `dda9805ae56ee79f5815894387d2b28200d5e8db05515006c8cd5ee18944afce` |

- **E0050 EMA comparator (descriptive).** Seed 7 at look 1440 and cutoff 0.59 (`5e5f1ed5…`). Seed 17 at look 1440 and cutoff 0.59 (`35d9559e…`).
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a device distinct from the checkout's, at least 500 MiB free, and the write probe inside `E0051/attempt-01/`.
   - Set every `experiment_id` label to E0051 before the first launch.
   - Scan the copied sources for stale E0050 labels, for `first_wide2`/`second_wide2` names, and for raw-primary assumptions.
   - Save launch snapshots, hashes, environment and command lines.
   - Preserve every failed launch directory, smoke ones included. Never edit archived files in place; use sidecar files.
   - If this plan is inconsistent or impossible as written, stop before launch and report to the coordinator.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON when it is written, or as a sidecar.
3. **Preflight.**
   - **Closure gate.** For every pool graph, every development graph and every dual, the transitive reduction of `C` must equal the input cover. `C` must be strictly upper-triangular in atom order.
   - **Input gate.** The global features must be computed from the input cover alone. Record the summary statistics of `|past|` and `|future|`.
   - **Start identity against E0048, all bitwise:**
     - the encoder output after three passes;
     - look-0 raw and EMA NLL;
     - the global RNG state after construction;
     - `first_wide` equal to E0048's draw, and `first_glob` equal to its own draw;
     - `second_glob` all zero.
   - **Optimizer.** One Adam group of exactly 22 tensors.
   - **Update 1.**
     - `second_glob` has a finite, nonzero gradient, and `first_glob`'s gradient is exactly zero.
     - Log the pre-clip norm and clip coefficient for the candidate and for E0048 rebuilt in memory.
     - Report which tensors still equal E0048's after update 1.
     - The batches and orientation of the first 48 updates, taken from the actual dual flags, equal E0048's.
   - **Inherited checks.**
     - frozen tensors;
     - perturb-and-restore on all 22 parameters;
     - replay of E0048 raw and EMA at their locked cutoffs within `1e-6`, with grids equal to the archive;
     - replay of the E0050 EMA comparator.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 138,240 Adam calls.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - **Post-fit checks.**
     - the full batch trace and orientation equal E0048's;
     - every pass covers all 6,144 rows once, with 360 presentations per orientation;
     - every parameter took 138,240 Adam steps, at a constant 0.001 with zero weight decay;
     - the decoder stayed bitwise frozen.
   - **Descriptive outputs**, never used for selection:
     - free F1 at E0048's EMA cutoffs (0.58 and 0.55) every 12th look, for the raw and EMA states;
     - mean training loss and development NLL per look;
     - the norms of `second_glob`, `first_glob`, `second_wide` and the third pass at every look.
   - Expect about 65–75 minutes. Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the EMA state at its earliest EMA-NLL minimum, the primary. Select the raw state at its earliest raw-NLL minimum, the secondary.
   - Calibrate both on 0.01–0.99, ties toward the lowest.
   - Score E0048 EMA and raw at their locked cutoffs, and the E0050 EMA comparator at its cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** Zero `second_glob` at each selected state, score, and restore exactly.
   - **Diagnostics on E0048's frozen EMA states** at their locked cutoffs. These are descriptive and never used for selection:
     1. A cross-fitted ridge probe of `|past|/63` and `|future|/63` from E0048's 16-dimensional codes. Use two folds over the 64 development graphs, a fold split from `default_rng(20261209)`, and a ridge penalty fixed at 1e-3. Report the R² for each target and seed.
     2. True-prefix (teacher-forced) cover-link F1 against free-rollout F1, with the paired gap. This stays outside the free rollout and outside selection.
     3. An error taxonomy of the free rollout:
        - missed cover links;
        - false proposals of spacelike atoms;
        - false proposals that blocked a true parent.

        For each, give the mean and quartiles of the margin `|s| = |ℓ + r − logit(q)|` at the wrong decision, and the same for correct decisions.
   - Create every output directory before writing. Save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary.** E0051 EMA minus E0048 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries.**
     - raw minus E0048 raw (registered);
     - E0051 EMA minus E0050 EMA, the information effect (descriptive);
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out on threshold only, with checkpoints fixed, for the primary and the raw secondary.
   - **Curves and NLL.** Raw and EMA development NLL medians over looks 600–720 and 1,320–1,440 against E0048's and E0050's. Training-loss medians over the same blocks. Per-seed minima. F1-curve slopes over looks 960–1,440. Norm trajectories.
   - **Caps.** Five hours, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Have the sealer check that every launch directory named in `repair-log.json` exists. Include `base_commit` and `launch_commit` in the manifest. Seal and read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations, and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favor the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero. Any other valid completion raises it from two to three.

E0055's combination rule, registered in the batch-11 proposal, uses this record's primary contrast.
