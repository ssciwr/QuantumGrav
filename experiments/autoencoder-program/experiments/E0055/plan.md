# E0055 the pre-registered budget step: E0051 plus the pair-scorer branch at 276,480 updates

## Applying the registered rule

[The batch-11 proposal](../../proposals/batch-11-12.md) registered E0055's rule before E0051–E0054 ran. Q is the set of factors from E0051–E0054 that were not promoted but whose primary EMA contrast had a positive mean and positive deltas in both seeds:

| Record | Factor | Primary EMA contrast | Seed deltas | In Q |
| --- | --- | ---: | --- | --- |
| E0051 | global causal-order block | +0.008752 | +, + | promoted, so it is the incumbent recipe |
| E0052 | parallel pair-scorer branch | +0.003082 | +0.001963, +0.004202 | yes |
| E0053 | constant rate 0.002 | +0.002566 | −0.000011, +0.005143 | no |
| E0054 | 12,288-graph pool | −0.001545 | −, − | no |

Q has one factor, so the rule's second branch applies. E0055 doubles the incumbent's budget to 276,480 updates and adds Q's single factor, the pair-scorer branch. Looks fall every 192 updates, giving 1,441 looks.

**Question.** Does E0051's recipe, with the pair-scorer branch and twice the update budget, improve free ordered cover-link F1? Budget has been the program's most reliable lever. E0052 and E0053 both ended with F1 curves still rising on at least one seed.

**Control.** E0051's EMA states, the incumbent.

**The change against the control.** Two changes are registered together by the rule: the branch and the doubled budget. Everything else is E0051's recipe:
- the three-pass model, the first widening block and the global causal-order block;
- the 6,144-graph pool and its per-seed permutation stream, continued for 1,440 passes of 192 batches;
- duals on even passes, giving each graph 1,440 presentations, 720 per orientation;
- constant Adam at 0.001, with no weight decay and clip 10;
- the loss, EMA 0.99, and the scoring rules.

The branch is exactly E0052's:
- an `nn.Linear(48, 32)` with tanh, built with `skip_init`, from a generator seeded `20261208 + seed`, uniform on ±1/√48, weight then bias;
- a zero, bias-free `(1, 32)` output;
- added to the existing scorer MLP's output.

The optimizer holds 25 tensors.

**Consequence of the rule for the prefix.** Over its first 138,240 updates this run is E0052. The two runs have the same model, the same initialization and the same stream; only the look spacing differs. So looks 0–720 of this run must equal E0052's even looks 0, 2, …, 1,440. The proposal's "incumbent's even looks" becomes E0052's even looks, because the rule adds Q's factor. This follows mechanically and is not a new choice.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks. Its cutoff is calibrated on 0.01–0.99, ties toward the lowest.

**Control.** E0051 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `decfb8277b096028c3d624b6ac267181a38b3da255eb773cbbbb30147ca50533` | 1419 | 0.66 | 0.9325244 |
| 17 | `725a1ae8bc9b24fd0cd3a8d64fa4f300d1a8b602ff35978451021324bc894714` | 1417 | 0.59 | 0.9300437 |

The mean is 0.9312840.

**Registered secondary.** E0055 raw minus E0051 raw at E0051's locked raw values: seed 7 at look 1426, cutoff 0.64 (`27cad0df…`); seed 17 at look 1288, cutoff 0.48 (`6fa4ea3d…`).

**Descriptive attribution.**
- **Truncation arm.** The earliest EMA-NLL minimum over looks 0–720 of this run, which are E0052's even looks, calibrated the same way. Report it against E0051 EMA, and E0055 against it. The difference is the second 138,240 updates.
- **Budget with the branch.** E0055 EMA minus E0052 EMA, at E0052's sealed EMA states:
  - seed 7 at look 1438, cutoff 0.58 (`e3c14bf1…`);
  - seed 17 at look 1434, cutoff 0.62 (`10142067…`).

  E0052's selected looks, 1438 and 1434, are both even. They correspond to looks 719 and 717 here, so both are reachable within the truncation window. Report whether the truncation arm reproduces E0052's EMA selection and grids.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0055/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - E0052's runner, `run_experiment.py` (SHA-256 `47af6a335b679515dd8eb55c936a40bd1e2f53443f06537310bb20499d2e9745`), with its `launch.py`, `seal.py` and `verify_seal.py`. It has the branch, the E0051 control and the diagnostics.
  - E0048's runner (`4fcb3d23…`) for the doubled-budget prefix gate and the truncation arm, which E0048 used against E0047.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests, together with every manifest E0052's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0052/attempt-01/artifact-manifest.json` | `c0d26019bd69b3665da9905049b9ad2c64f33d087c0756375c5f9bca83bb4423` |
  | `E0051/attempt-01/artifact-manifest.json` | `abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab` |

- **Run setup.** Deterministic CPU, one thread per seed, with the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a device distinct from the checkout's, at least 1 GiB free, and the write probe inside `E0055/attempt-01/`.
   - Set every `experiment_id` label to E0055 before the first launch.
   - Scan the copied sources for:
     - stale E0052 labels;
     - the 138,240 budget, the 720-pass count and the 96-update look spacing in the training path;
     - stale controls.
   - Save launch snapshots, hashes, environment and command lines.
   - Preserve every failed launch directory, smoke ones included. Never edit archived files in place; use sidecar files.
   - If this plan is inconsistent or impossible as written, stop before launch and report to the coordinator.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON when it is written, or as a sidecar.
3. **Preflight.**
   - **Start identity against E0052, all bitwise:**
     - the model state after construction;
     - the encoder output;
     - the development residual matrix;
     - look-0 raw and EMA NLL;
     - the global RNG state.
   - **E0051 equivalence.** With `branch_out` zero, the residual matrix equals E0051's.
   - **Optimizer.** One Adam group of exactly 25 tensors at 0.001.
   - **Update 1.** `branch_out` has a nonzero gradient and `branch_in`'s gradient is exactly zero.
   - **First 192 updates.**
     - The batches and orientation equal E0052's.
     - The raw state hash, raw NLL and EMA NLL at update 192 (look 1 here) equal E0052's look 2.
   - **Stream extension.** The per-seed order generator yields 1,440 passes. The first 720 equal E0052's archived trace.
   - **Inherited checks:**
     - frozen tensors, and the closure and input gates;
     - perturb-and-restore on all 25 parameters;
     - replay of E0051 raw and EMA, and of E0052 EMA, at their locked cutoffs within `1e-6`, with grids equal to the archive.
   - **Time projection.** E0052's fit took about 6,180 s per seed for 138,240 updates. Project this run's fit from the smoke and preflight timing. If the projection exceeds the run-stage deadline, stop and report before the real fit.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 276,480 Adam calls, validating every 192 updates for 1,441 looks.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - Save the EMA and raw states needed for the selected look and the truncation arm. Do not save every look.
   - **Prefix gate at look 720 (update 138,240).** Check each of these against E0052:
     - the batch trace and orientation equal E0052's;
     - the raw and EMA development NLL at looks 0–720 equal E0052's looks 0, 2, …, 1,440;
     - the raw state hash at look 720 equals E0052's final raw state, if archived;
     - all 25 Adam step counts are 138,240.
   - **Post-fit checks:**
     - the full trace has 1,440 passes, each covering all 6,144 rows once, with 720 presentations per orientation;
     - every parameter took 276,480 Adam steps at a constant 0.001 with zero weight decay;
     - the decoder stayed bitwise frozen.
   - **Descriptive outputs.** These are never used for selection:
     - free F1 at E0051's EMA cutoffs (0.66 and 0.59), every 6th look, for raw and EMA;
     - training loss and development NLL per look;
     - norms of `branch_out`, `second_glob`, `second_wide` and the third pass.
   - Expect about 3.3–3.6 hours.
   - Stay alive until the fit finishes, then complete scoring and sealing yourself. Wait with a blocking foreground loop, not a short-lived monitor.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the primary EMA state at its earliest EMA-NLL minimum over all 1,441 looks. Select the secondary raw state at its earliest raw-NLL minimum. Select the truncation arm as above. Calibrate each on 0.01–0.99, ties toward the lowest.
   - Score E0051 EMA and raw, and E0052 EMA, at their locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Diagnostics.** These are descriptive and use E0051's definitions. On the selected E0055 EMA states:
     - the true-prefix against free-rollout gap;
     - the error taxonomy with margins.
   - Create every output directory before writing. Save all grids as graphs × cutoffs (64 × 99), and all per-graph rows.
6. **Analyse and seal.**
   - **Primary.** E0055 EMA minus E0051 EMA. Use graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries:**
     - raw minus E0051 raw (registered);
     - truncation minus E0051 EMA;
     - E0055 minus truncation;
     - E0055 EMA minus E0052 EMA;
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out on the threshold only, with checkpoints fixed, for the primary and the raw secondary.
   - **Curves and NLL.**
     - Raw and EMA development NLL medians over looks 300–360, 660–720 and 1,320–1,440, at updates matched to E0051's and E0052's.
     - Training-loss medians over the same blocks.
     - Per-seed minima.
     - F1-curve slopes over looks 960–1,440.
   - **Caps.** Five hours, a run-stage deadline of 4 h 50 min, and 1 GiB.
   - **Seal.**
     - Keep the sealer's stdout outside the manifested set.
     - The sealer checks that every launch directory named in `repair-log.json` exists.
     - Include `base_commit` and `launch_commit` in the manifest.
     - List the checkpoint SHA-256s in the report.
     - Seal, then read back.
   - **Report.** Give the commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations, and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favor the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero. Any other valid completion raises it from three to four.

The batch-11 review runs after this record, before E0056.
