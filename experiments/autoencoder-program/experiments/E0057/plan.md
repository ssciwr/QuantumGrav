# E0057 the branch-removal corner: E0051's recipe at 276,480 updates

## Question and control

E0055 doubled E0051's budget and added E0052's pair-scorer branch together, under the batch-11 rule. Its first half reproduced E0052, so the measured path is branch first (+0.0031) and budget second (+0.0105). The [batch-11 review](../../reviews/batch-11.md) found that the budget step without the branch, the branch's value at 276,480 updates, and their interaction are unmeasured. The branch also makes each update about 1.5 times slower, so under a time cap it competes directly with budget.

Does E0055's recipe without the pair-scorer branch do as well at 276,480 updates? This is E0057 of the [re-ranked batch 12](../../proposals/batch-11-12.md), the batch-11 review's follow-up 3. It completes the branch × budget 2 × 2 on shared streams:

| | 138,240 updates | 276,480 updates |
| --- | --- | --- |
| No branch | E0051 | **E0057** |
| Branch | E0052 | E0055 |

**Control.** E0055's EMA states, the incumbent.

**The single factor.** Remove the pair-scorer branch (`branch_in`, `branch_out`). The result is exactly E0051's model:
- the three-pass model with the third pass on cover neighbors, `cat(incoming@z, outgoing@z)`;
- the first widening block and the global causal-order block;
- 22 tensors in the optimizer.

Everything else is E0055's recipe:
- the 6,144-graph pool and its per-seed permutation stream, 1,440 passes of 192 batches of 32;
- duals on even passes, giving each graph 1,440 presentations, 720 per orientation (276,480 × 32 / 6,144 = 1,440);
- constant Adam at 0.001, no weight decay, clip 10;
- 276,480 updates, a look every 192 updates, 1,441 looks;
- the loss, EMA 0.99, and the scoring rules.

**Consequence for the prefix.** Over its first 138,240 updates this run is E0051, with looks twice as far apart. So looks 0–720 here must equal E0051's even looks 0, 2, …, 1,440 bitwise. E0051's selected EMA looks, 1419 and 1417, are odd, so this run's truncation arm cannot reproduce E0051's selections. This is declared in advance and is not a failure.

**Expectation.** This record is not expected to qualify (the batch-11 review expected −0.004 to +0.001 against E0055). Its purpose is to decide whether E0059's budget step should carry the branch. Under the registered rule, if the primary mean is positive and both seeds are positive, "remove the branch" enters E0059's set Q.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks. Its cutoff is calibrated on 0.01–0.99, ties toward the lowest.

**Control.** E0055 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `c95cf65f5d6a38dd38de0ac1951a388fc85e8521c83ed1844619b11f79f0f0fb` | 1435 | 0.54 | 0.9435682 |
| 17 | `5032c4dcba5846e2886f68d7c4d6c04c0d89a1ac7ce2bf57fe4006bf117e235d` | 1434 | 0.64 | 0.9461759 |

The mean is 0.9448721.

**Registered secondary.** E0057 raw minus E0055 raw at E0055's locked raw values:
- seed 7 at look 1420, cutoff 0.66 (`558c22d43ce54697078ec355d20833c4cdb7b9ad3589d763301d9c9173131c55`);
- seed 17 at look 1371, cutoff 0.52 (`2e6e2adc3cc55ac6bf83fe64efee91b60b826512d44871d7680fbfa0244ff2a6`).

The raw mean is 0.9430187.

**Descriptive 2 × 2** (never used for selection).
- **Truncation arm.** The earliest EMA-NLL minimum over looks 0–720 of this run, calibrated the same way. These looks are E0051's even looks.
- **Budget without the branch.** E0057 EMA minus the truncation arm, and E0057 EMA minus E0051 EMA at its locked states (seed 7 look 1419 cutoff 0.66 `decfb827…`; seed 17 look 1417 cutoff 0.59 `725a1ae8…`).
- **Branch at 276,480 updates.** E0055 EMA minus E0057 EMA (the negative of the primary).
- **Interaction.** (E0055 − E0057) − (E0052 − E0051), all EMA at their selected or locked states, with graph-paired seed means and the same bootstrap. Report it a second time with the truncation arm in place of E0051.
- **Compute.** The fit time per seed against E0055's 10,582 s.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0057/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - Build from E0056's `run_experiment.py` (SHA-256 `5082cd6f3eb351decda1bf36899f8b1d49a14057a08100436c8faa1197b697d1`) with its `launch.py`, `seal.py` and `verify_seal.py`. It has E0055 as the control and the standing additions.
  - Restore the third pass to cover neighbors (E0056's `install_third_local`), remove the branch, and set the labels.
  - E0053's runner (`14dac846…`) shows a correct removal of the branch from E0052's runner, with its gates. E0055's runner (`75a62e78…`) has the prefix gate and truncation arm, which this record re-targets at E0051.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests, together with every manifest E0056's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0052/attempt-01/artifact-manifest.json` | `c0d26019bd69b3665da9905049b9ad2c64f33d087c0756375c5f9bca83bb4423` |
  | `E0051/attempt-01/artifact-manifest.json` | `abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab` |

- **Run setup.** Deterministic CPU, one thread per seed, with the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Standing additions

As registered for batch 12, unchanged from E0056:
- the training-subset NLL, raw and EMA, on the first 64 pool rows in original orientation, every 12th look and at the selected looks;
- the resumable end state per seed;
- the resume-equality gate in preflight (192 continuous updates against 96 + 96 with a save and reload).

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a device distinct from the checkout's, at least 1 GiB free, and the write probe inside `E0057/attempt-01/`.
   - Set every `experiment_id` label to E0057 before the first launch.
   - Scan the copied sources for stale E0056 labels, any remaining branch tensors in the training path, and any `P̄@z` / `F̄@z` third-pass messages in the training path.
   - Save launch snapshots, hashes, environment and command lines.
   - Preserve every failed launch directory, smoke ones included. Never edit archived files in place; use sidecar files.
   - If this plan is inconsistent or impossible as written, **stop before launch and report to the coordinator.** Do not resolve inconsistencies yourself.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON when it is written, or as a sidecar.
3. **Preflight.**
   - **Start identity against E0051, all bitwise:** the model state after construction, the encoder output, the development residual matrix, look-0 raw and EMA NLL, and the global RNG state. Build the reference with E0051's own sealed runner.
   - **Optimizer.** One Adam group of exactly 22 tensors at 0.001 with zero weight decay. No tensor named `branch_in` or `branch_out` exists in the model.
   - **First 192 updates.** The batches and orientation equal E0051's. The raw state hash, raw NLL and EMA NLL at update 192 (look 1 here) equal E0051's look 2.
   - **Stream.** The per-seed generator yields 1,440 passes. The full trace equals E0055's archived trace, whose first 720 passes are E0051's.
   - **Inherited checks:** frozen tensors, closure and input gates; perturb-and-restore on all 22 parameters; replay of E0055 raw and EMA, and E0051 raw and EMA, and E0052 EMA, at their locked cutoffs within `1e-6`, with grids equal to the archive.
   - **Resume-equality gate,** as above.
   - **Time projection.** E0051's recipe took about 3,473 s per seed for 138,240 updates. Project this run's fit from the smoke and preflight timing; stop and report before the real fit if it exceeds the 11 h 50 min run-stage deadline.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 276,480 Adam calls, validating every 192 updates for 1,441 looks.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - Save the EMA and raw states needed for the selected looks, the truncation arm and the resumable end state. Do not save every look.
   - **Prefix gate at look 720 (update 138,240).** Against E0051: the batch trace and orientation; raw and EMA development NLL at looks 0–720 equal E0051's looks 0, 2, …, 1,440; the raw state hash at look 720 equals E0051's final raw state, if archived; all 22 Adam step counts are 138,240.
   - **Post-fit checks:** 1,440 passes, each covering all 6,144 rows once, with 720 presentations per orientation; every parameter took 276,480 Adam steps at a constant 0.001 with zero weight decay; the decoder stayed bitwise frozen.
   - **Descriptive outputs,** never used for selection: free F1 at E0055's EMA cutoffs (0.54 and 0.64) every 6th look, for raw and EMA; training loss and development NLL per look; the training-subset NLL; norms of `second_glob`, `second_wide` and the third pass every 12th look.
   - Expect about 2.0 hours.
   - Stay alive until the fit finishes, then complete scoring and sealing yourself. Wait with a blocking foreground loop, not a short-lived monitor.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the primary EMA state at its earliest EMA-NLL minimum and the secondary raw state at its earliest raw-NLL minimum, both over all 1,441 looks; select the truncation arm over looks 0–720. Calibrate each on 0.01–0.99, ties toward the lowest.
   - Score E0055 EMA and raw, E0051 EMA and raw, and E0052 EMA at their locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Diagnostics** (descriptive, E0051's definitions), on the selected E0057 EMA states: the true-prefix against free-rollout gap, and the error taxonomy with margins.
   - Create every output directory before writing. Save all grids as graphs × cutoffs (64 × 99), and all per-graph rows.
6. **Analyse and seal.**
   - **Primary.** E0057 EMA minus E0055 EMA. Use graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries:** raw minus E0055 raw (registered); the descriptive 2 × 2 contrasts above; EMA minus own raw; raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out on the threshold only, with checkpoints fixed, for the primary and the raw secondary, under both conventions (control cutoff re-calibrated, and locked).
   - **Curves and NLL.** Raw and EMA development NLL medians over looks 300–360, 660–720 and 1,320–1,440, against E0051's (looks 2k) and E0055's; training-loss and training-subset NLL medians over the same blocks, with E0056's subset NLL for reference; per-seed minima and their looks; F1-curve slopes over looks 960–1,440 and 1,200–1,440.
   - **Caps.** Twelve hours, a run-stage deadline of 11 h 50 min, and 1 GiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. The sealer checks that every launch directory named in `repair-log.json` exists. Include `base_commit` and `launch_commit` in the manifest. List the checkpoint SHA-256s in the report. Seal, then read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations, and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favor the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero. Any other valid completion raises it from one to two. A non-promoted result with a positive mean and both seeds positive enters E0059's set Q as "remove the branch".
