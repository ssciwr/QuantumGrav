# E0056 global message passing in the third residual pass, on E0055's recipe

## Question and control

E0051 showed that global causal-order inputs help: its block reads |past|, |future| and their means over the causal past and future, and it gained +0.0085 over a capacity-matched local block. That information enters once, at the input. The three neighbor-residual passes still aggregate only over cover neighbors, so codes see the causal past and future only through the input block.

Does replacing the third residual pass's cover-neighbor messages with means over the causal past and future improve free ordered cover-link F1? This is E0056 of the [re-ranked batch 12](../../proposals/batch-11-12.md), the batch-11 review's follow-up 2 and the proposal's global follow-up, whose condition E0051 met.

**Control.** E0055's EMA states, the incumbent.

**The single factor.** The third pass changes from

`z + F.linear(cat(incoming@z, outgoing@z), neighbor_residual_third)`

to

`z + F.linear(cat(P̄@z, F̄@z), neighbor_residual_third)`.

- `z` is the two-pass encoder output, as before.
- `P̄` is the transpose of the Boolean closure `C`, row-normalized by `max(1, row sum)`: the mean over each atom's causal past.
- `F̄` is `C`, row-normalized the same way: the mean over each atom's causal future.
- `C` is exactly the closure the global block already computes from the encoder's own input (`global_inputs` / `closure` in E0055's runner). No target information enters.
- `neighbor_residual_third` keeps its shape (16 × 32), its zero initialization and its name. The parameter count is unchanged and the optimizer still holds 25 tensors. The message order is past first, then future, matching incoming then outgoing.

Everything else is E0055's recipe:
- the first widening block, the global causal-order block and the pair-scorer branch;
- the 6,144-graph pool and its per-seed permutation stream, 1,440 passes of 192 batches of 32;
- duals on even passes, giving each graph 1,440 presentations, 720 per orientation (276,480 × 32 / 6,144 = 1,440);
- constant Adam at 0.001, no weight decay, clip 10;
- 276,480 updates, a look every 192 updates, 1,441 looks;
- the loss, EMA 0.99, and the scoring rules.

Because the third-pass parameter starts at zero, the model at construction computes exactly E0055's function. At update 1, the gradient of every other tensor is unchanged, because the zero parameter blocks the new messages from reaching the output and its derivative. Only the third-pass gradient differs. The runs diverge from update 1 onward.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks. Its cutoff is calibrated on 0.01–0.99, ties toward the lowest.

**Control.** E0055 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `c95cf65f5d6a38dd38de0ac1951a388fc85e8521c83ed1844619b11f79f0f0fb` | 1435 | 0.54 | 0.9435682 |
| 17 | `5032c4dcba5846e2886f68d7c4d6c04c0d89a1ac7ce2bf57fe4006bf117e235d` | 1434 | 0.64 | 0.9461759 |

The mean is 0.9448721.

**Registered secondary.** E0056 raw minus E0055 raw at E0055's locked raw values:
- seed 7 at look 1420, cutoff 0.66 (`558c22d43ce54697078ec355d20833c4cdb7b9ad3589d763301d9c9173131c55`);
- seed 17 at look 1371, cutoff 0.52 (`2e6e2adc3cc55ac6bf83fe64efee91b60b826512d44871d7680fbfa0244ff2a6`).

The raw mean is 0.9430187.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0056/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0055's `run_experiment.py` (SHA-256 `75a62e7888efc2c2e6487a6fcbe9cc33ea00276978f32fb1048bf9ce50289eb8`) with its `launch.py`, `seal.py` and `verify_seal.py`. Change only the third pass's messages, the control, the labels, and the standing additions below. Drop E0055's prefix gate against E0052 and its truncation arm; this record has neither. Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests, together with every manifest E0055's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0052/attempt-01/artifact-manifest.json` | `c0d26019bd69b3665da9905049b9ad2c64f33d087c0756375c5f9bca83bb4423` |
  | `E0051/attempt-01/artifact-manifest.json` | `abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab` |

- **Run setup.** Deterministic CPU, one thread per seed, with the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Standing additions (from the batch-12 registration)

- **Training-subset NLL.** Every 12th look, and at the selected looks, evaluate the frozen raw and EMA states on the first 64 rows of the training pool, in row order and original orientation, with the same NLL as development validation. Descriptive only; never used for selection.
- **Resumable end state.** At the end of each seed's fit, save the raw and EMA tensors, the Adam moments and step counts, the stream generator state and position, and the look index.
- **Resume-equality gate (preflight).** For each seed, run 192 updates continuously; separately run 96 updates, save the resumable state, reload it into a fresh process-state and run 96 more. The raw state, EMA state, Adam state and next-batch indices must be bitwise equal to the continuous run.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a device distinct from the checkout's, at least 1 GiB free, and the write probe inside `E0056/attempt-01/`.
   - Set every `experiment_id` label to E0056 before the first launch.
   - Scan the copied sources for stale E0055 labels, stale controls (E0051 or E0052 as the primary control), and any remaining `incoming @ z, outgoing @ z` in the third pass.
   - Save launch snapshots, hashes, environment and command lines.
   - Preserve every failed launch directory, smoke ones included. Never edit archived files in place; use sidecar files.
   - If this plan is inconsistent or impossible as written, **stop before launch and report to the coordinator.** Do not resolve inconsistencies yourself.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON when it is written, or as a sidecar.
3. **Preflight.**
   - **Closure gate.** The closure used by the third pass equals the independent Warshall closure on every pool graph, dual and development graph. `P̄` and `F̄` rows sum to 1 where the past or future is nonempty and to 0 otherwise.
   - **Start identity against E0055, all bitwise:** the model state after construction, the encoder output, the development residual matrix, look-0 raw and EMA NLL, and the global RNG state. Build the reference with E0055's own sealed runner.
   - **Optimizer.** One Adam group of exactly 25 tensors at 0.001 with zero weight decay.
   - **Update 1.** On the first batch, the gradients of the 24 tensors other than `neighbor_residual_third` are bitwise equal to E0055's rebuilt in memory. The `neighbor_residual_third` gradient is nonzero and differs from E0055's. Report the pre-clip norms and clip coefficients of both.
   - **Batches.** The batches and orientation of the first 192 updates equal E0055's archived trace.
   - **Inherited checks:** frozen tensors and input gates; perturb-and-restore on all 25 parameters, including that perturbing `neighbor_residual_third` changes codes and validation; replay of E0055 raw and EMA at their locked cutoffs within `1e-6`, with grids equal to the archive.
   - **Resume-equality gate,** as above.
   - **Time projection.** E0055's fit took 10,582 s per seed. Project this run's fit from the smoke and preflight timing. The run-stage deadline is 11 h 50 min; stop and report before the real fit if the projection exceeds it.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 276,480 Adam calls, validating every 192 updates for 1,441 looks.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - Save the EMA and raw states needed for the selected looks and the resumable end state. Do not save every look.
   - **Post-fit checks:** the full trace equals E0055's archived trace and orientation log; 1,440 passes each cover all 6,144 rows once, 720 presentations per orientation; every parameter took 276,480 Adam steps at a constant 0.001 with zero weight decay; the decoder stayed bitwise frozen.
   - **Descriptive outputs,** never used for selection: free F1 at E0055's EMA cutoffs (0.54 and 0.64) every 6th look, for raw and EMA; training loss and development NLL per look; the training-subset NLL; norms of `neighbor_residual_third`, `branch_out`, `second_glob` and `second_wide` every 12th look.
   - Expect about 3.0–3.3 hours.
   - Stay alive until the fit finishes, then complete scoring and sealing yourself. Wait with a blocking foreground loop, not a short-lived monitor.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the primary EMA state at its earliest EMA-NLL minimum and the secondary raw state at its earliest raw-NLL minimum, both over all 1,441 looks. Calibrate each on 0.01–0.99, ties toward the lowest.
   - Score E0055 EMA and raw at their locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** On the selected E0056 states, swap the third pass's messages back to `cat(incoming@z, outgoing@z)` with the trained parameter, and also zero `neighbor_residual_third`. Report F1 at the selected cutoff for each, and restore exactly.
   - **Diagnostics** (descriptive, E0051's definitions), on the selected E0056 EMA states: the true-prefix against free-rollout gap, and the error taxonomy with margins.
   - Create every output directory before writing. Save all grids as graphs × cutoffs (64 × 99), and all per-graph rows.
6. **Analyse and seal.**
   - **Primary.** E0056 EMA minus E0055 EMA. Use graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries:** raw minus E0055 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out on the threshold only, with checkpoints fixed, for the primary and the raw secondary. Report both conventions: control cutoff re-calibrated, and control cutoff locked.
   - **Curves and NLL.** Raw and EMA development NLL medians over looks 660–720 and 1,320–1,440, against E0055's; training-loss and training-subset NLL medians over the same blocks; per-seed minima and their looks; F1-curve slopes over looks 960–1,440 and 1,200–1,440.
   - **Caps.** Twelve hours, a run-stage deadline of 11 h 50 min, and 1 GiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. The sealer checks that every launch directory named in `repair-log.json` exists. Include `base_commit` and `launch_commit` in the manifest. List the checkpoint SHA-256s in the report. Seal, then read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations, and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favor the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero. Any other valid completion raises it from zero to one. A non-promoted result with a positive mean and both seeds positive enters E0059's set Q.
