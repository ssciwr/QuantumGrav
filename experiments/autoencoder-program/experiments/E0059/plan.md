# E0059 the closing budget step: E0058's recipe at 552,960 updates

## Question and control

E0055 showed that doubling the budget pays off once the pair-scorer branch is present: E0057 measured a branch × budget interaction of +0.0077. E0058 then gained +0.0055 by doubling the rate. Seed 7's EMA-NLL minimum is at look 1,439 of 1,440, and its F1 is still rising.

Does doubling E0058's budget to 552,960 updates improve free ordered cover-link F1? This is E0059 of the [re-ranked batch 12](../../proposals/batch-11-12.md), under the closing budget-step rule registered there.

**Applying the registered rule.** The base is the incumbent after E0058, which is E0058. Q is the set of non-promoted factors from E0056–E0058 with a positive mean and both seeds positive, and it is **empty**:
- E0056 had a negative mean;
- E0057 had a negative mean;
- E0058 was promoted.

So E0059 is the base recipe at 552,960 updates, with the prefix gate and the truncation arm against E0058.

**Control.** E0058's EMA states, the incumbent.

**The single factor.** The budget, from 276,480 to 552,960 updates. Everything else is E0058's recipe:
- the three-pass model with the cover-neighbor third pass, the first widening block, the global causal-order block and the pair-scorer branch, 25 tensors;
- constant Adam at 0.002 with no weight decay, clip 10 and EMA 0.99;
- the 6,144-graph pool and its per-seed permutation stream, continued for 2,880 passes of 192 batches of 32;
- duals on even passes, giving each graph 2,880 presentations, 1,440 per orientation (552,960 × 32 / 6,144 = 2,880);
- a look every 192 updates, 2,881 looks;
- the loss and the scoring rules.

A second EMA tracker at 0.999 runs inside this fit for [E0060](../E0060/plan.md), registered before this launch. It only reads parameters.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The 0.99 EMA state at its earliest EMA development-NLL minimum over all 2,881 looks. Its cutoff is calibrated on 0.01–0.99, ties toward the lowest.

**Control.** E0058 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b` | 1439 | 0.52 | 0.9501421 |
| 17 | `2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0` | 1376 | 0.58 | 0.9505489 |

The mean is 0.9503455.

**Registered secondary.** E0059 raw (earliest raw-NLL minimum over all 2,881 looks) minus E0058 raw, at its locked values:
- seed 7 at look 1360, cutoff 0.54 (`26a2b337055e58591ce20ff4e9a5a43040b8c75a82f4ff609a324d356a038fd9`);
- seed 17 at look 1305, cutoff 0.54 (`10f0cf699a54d8eb8bee4fd14ce67843cb303c7df57699c3023ce7f9c27da2cc`).

The raw mean is 0.9465153.

**Truncation arm (a gate, not a contrast).** The earliest EMA-NLL minimum over looks 0–1,440, and the earliest raw-NLL minimum over the same looks, must reproduce E0058's selections exactly:
- the looks (EMA 1439 and 1376; raw 1360 and 1305);
- the cutoffs;
- the checkpoint digests;
- the grids and F1.

The second-half step is then E0059 minus E0058 itself and needs no extra arm.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256 and E0060's. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. The same worker then scores and seals E0060.
- **Ownership.**
  - The worker owns new source under `experiments/autoencoder-program/experiments/E0059/` and `E0060/`.
  - The coordinator owns Git and the ledger.
  - Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0058's `run_experiment.py` (SHA-256 `7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a`) with its `launch.py`, `seal.py` and `verify_seal.py`. Change only:
  - the budget and look count;
  - the second tracker;
  - the prefix gate and truncation arm (port E0055's from its runner, `75a62e7888efc2c2e6487a6fcbe9cc33ea00276978f32fb1048bf9ce50289eb8`, which gated against E0052);
  - the control and the labels.

  Run the fit continuously from the start. Do not resume from E0058's end state, because the 0.999 tracker needs looks 0–1,440. Generate no data, and keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests, together with every manifest E0058's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0058/attempt-01/artifact-manifest.json` | `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0057/attempt-01/artifact-manifest.json` | `d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2` |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |

- **Grid layout.** E0058's, E0056's and E0057's sealed grids are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, with the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Standing additions

Unchanged from E0058:
- the training-subset NLL every 12th look, for raw, 0.99 and 0.999;
- the resumable end state per seed, including the 0.999 tracker;
- the resume-equality gate in preflight, including the 0.999 tracker.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a distinct device, at least 1 GiB free, and write probes inside `E0059/attempt-01/` and `E0060/attempt-01/`.
   - Set the `experiment_id` labels.
   - Scan the copied sources for stale E0058 labels and any hard-coded 276,480 or 1,441 in the training path.
   - Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory.
   - If either plan is inconsistent or impossible as written, **stop before launch and report to the coordinator.**
2. **Smoke test.** Run the complete path, E0060 scoring included, at a tiny budget in `smoke-test/`, marked `"non_evidential": true`.
3. **Preflight.**
   - **Start identity against E0058,** rebuilt in memory with E0058's sealed runner, all bitwise: the model state, encoder output, development residual matrix, look-0 raw and EMA NLL, and the global RNG state.
   - **Optimizer.** One Adam group of 25 tensors at 0.002 with zero decay.
   - **First 192 updates.** They equal E0058's archive in batches, orientation, look-1 raw state hash, and raw and 0.99 EMA NLL.
   - **Tracker isolation.** With and without the 0.999 tracker, 192 updates give bitwise equal raw and 0.99 states and an unchanged global RNG state.
   - **Stream continuation.** Passes 1,441–2,880 continue the same per-seed generator with no reseeding, each a permutation of all 6,144 rows, duals on even passes. Report the first batch of pass 1,441.
   - **Inherited checks:** frozen tensors, closure and input gates, perturb-and-restore, and replay of E0058 raw and EMA at their locked cutoffs with grids equal to the archive.
   - **Resume-equality gate.**
   - **Time projection.** E0058's fit took 10,470 s for 276,480 updates; this run is expected at about 21,000 s per seed plus the second tracker's validation. Stop and report before the real fit if the projection exceeds the 11 h 50 min (42,600 s) run-stage deadline.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 552,960 Adam calls, validating raw, 0.99 and 0.999 states every 192 updates for 2,881 looks.
   - Write every fit output before any post-fit assertion.
   - Log any non-finite value; a non-finite value is a valid failure, to be sealed and reported without retry.
   - Save these states:
     - the 0.99 state and the raw state at their earliest minima over looks 0–1,440 and over 0–2,880;
     - the 0.999 state at its earliest minimum over looks 0–1,440 and over 0–2,880;
     - the resumable end state.
   - **Prefix gate, after the fit.** Looks 0–1,440 equal E0058's archive bitwise: batch trace, orientation log, raw state hash per look, and raw and 0.99 EMA NLL per look. In addition, the look-1,440 raw, 0.99 EMA and Adam states equal E0058's resumable end state.
   - **Post-fit checks:**
     - 2,880 passes, 1,440 presentations per orientation;
     - every tensor took 552,960 steps at a constant 0.002 with zero decay;
     - the decoder stayed bitwise frozen.
   - **Descriptive outputs:**
     - free F1 at E0058's EMA cutoffs every 6th look;
     - training loss and development NLL per look;
     - the training-subset NLL;
     - pre-clip gradient-norm and clip summaries per look;
     - norms every 12th look.
   - Expect about 6 hours. Stay alive until the fit finishes with a blocking foreground loop, then score and seal both records. Do not retry a failed fit without a coordinator decision.
5. **Select and score (E0059).**
   - Run the primary and raw selections over all 2,881 looks, and the truncation arm over looks 0–1,440 as a gate.
   - Score E0058 EMA and raw at their locked cutoffs.
   - Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - Diagnostics as in E0058, on the selected EMA states.
6. **Analyse and seal (E0059).**
   - **Primary.** E0059 EMA minus E0058 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and seed deltas.
   - **Secondaries:** raw minus E0058 raw; EMA minus own raw; raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half and leave-one-out under both conventions.
   - **Curves and NLL.** Medians over looks 660–720, 1,320–1,440 and 2,760–2,880 against E0058's; per-seed minima and their looks; F1 slopes over looks 2,400–2,880 and 2,640–2,880.
   - **Caps.** Twelve hours, a run-stage deadline of 11 h 50 min, and 1 GiB per attempt.
   - Seal `E0059/attempt-01/` with `base_commit` and `launch_commit`, and read it back.
7. **E0060.** Score, analyse and seal `E0060/attempt-01/` as its [plan](../E0060/plan.md) specifies, after E0059's seal, recording E0059's manifest digest.
8. **Report.** One report covering both records: commands, paths, digests, runtimes, bytes, every gate, all contrasts, the diagnostics, deviations and the first unresolved failure. Leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favor the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero; any other valid completion, a numerically unstable fit included, raises it from zero to one. E0060 is counted after E0059, as its plan states.
