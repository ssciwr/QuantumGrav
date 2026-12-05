# E0061 a second pair-scorer branch on E0058's recipe

## Question and control

E0052's pair-scorer branch was worth +0.0031 at 138,240 updates and +0.0108 at 276,480 (E0057's 2 × 2, interaction +0.0077). The pair readout is the only component not widened since E0052. Is it still capacity-limited at the incumbent's budget and rate?

Does a second, parallel pair-scorer branch improve free ordered cover-link F1 on E0058's recipe? This is E0061, follow-up 1 of [batch 13](../../proposals/batch-13.md).

**Control.** E0058's EMA states, the incumbent.

**The single factor.** One added branch, built exactly like E0052's (`install_branch` in E0058's runner), with its own names and generator:
- **Input.** The same tensor the existing scorer's first linear layer and `branch_in` receive, `cat(child, parent, child·parent)`, width d = 48. Read d from the code and assert 48.
- **`branch2_in`.** `nn.Linear(48, 32)` built with `torch.nn.utils.skip_init`, filled uniform on ±1/√48, weight then bias, from a dedicated `torch.Generator` seeded `20261213 + seed`. Draw nothing from the global RNG.
- **`branch2_out`.** A bias-free `(1, 32)` parameter, zero at start.
- **Forward.** `s = (base + F.linear(tanh(branch_in(x)), branch_out)) + F.linear(tanh(branch2_in(x)), branch2_out)`, in that order, wherever the scorer runs (training, validation, free rollout, F1 curve). Adding an exact zero keeps the start bitwise E0058's.
- **Optimizer.** E0058's 25 tensors plus `branch2_in.weight`, `branch2_in.bias` and `branch2_out`: 28 tensors, 1,600 new values, in the single Adam group at a constant 0.002 with zero weight decay. (The batch-13 proposal's "27 tensors" miscounted: E0052's branch added three tensors, and so does this one.)

Everything else is E0058's recipe:
- the 6,144-graph pool and its per-seed permutation stream, 1,440 passes of 192 batches of 32;
- duals on even passes, giving each graph 1,440 presentations, 720 per orientation (276,480 × 32 / 6,144 = 1,440);
- clip 10, 276,480 updates, a look every 192 updates, 1,441 looks;
- the loss, EMA 0.99 and the scoring rules.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks, its cutoff calibrated on 0.01–0.99, ties toward the lowest.

**Control.** E0058 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b` | 1439 | 0.52 | 0.9501421 |
| 17 | `2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0` | 1376 | 0.58 | 0.9505489 |

The mean is 0.9503455.

**Registered secondary.** E0061 raw minus E0058 raw at its locked values: seed 7 at look 1360, cutoff 0.54 (`26a2b337055e58591ce20ff4e9a5a43040b8c75a82f4ff609a324d356a038fd9`); seed 17 at look 1305, cutoff 0.54 (`10f0cf699a54d8eb8bee4fd14ce67843cb303c7df57699c3023ce7f9c27da2cc`). The raw mean is 0.9465153.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0061/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0058's `run_experiment.py` (SHA-256 `7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a`) with its `launch.py`, `seal.py` and `verify_seal.py`. Change only the second branch, the control (E0058, built in memory with E0058's sealed runner), the labels and the descriptive outputs below. Remove E0058's rate-change gates (step ratio) that do not apply; keep the gradient-norm and clip logging and the numerical-failure writer. Generate no data; keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests. Every other manifest E0058's runner consumes must also be verified against its digest as recorded in that record's `result.md`; list each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0058/attempt-01/artifact-manifest.json` | `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94` |
  | `E0057/attempt-01/artifact-manifest.json` | `d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2` |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0053/attempt-01/artifact-manifest.json` | `2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed` |

- **Grid layout.** E0058's grids are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Standing additions

As in [batch 13](../../proposals/batch-13.md): the training-subset NLL (raw and EMA, first 64 pool rows, original orientation, every 12th look and at the selected looks); the resumable end state per seed; the resume-equality gate in preflight (192 continuous updates against 96 + 96 with a save and reload). If the primary lands within 1 SE of the 0.005 margin, report the jackknife minimum, leave-k-out (k = 1, 2, 3, 5), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.

## Ordered execution and gates

1. **Storage and provenance.** Check the mount (distinct device, ≥ 1 GiB free, write probe inside `E0061/attempt-01/`). Set every `experiment_id` to E0061 before the first launch. Scan the copied sources for stale E0058 labels. Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory. If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** The complete path at a tiny budget in `smoke-test/`, marked `"non_evidential": true`.
3. **Preflight.**
   - **Start identity against E0058,** built with E0058's sealed runner, all bitwise: the model's 25 shared tensors, the encoder output, the development residual matrix, look-0 raw and EMA NLL, and the global RNG state. `branch2_in` equals its own generator draw and `branch2_out` is all zero.
   - **Optimizer.** One Adam group of exactly 28 tensors at 0.002 with zero weight decay.
   - **Update 1.** The gradients of the 25 shared tensors are bitwise equal to E0058's rebuilt in memory; `branch2_out`'s gradient is finite and nonzero; `branch2_in`'s weight and bias gradients are exactly zero. Log the pre-clip norms and clip coefficients of both. Report which tensors still equal E0058's after update 1.
   - **Batches.** The batches and orientation of the first 192 updates equal E0058's archived trace.
   - **Inherited checks:** frozen tensors, closure and input gates; perturb-and-restore on all 28 parameters, including that `branch2_in` becomes active once `branch2_out` is nonzero; replay of E0058 raw and EMA at their locked cutoffs with grids equal to the archive.
   - **Resume-equality gate.**
   - **Time projection.** E0058 took 0.0376 s per update per seed and E0052's branch added about 0.0143 s; expect about 14,400 s per seed. Stop and report before the real fit if the projection exceeds 42,600 s.
   - Halt on any unresolved gate.
4. **Fit.** Each seed once, continuously, 276,480 Adam calls, validating every 192 updates for 1,441 looks. Write every fit output before any post-fit assertion. A non-finite value is a valid failure: seal and report, no retry. Save the EMA and raw states at the selected looks and the resumable end state.
   - **Post-fit checks:** the full trace and orientation log equal E0058's archive; 1,440 passes, 720 presentations per orientation; every parameter took 276,480 steps at a constant 0.002 with zero decay; the decoder stayed bitwise frozen.
   - **Descriptive outputs:** free F1 at E0058's EMA cutoffs (0.52 and 0.58) every 6th look, raw and EMA; training loss and development NLL per look; the training-subset NLL; pre-clip gradient norms per look; norms of `branch_out`, `branch2_out`, `branch_in`, `branch2_in`, `first_glob`, `second_glob` and `second_wide` every 12th look.
   - Expect about 4 hours. Stay alive with a blocking foreground loop until the fit ends, then score and seal yourself. No retry without a coordinator decision.
5. **Select and score.** Primary EMA and secondary raw selections over all 1,441 looks; score E0058 EMA and raw at their locked cutoffs; callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, zero `branch2_out`, score at the selected cutoff, and restore exactly; separately zero `branch_out`.
   - **Diagnostics** (E0051's definitions) on the selected EMA states: the free versus true-prefix gap and the error taxonomy.
6. **Analyse and seal.**
   - **Primary.** E0061 EMA minus E0058 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries:** raw minus E0058 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.** Raw and EMA development NLL, training loss and training-subset NLL medians over looks 300–360, 660–720 and 1,320–1,440, against E0058's; per-seed minima and looks; F1 slopes over looks 960–1,440 and 1,200–1,440, against E0058's at the same cutoffs.
   - **Seal.** Sealer stdout outside the manifest; `base_commit` and `launch_commit` in the manifest; checkpoint SHA-256s listed; seal and read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favour the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero; any other valid completion, a numerically unstable fit included, raises it from two to three. A non-promoted result with a positive mean and both seeds positive enters E0065's set Q.
