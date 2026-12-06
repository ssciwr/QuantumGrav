# E0065 the closing combination: second branch, second global block and clip 1,000, on E0058's recipe

## Question and control

Batch 13's closing rule was registered in [its proposal](../../proposals/batch-13.md) before E0061 ran. Q is the set of factors from E0061–E0064 that were not promoted but had a positive primary mean and both seeds positive. Q holds three factors:

| Record | Factor | Primary vs E0058 EMA | Seeds 7 / 17 |
| --- | --- | --- | --- |
| [E0061](../E0061/result.md) | a second pair-scorer branch | +0.001581 [−0.001520, 0.004769] | +0.002467 / +0.000695 |
| [E0062](../E0062/result.md) | a second global causal-order block | +0.001645 [−0.001032, 0.004450] | +0.001773 / +0.001517 |
| [E0063](../E0063/result.md) | gradient clip `max_norm` 10 → 1,000 | +0.001556 [−0.001408, 0.004561] | +0.001070 / +0.002041 |

E0064 (rate 0.004) was negative and is excluded. The incumbent has not changed since E0061, so the rule applies: **with two or more factors in Q, apply them all to the incumbent recipe at 276,480 updates.** Start identity against the incumbent applies; there is no archive prefix gate.

Does the combination of all three improve free ordered cover-link F1 on E0058's recipe? The three single-factor gains sum to +0.0048, so additivity would land just under the 0.005 margin. Expected 0 to +0.005.

**Control.** E0058's EMA states, the incumbent.

**The combined factor.** E0058's recipe with exactly these three changes, each built as in its own record:
- **Second pair-scorer branch (E0061).** `branch2_in` `nn.Linear(48, 32)` with `skip_init`, uniform ±1/√48, weight then bias, from a dedicated `torch.Generator` seeded `20261213 + seed`; `branch2_out` a bias-free `(1, 32)` zero parameter. Scorer forward `s = (base + F.linear(tanh(branch_in(x)), branch_out)) + F.linear(tanh(branch2_in(x)), branch2_out)`.
- **Second global block (E0062).** `first_glob2` `nn.Linear(21, 48)` with `skip_init`, uniform ±1/√21, weight then bias, from a dedicated `torch.Generator` seeded `20261214 + seed`; `second_glob2` a bias-free `(16, 144)` zero parameter. Base output `z0 + F.linear(H2, second_wide) + F.linear(H_g, second_glob) + F.linear(H_g2, second_glob2)`, with `H_g2 = cat(h_g2, parents@h_g2, children@h_g2)` and `h_g2 = tanh(first_glob2(x_g))`.
- **Clip (E0063).** `clip_grad_norm_` with `max_norm` 1,000, same call and parameter list (now all 31 tensors).
- **Optimizer.** E0058's 25 tensors, then `branch2_in.weight`, `branch2_in.bias`, `branch2_out`, then `first_glob2.weight`, `first_glob2.bias`, `second_glob2.weight`: 31 tensors (4,960 new values: 1,600 + 3,360), in the single Adam group at a constant 0.002 with zero weight decay and default betas and eps.

The two generators are dedicated, so `branch2_in` must equal E0061's draw and `first_glob2` E0062's draw bitwise. Both new outputs start at zero, so the model at construction computes exactly E0058's function.

Everything else is E0058's recipe:
- the 6,144-graph pool and its per-seed permutation stream, 1,440 passes of 192 batches of 32;
- duals on even passes, giving each graph 1,440 presentations, 720 per orientation (276,480 × 32 / 6,144 = 1,440);
- 276,480 updates, a look every 192 updates, 1,441 looks;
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

**Registered secondary.** E0065 raw minus E0058 raw at its locked values: seed 7 at look 1360, cutoff 0.54 (`26a2b337055e58591ce20ff4e9a5a43040b8c75a82f4ff609a324d356a038fd9`); seed 17 at look 1305, cutoff 0.54 (`10f0cf699a54d8eb8bee4fd14ce67843cb303c7df57699c3023ce7f9c27da2cc`). The raw mean is 0.9465153.

**Descriptive** (never used for selection or promotion):
- **Additivity.** The combined primary against the sum of the three single-factor primaries (+0.004782), per seed and graph-paired: combined − (E0061 + E0062 + E0063 − 2 × E0058), with a bootstrap interval over graphs using `default_rng(20261202)`.
- **Combined minus each single record,** EMA at each record's own selected looks and cutoffs: E0065 − E0061, E0065 − E0062, E0065 − E0063.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0065/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0061's runner (`d98e89634a6613a4f0385a27bb71c88f62f3756d9e7f9f44b1bf07f0c4d661f9`, the second branch), add E0062's `install_glob2` (`8e4542ed72f31b08168c90c8c482599eacbebfe18363ca3dd090ecff268e90c2`), and set the clip to 1,000 as in E0063 (`17d0ce8f322647f804e762b786a18934cf62da413d16d1df17e5017b1a70853f`). E0058's sealed runner (`7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a`) builds the in-memory control. Generate no data; keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests. Every other manifest the runner consumes must also be verified against its digest as recorded in that record's `result.md` (or, for B0000 and the train-extra data, where E0061–E0064's reports found them); list each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0063/attempt-01/artifact-manifest.json` | `3b6ab297d4a339ee4a54c85615a13492a7f563fc211e7f6085bd6b2ec34bedfb` |
  | `E0062/attempt-01/artifact-manifest.json` | `59351f3f4cd7269f3c4a81699b787f4021e572098761bb4955777b8d2f6c17f7` |
  | `E0061/attempt-01/artifact-manifest.json` | `6492c7dffcd18fc41d34174600de5da1266e9e7f1804e1d68650e47b059f1e4f` |
  | `E0058/attempt-01/artifact-manifest.json` | `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94` |
  | `E0057/attempt-01/artifact-manifest.json` | `d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2` |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0053/attempt-01/artifact-manifest.json` | `2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed` |

- **Grid layout.** E0058's and E0061–E0063's grids are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 13](../../proposals/batch-13.md): the training-subset NLL (raw and EMA, first 64 pool rows, original orientation, every 12th look and at the selected looks); the resumable end state per seed; the resume-equality gate in preflight (192 continuous updates against 96 + 96 with a save and reload). If the primary lands within 1 SE of the 0.005 margin, report the jackknife minimum, leave-k-out (k = 1, 2, 3, 5), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.

## Ordered execution and gates

1. **Storage and provenance.** Check the mount (distinct device, ≥ 1 GiB free, write probe inside `E0065/attempt-01/`). Set every `experiment_id` to E0065 before the first launch. Scan the copied sources for stale E0061, E0062 or E0063 labels, for any clip value other than 1,000 in the candidate's training path, and for any rate other than 0.002. Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory. If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** The complete path at a tiny budget in `smoke-test/`, marked `"non_evidential": true`.
3. **Preflight.**
   - **Start identity against E0058,** built with E0058's sealed runner, all bitwise: the 25 shared tensors and the frozen decoder, the encoder output, the development residual matrix, look-0 raw and EMA NLL, the look-0 shared-25 state hash against E0058's archive, and the global RNG state. `branch2_in` equals E0061's draw and `first_glob2` equals E0062's draw (rebuild each with its own generator and compare bitwise); `branch2_out` and `second_glob2` are all zero.
   - **Optimizer.** One Adam group of exactly 31 tensors at 0.002 with zero weight decay; clip `max_norm` 1,000.
   - **Update 1.** The pre-clip gradients of the 25 shared tensors and the loss vector are bitwise equal to E0058's rebuilt in memory. `branch2_out`'s and `second_glob2`'s gradients are finite and nonzero; `branch2_in`'s and `first_glob2`'s weight and bias gradients are exactly zero. Log the pre-clip norm and the clip coefficient (expected 1.0 if the norm is at most 1,000). The divergence from update 1 is declared.
   - **Batches.** The batches and orientation of the first 192 updates equal E0058's archived trace. E0058 rebuilt for 192 updates reproduces its archived look-1 hash and NLLs.
   - **Inherited checks:** frozen tensors, closure and input gates (including the `x_g` width of 21 and the scorer input width of 48); perturb-and-restore on all 31 parameters, including that `branch2_in` and `first_glob2` become active once their output parameters are nonzero; replay of E0058 raw and EMA at their locked cutoffs with grids equal to the archive.
   - **Resume-equality gate.**
   - **Time projection.** E0061 took 14,236 s per seed and E0062's block added about 0.0036 s per update; expect about 15,300 s per seed. Stop and report before the real fit if the projection exceeds 42,600 s.
   - Halt on any unresolved gate.
4. **Fit.** Each seed once, continuously, 276,480 Adam calls, validating every 192 updates for 1,441 looks. Write every fit output before any post-fit assertion. **Numerical instability is a valid failure:** log any non-finite loss, gradient or parameter, write the numerical-failure record, seal and report; do not retry. Save the EMA and raw states at the selected looks and the resumable end state.
   - **Post-fit checks:** the full trace and orientation log equal E0058's archive; 1,440 passes, 720 presentations per orientation; every parameter took 276,480 steps at a constant 0.002 with zero decay and `max_norm` 1,000; the decoder stayed bitwise frozen.
   - **Descriptive outputs:** free F1 every 6th look, raw and EMA, at E0058's archived curve cutoffs, 0.54 and 0.64; training loss and development NLL per look; the training-subset NLL; the pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction (above 1,000); norms of `branch_out`, `branch2_out`, `branch_in`, `branch2_in`, `first_glob`, `second_glob`, `first_glob2`, `second_glob2` and `second_wide` every 12th look.
   - Expect about 4.3 hours. Stay alive with a blocking foreground loop until the fit ends, then score and seal yourself. No retry without a coordinator decision.
5. **Select and score.** Primary EMA and secondary raw selections over all 1,441 looks; score E0058 EMA and raw at their locked cutoffs; callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly.
   - **Diagnostics** (E0051's definitions) on the selected EMA states: the free versus true-prefix gap against E0058's, paired, and the error taxonomy.
6. **Analyse and seal.**
   - **Primary.** E0065 EMA minus E0058 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries:** raw minus E0058 raw (registered); EMA minus own raw, against E0058's own EMA minus raw; raw matched minus shuffled.
   - **Descriptive:** the additivity contrast and the combined-minus-single contrasts above, using E0061–E0063's sealed grids at their selected cutoffs (verify each grid against its manifest).
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.** Raw and EMA development NLL, training loss and training-subset NLL medians over looks 300–360, 660–720 and 1,320–1,440, against E0058's and E0061–E0063's; per-seed minima and looks; F1 slopes over looks 960–1,440 and 1,200–1,440 at 0.54 and 0.64, against E0058's; the pre-clip norm distribution (percentiles 1, 50, 90, 99, 99.9 and the maximum).
   - **Seal.** Sealer stdout outside the manifest; `base_commit` and `launch_commit` in the manifest; checkpoint SHA-256s listed; seal and read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favour the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero; any other valid completion, a numerically unstable fit included, raises it from six to seven. After E0065, the batch-13 review runs before any further experiment.
