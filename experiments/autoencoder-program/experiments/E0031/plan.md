# E0031 cross-fitted checkpoint and threshold selection on the replayed E0029 trajectory

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0031/`. The coordinator owns Git and the ledger.

## Question

[Batch 06](../../reviews/batch-06.md) finding 1 and proposal 2 raise a question about the budget promotions. E0027 (360 epochs) and E0029 (1,440 epochs) chose both their checkpoint and their threshold on the same 64 development graphs that score them. E0029's longer trajectory offers four times as many checkpoint candidates.

**How large are these gains when the checkpoint and the threshold are both selected on graphs disjoint from the scored ones?**

**Counting policy, fixed in advance:** this diagnostic changes no weights and no decision. It cannot qualify. If it completes with every check passing, it counts as a valid non-improvement, and the count goes from 1 to 2.

## Replay

Rerun E0029's fit exactly, with the same code path, start states, seeds, order generator, batch, loss, clip, constant Adam rate of 1e-3, EMA decay of 0.99, `e0002.EPOCHS = 1440`, and 17,280 updates. The one addition is that the raw validation callback also records the per-graph raw development NLL vector, of length 64, at every epoch 0–1,440. That vector is already computed: the callback's `validation(model, joint)` returns it before taking the mean. Also keep each epoch's raw state in memory, or in the attempt's scratch, as a CPU copy. Each state is about 42 KB, roughly 61 MB per seed.

**Identity requirements.** Compute every flag, and stop before any rollout if one fails.

1. The full 17,280-entry batch trace equals E0029's `<seed>/fit/actual_update_trace.json`.
2. All 1,441 per-epoch raw-state hashes, and the raw and EMA curves, equal E0029's `<seed>/fit/ema_validation_curve.json` exactly.
3. The mean of each epoch's per-graph NLL vector equals the recorded raw-curve value exactly.
4. Each full-set earliest argmin of raw NLL must equal the archived selected epoch, and the state at that epoch must equal the archived checkpoint under `torch.equal`:

   | Horizon | Record | Seed 7 epoch | Seed 17 epoch |
   | --- | --- | ---: | ---: |
   | 0–360 | E0027 raw | archived | archived |
   | 0–720 | E0028 raw | 610 | 709 |
   | 0–1,440 | E0029 raw | 789 | 1169 |

   Read E0027's epochs from its archived `summary.json`.
5. The learning rate is a constant 1e-3 over all updates.

## Analysis

Use the horizons H ∈ {360, 720, 1440} and E0030's preregistered split: `default_rng(20261204).permutation(64)`, with half A at positions `perm[:32]` and half B at `perm[32:]`. For each seed, horizon and half:

1. Select the checkpoint e_A(H): the earliest argmin over epochs 0..H of half A's mean per-graph raw NLL.
2. Compute the 99-threshold per-graph F1 grid for that state on all 64 graphs. Use the E0029 free-rollout scoring path, with a strict probability > threshold and thresholds 0.01–0.99. Cache grids by (seed, epoch), so each distinct state is rolled out only once.
3. Select t_A: half A's highest mean F1, with ties broken to the lowest threshold.
4. Score half B's graphs at (e_A(H), t_A). Do the same with the halves swapped. This gives 64 fully cross-fitted per-graph F1 values per seed and horizon.

**Report:**

- **Selected epochs and thresholds:** e_A, e_B, t_A and t_B per seed and horizon.
- **Fully cross-fitted means** per seed and horizon. Compare each with:
  - the locked in-sample F1 of the full-set selection;
  - the threshold-only cross-fitted value, which keeps the full-set checkpoint. For H = 360, 720 and 1,440 these equal E0030's E0027 raw, E0028 raw and E0029 raw values, which must reproduce exactly.
- **Checkpoint optimism per horizon:** threshold-only cross-fitted minus fully cross-fitted.
- **Fully cross-fitted paired contrasts:** 1,440 − 360, 1,440 − 720 and 720 − 360. Average the seed differences within each graph, then bootstrap the 64 graphs 10,000 times with `default_rng(20261202)`. Report the mean, the 95% percentile interval and the number of seeds positive.
- **NLL-only analogue:** over the preregistered split and the 200 splits from `default_rng(20261205)`, as in E0030. Report the held-out-half mean NLL at the half-selected epoch for each horizon, the 1,440 − 360 difference and the in-sample optimism. This needs no rollouts.
- **F1 sensitivity over the 200 splits:** compute grids for the distinct (seed, epoch) states that the splits select, at most 120 new states in total. If more are needed, take them in order of selection frequency, and report the fraction of split-horizon selections covered and which splits were fully covered. Report the fully cross-fitted 1,440 − 360 mean across the covered splits, with its 2.5 and 97.5 percentiles and the fraction positive. These are descriptive only.

## Interpretation rules, fixed in advance

- If the fully cross-fitted 1,440 − 360 contrast on the preregistered split has a lower 95% bound at or below 0, the coordinator annotates E0029. C0002 then preregisters E0027 raw as an extra locked comparator. E0029 stays the incumbent either way, because the standard rule decided it.
- If the lower bound is above 0 and both seeds are positive, E0029's gain over E0027 is supported under full cross-fitting.
- Nothing here changes any decision or the incumbent.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify every digest before loading.

**Manifests:**

| Record | Manifest SHA-256 |
| --- | --- |
| E0029 | `2097a923cabf1d038a15ec64442348c691d5236f2857072fe59697975147b2f9` |
| E0028 | `7bdacd4ba4509454ca80c2447bb1ea9c2b614aa38f1e94c6986fb62698f20449` |
| E0027 | `3cb6f338314fa35b724cb60ccb1772d79162c987ce874cf50f46ecf85e96bd85` |
| E0023 | `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6` |
| E0030 | `56edfcb233eaefa30fe9b294ab7f411fc479cb0b25586a613780c979f1c73639` |

Take the trace, curve and hash files' digests from E0029's manifest.

**Checkpoints:**

| Record | Seed 7 | Seed 17 |
| --- | --- | --- |
| E0029 raw | `39bea61e314bb32cabadb6d34be9dc25e35a5bbabf254bad9233b3b74b9d42d8` | `82d4e6b4cc687d3de957135f5d88bbc843aef833569e4c0327f8f7e35a7b53b9` |
| E0028 raw | `088efe758868746031611493dddfb653aeec886fdf5b3253ea003732a585c85e` | `c2d66e6f14248d78e228fbe6be5e069289761d2c8953bf081f6555db40c6fc78` |
| E0027 raw | `f68cf61dfa92da3209342075aff56ec604bd83358029510fe5fe33c6418eab7c` | `1005b6081f6106aa37c0b149e77fb8f2613002ac4715b53d942c296d219c5578` |
| E0023 start | `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee` | `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9` |

**Frozen sources:**

- E0029/run_experiment.py `b3781d3b8f5c28b699c3f34909c7a07264028608ab9efa5b97077f3603564579`, run_attempt.sh `9ec2f36b596258b7e68a6f7d6fd43e1f270221ab0f0a78d2a8f427cc09cfebe7` and seal.py `95db69ca98d9d6918a81091a58773570dcc85c67fd285fc24d703a693e9f86fe`, all as starting points.
- E0019/run_experiment.py `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`, imported unchanged.
- The decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`.
- B0000's manifest `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036` and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
- The split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5`.

**Data access:**

- Fit on the 384 training graphs only.
- Use the 64 development graphs for validation and scoring.
- Never touch the pilot test fold or any confirmation data.

## Runner requirements

Copy E0029's runner, launch script and sealer. Change only:

- the IDs and paths;
- the per-graph NLL recording and the in-memory epoch states;
- the full-trajectory identity checks against E0029;
- the analysis above, which replaces E0029's candidate scoring.

**Keep:**

- strict loading and frozen-tensor equality to the cache model for every rolled-out state;
- altered-target rescoring with its changed-F1 assertion, on one state per seed;
- computed identity flags;
- correct E0031 IDs;
- the rule that the launch copy equals the executed runner, with its SHA-256 recorded and asserted at start.

**Changes adopted from batch 06:**

- Save the full 99-threshold per-graph grid for every rolled-out state.
- Name the storage probe for E0031.
- Do not copy E0029's `fit/raw_fit/` outputs under that name. If `e0002.fit` writes them, put them in `fit/ema_selected_internal/` and add a README line explaining that they hold the raw weights at the EMA-selected epoch and the EMA curve.
- Save the per-graph NLL matrices (1,441 × 64 per seed) as JSON or `.npy`.
- Do not archive the per-epoch states. Archive only the states that were rolled out, as checkpoints.

## Ordered execution

1. **Archive setup.**
   - Probe the mount, device, capacity and write/fsync/read-back in the new, unused `E0031/attempt-01/`.
   - Send all outputs, scratch, temporary files, caches and every worker bookkeeping file there. Use `python -B` and set TMPDIR inside the attempt. Write nothing to `/tmp` or `/private/tmp`.
   - Archive the launch bytes, commands, environment and plan hash.
2. **Preflight.** Verify the digests. Replay E0029 raw, E0028 raw, E0027 raw and E0023 at their locked thresholds to within 1e-6. Check the frozen tensors. Proceed autonomously on success.
3. **Replay fit.** Run one 1,440-epoch fit per seed, using deterministic CPU and one thread. Expect about 380–390 s per seed. Check identity before any rollout.
4. **Analysis.** Run the preregistered split first, then the NLL-only sensitivity, then the F1 sensitivity, within the state cap and the time cap.
5. **Caps and seal.**
   - Stay within 30 minutes and 500 MiB.
   - After the first seed's replay, project the total time. If it would breach the cap, stop and report.
   - The F1 sensitivity may be cut short to stay within the cap. Record how far it got.
   - Seal `artifact-manifest.json` with ID E0031 and read back every artifact.
   - Report the identity results, the selection table, checkpoint optimism, the three fully cross-fitted contrasts with intervals, the NLL-only and F1 sensitivity, the SHA-256 of the runner, launch script, sealer and manifest, the wall time and size, and any deviations.
   - Stop on failure with the evidence saved. Ask the coordinator before any replacement run.
   - Do not stage, commit, push or edit the ledger.
