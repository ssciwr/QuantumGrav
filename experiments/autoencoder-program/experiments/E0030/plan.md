# E0030 split-half threshold-optimism diagnostic

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0030/`. The coordinator owns Git and the ledger.

## Question

Every promotion since E0019 used a threshold chosen on the same 64 development graphs that score it. [Batch 05](../../reviews/batch-05.md) listed a threshold-optimism diagnostic as its third priority. How much of each locked development F1 is threshold selection on the scored graphs? And do the promoted contrasts survive when every graph is scored at a threshold calibrated without it?

**This record fits nothing and changes no weights.** It rescores frozen archived states only. It cannot qualify for promotion. If it completes with every check passing, it counts as a valid non-improvement. It does not address checkpoint-selection optimism, because the checkpoints were also chosen by development NLL, and the result says so.

## States

Seven frozen states per seed, for seeds 7 and 17, each with its locked threshold and locked development F1:

| Label | Path under the archive root | Seed 7 | Seed 17 |
| --- | --- | --- | --- |
| E0019 | `E0019/attempt-01/<seed>/candidate/checkpoint.pt` | 0.60 / 0.8562337234616280 | 0.57 / 0.8488894598558545 |
| E0023 | `E0023/attempt-01/<seed>/candidate/checkpoint.pt` | 0.56 / 0.8632742138579488 | 0.56 / 0.8544828649610281 |
| E0027 raw | `E0027/attempt-01/<seed>/raw/checkpoint.pt` | 0.54 / 0.8730546608567238 | 0.62 / 0.8615403044968843 |
| E0028 raw | `E0028/attempt-01/<seed>/raw/checkpoint.pt` | 0.45 / 0.8746602507308125 | 0.58 / 0.8656154405325651 |
| E0028 EMA | `E0028/attempt-01/<seed>/ema/checkpoint.pt` | 0.52 / 0.8765562465414405 | 0.60 / 0.8661943357437849 |
| E0029 raw | `E0029/attempt-01/<seed>/raw/checkpoint.pt` | 0.50 / 0.8765756711363792 | 0.64 / 0.8688966548070312 |
| E0029 EMA | `E0029/attempt-01/<seed>/ema/checkpoint.pt` | locked values from E0029 `summary.json` | locked values from E0029 `summary.json` |

E0029 seed 7 EMA is the same file as E0028 seed 7 EMA. Score it once per label anyway, so the tables stay complete.

## Procedure

1. **Per-graph F1 grid.** For each state and seed, run the free greedy newest-first rollout once on the 64 development graphs. Compute per-graph ordered cover-link F1 at all 99 thresholds 0.01–0.99, with a strict probability > threshold. Use the same scoring path as E0029, and either reuse its rollout or prove grid equality to it.
2. **Replay.** At each locked threshold, the mean grid F1 must equal the locked development F1 within 1e-6. Stop before analysis on any mismatch.
3. **Preregistered split.** `perm = numpy.random.default_rng(20261204).permutation(64)`. Half A is the development positions `perm[:32]`, half B is `perm[32:]`, indexed in the cohort's frozen development order. Save both index lists. Use the same split for every state and seed.
4. **Cross-fitting.** For each state and seed, choose threshold t_A on half A by the standard rule: the highest mean F1 over those 32 graphs, with ties broken to the lowest threshold. Choose t_B on half B in the same way. Score half B's graphs at t_A and half A's graphs at t_B. This gives 64 cross-fitted per-graph F1 values per state and seed.
5. **Optimism.** For each state and seed report:
   - the locked in-sample mean F1;
   - the cross-fitted mean F1;
   - the optimism, as locked minus cross-fitted;
   - t_A and t_B;
   - the oracle in-sample F1 of each half at its own threshold.
6. **Cross-fitted paired contrasts.** Average the seed differences within each graph. Then bootstrap the 64 graphs 10,000 times with `default_rng(20261202)` and report the mean and the 95% percentile interval for:
   - E0029 raw − E0027 raw;
   - E0029 raw − E0019;
   - E0027 raw − E0023;
   - E0023 − E0019;
   - E0029 EMA − E0029 raw;
   - E0028 EMA − E0028 raw.

   Next to each, report the locked-threshold contrast recomputed from the same grid, and the number of seeds whose cross-fitted difference is positive.
7. **Sensitivity.** Repeat steps 3–6 for 200 further random splits from `default_rng(20261205)`, each a fresh `permutation(64)`. Report the mean and the 2.5 and 97.5 percentiles of each state's optimism and of each contrast's cross-fitted mean. These are descriptive and have no bootstrap.

## Interpretation rules, fixed in advance

- **A promotion is supported under cross-fitting** if its preregistered-split cross-fitted contrast has a positive mean, both seeds favour it, and the lower end of its 95% interval is above 0. The +0.005 margin is not applied, because this is not a promotion test.
- **The diagnostic changes no decision.** Any material finding goes to the batch-06 reviewer.
- A threshold-free check is out of scope.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify every digest before loading.

**Manifests:**

| Record | Manifest SHA-256 |
| --- | --- |
| E0019 | `0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4` |
| E0023 | `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6` |
| E0027 | `3cb6f338314fa35b724cb60ccb1772d79162c987ce874cf50f46ecf85e96bd85` |
| E0028 | `7bdacd4ba4509454ca80c2447bb1ea9c2b614aa38f1e94c6986fb62698f20449` |
| E0029 | `2097a923cabf1d038a15ec64442348c691d5236f2857072fe59697975147b2f9` |

**Checkpoints:**

| State | Seed 7 | Seed 17 |
| --- | --- | --- |
| E0019 | `a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c` | `50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a` |
| E0023 | `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee` | `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9` |
| E0027 raw | `f68cf61dfa92da3209342075aff56ec604bd83358029510fe5fe33c6418eab7c` | `1005b6081f6106aa37c0b149e77fb8f2613002ac4715b53d942c296d219c5578` |
| E0028 raw | `088efe758868746031611493dddfb653aeec886fdf5b3253ea003732a585c85e` | `c2d66e6f14248d78e228fbe6be5e069289761d2c8953bf081f6555db40c6fc78` |
| E0028 EMA | `61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec` | `68e8e522a6a3ea404d1083434e2a5fb094bdcdc501b523de751a7cfe2bd86884` |
| E0029 raw | `39bea61e314bb32cabadb6d34be9dc25e35a5bbabf254bad9233b3b74b9d42d8` | `82d4e6b4cc687d3de957135f5d88bbc843aef833569e4c0327f8f7e35a7b53b9` |
| E0029 EMA | `61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec` | `7372947457ef184f76f89538bce900756615e52d16a038492eeeedb737febc0c` |

**Frozen sources:**

- E0019/run_experiment.py `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`, imported unchanged.
- Decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`, with B0000 `results/<seed>/decoder.yaml`.
- B0000 `artifact-manifest.json` `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`, and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
- Split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` and the identical ordered cohort.

**Data access:** read only the allowlisted 64 development payloads. The training payloads are needed only if the copied loader requires them. Never touch the pilot test fold or any confirmation data.

## Runner requirements

Start from E0029's runner, launch script and sealer (`b3781d3b8f5c28b699c3f34909c7a07264028608ab9efa5b97077f3603564579`, `9ec2f36b596258b7e68a6f7d6fd43e1f270221ab0f0a78d2a8f427cc09cfebe7`, `95db69ca98d9d6918a81091a58773570dcc85c67fd285fc24d703a693e9f86fe`). Remove all fitting and keep the loading, rollout and scoring path. Keep:

- strict state loading with frozen-tensor equality to the cache model for every state;
- the altered-target rescoring assertion that F1 changes, on one state per seed;
- computed check flags, never hard-coded;
- correct E0030 IDs throughout;
- the rule that the launch copy equals the executed runner, with its SHA-256 recorded.

Save as JSON: the full 99-threshold per-graph grids, the split indices, the per-state results, the contrasts and the sensitivity summary.

## Ordered execution

1. **Archive setup.**
   - Probe the mount, device, capacity and write/fsync/read-back in the new, unused `E0030/attempt-01/`. Name the probe file for E0030.
   - Send all outputs, scratch, temporary files and caches there, using `python -B` and `TMPDIR` set inside the attempt. Write nothing to `/tmp` or `/private/tmp`.
   - Archive the launch bytes, commands, environment and plan hash.
2. **Digest checks and replay** as in step 2 of the procedure. Proceed autonomously on success.
3. **Analysis.** Run procedure steps 3–7. Use deterministic CPU and one thread.
4. **Caps and seal.**
   - Stay within 30 minutes and 500 MiB.
   - Seal `artifact-manifest.json` with ID E0030 and read back every artifact.
   - Report the optimism table, the contrast table with the support verdict for each, the sensitivity summary, the replay results, the archive manifest SHA-256 and any deviations.
   - Stop on failure with the evidence saved.
   - Do not stage, commit, push or edit the ledger.
