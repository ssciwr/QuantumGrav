# E0079 the 24,576-graph pool: E0073's end state resumed for updates 829,441–1,105,920 at Adam 0.0005 on a pool adding train-extra-04 and train-extra-05, with a fresh stream

**Decision: valid non-improvement; the count rises from five to six.** E0073's end state, resumed at Adam 0.0005 for 276,480 updates on a 24,576-graph pool (E0076's 12,288 rows plus 12,288 new graphs, train-extra-04 and -05, generated from CausalSets.jl 67c21ae) with a fresh per-seed stream, selected its EMA states in its own segment (looks 5,751 / 5,758) and gave mean development free ordered cover-link F1 0.9630904, against the incumbent E0073 EMA's 0.9620315.

- The paired difference was **+0.001059**, with a 95% interval of [−0.000221, 0.002360]: unresolved, and 6.0 SE below the 0.005 margin.
- Both seeds were positive: +0.001983 for seed 7 and +0.000135 for seed 17.
- One of the three counting criteria holds (both seeds positive); the lower bound is below zero and the gain is about a fifth of the margin, so E0079 is not promoted.
- **Against its matched reference E0076 EMA** (same start state, rate and budget on the 12,288 pool), E0079 − E0076 was **−0.000028** [−0.001069, 0.001044], unresolved, seeds split (+0.000655 / −0.000710). The registered batch-16 rule (positive mean with both seeds positive) is not met: **the 24,576 pool does not enter Q16**. Q16 is empty, so E0080's base B is E0076's lineage.

The coordinator re-verified the manifest (660 artifacts, 277,134,875 bytes, none bad; `verify_seal.py` read-back passed) and recomputed the primary independently from the sealed grids `{7,17}/ema/grid_f1_per_graph_99_thresholds.npy` against E0073 attempt-02's sealed grids (`393a7b11…`, `95872d69…`) at 0.62 / 0.60, with the bootstrap `default_rng(20261202)`, using a scratch copy of `tools/recompute_primary.py` patched for the control's `attempt-02/` path and the curve key `validation_nll_by_look`. It reproduced exactly (+0.001059 [−0.000221, 0.002360], SE 0.000661), found the same cutoffs (0.62 / 0.62), and reproduced the matched contrast against E0076 (−0.000028 [−0.001069, 0.001044]). The earliest EMA-NLL minima of the own segment curves are at indices 1,430 and 1,437 (looks 5,751 and 5,758), and the spliced 5,761-look curves in `spliced_curves.json` give the same looks for EMA and 5,606 / 5,311 for raw, with the minima over looks 0–4,320 at E0073's 4,312 / 4,288. The replayed E0073 EMA grids equal the archived attempt-02 grids bitwise.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0079 EMA (primary)** | 5,751 / 0.62 / 0.9635663 | 5,758 / 0.62 / 0.9626146 | 0.9630904 |
| E0079 raw | 5,606 / 0.49 / 0.9607682 | 5,311 / 0.67 / 0.9610046 | 0.9608864 |
| E0076 EMA (matched reference) | 5,649 / 0.65 / 0.9629117 | 5,724 / 0.56 / 0.9633250 | 0.9631183 |
| E0076 raw | 5,480 / 0.53 / 0.9630569 | 5,710 / 0.55 / 0.9626689 | 0.9628629 |
| E0073 EMA (control, incumbent) | 4,312 / 0.62 / 0.9615832 | 4,288 / 0.60 / 0.9624799 | 0.9620315 |
| E0073 raw (registered raw secondary) | 4,208 / 0.57 / 0.9602281 | 4,124 / 0.54 / 0.9618642 | 0.9610461 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **E0079 EMA − E0073 EMA (primary)** | +0.001059 | [−0.000221, 0.002360] | +0.001983 / +0.000135 |
| Primary at E0073's cutoffs (common-cutoff) | +0.000541 | [−0.000720, 0.001836] | +0.001983 / −0.000901 |
| E0079 raw − E0073 raw (registered secondary) | −0.000160 | [−0.001747, 0.001411] | +0.000540 / −0.000860 |
| E0079 EMA − own raw | +0.002204 | [0.000918, 0.003544] | +0.002798 / +0.001610 |
| Raw matched − shuffled | +0.8298 | [0.8218, 0.8377] | +0.8286 / +0.8310 |

Graph-paired, the primary favours the candidate on 37 of 64 graphs and the control on 26 (1 tie); per seed 36 / 18 (seed 7) and 28 / 24 (seed 17). The per-graph median delta is +0.001350 (per seed +0.002500 and 0.0).

**Matched and descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| **E0079 EMA − E0076 EMA, each at its own look and cutoff (batch-16 decision input)** | −0.000028 | [−0.001069, 0.001044] | +0.000655 / −0.000710 | unresolved |
| E0079 EMA at E0076's cutoffs (0.65 / 0.56) − E0076 EMA | −0.001519 | [−0.002670, −0.000326] | −0.000391 / −0.002648 | resolved |
| E0079 raw − E0076 raw, each at its own look and cutoff | −0.001976 | [−0.003371, −0.000528] | −0.002289 / −0.001664 | resolved |
| E0076 EMA − E0073 EMA (recomputed from sealed grids) | +0.001087 | [0.000030, 0.002142] | +0.001328 / +0.000845 | resolved |

Fragility: the primary is 6.0 SE below the margin, outside the registered 1-SE window, so only the always-reported items apply. The per-graph median delta is +0.001350. The threshold-only conventions: leave-one-out +0.0017 and split-half +0.0012 (control re-calibrated), +0.0009 and +0.0006 (control locked).

## Reading

- **Doubling the pool did not help at this budget.** The plan expected −0.0005 to +0.0015 over E0076; the result, −0.00003 with seeds split, sits in that band near zero. At E0076's own cutoffs E0079 is −0.0015 and resolved (seed 17 −0.0026), but those cutoffs are E0076's in-sample optimum, so that contrast favours E0076 by construction: E0079 gives up 0.0015 by not using its own cutoffs (seed 17's is 0.62 against E0076's 0.56). The raw arm is clearly worse than E0076's raw arm: −0.0020, resolved, both seeds negative.
- **Against the incumbent** the gain, +0.0011, equals E0076's (+0.0011) but is unresolved and carried by seed 7; at E0073's cutoffs it is +0.0005 with seed 17 negative.
- **NLL.** The EMA development-NLL minimum over the segment fell 0.82 (seed 7) and 0.60 (seed 17) nats below E0073's, against E0076's 0.69 and 0.80: lower than E0076 on seed 7 (25.395 against 25.523), higher on seed 17 (25.347 against 25.142). The raw minima are 0.44 and 0.60 nats above E0076's. The EMA minima fall 9 and 2 looks before the end, and the EMA NLL is still falling over looks 5,520–5,760 (−0.06 and −0.27 nats per 100,000 updates; E0076 −0.16 and −0.38), while the fixed-cutoff EMA F1 slopes there are slightly negative (−0.00002 to −0.0001 per 10,000 updates; E0076 +0.000003 to +0.00004). Each new graph was presented 360 times. Over the last 12 looks its training loss is 0.43–0.46 nats above the original rows' (29.06 / 29.50 against 28.63 / 29.04) but level with the train-extra-03 rows' (29.14 / 29.55 at 1,800 presentations), after starting 0.7–0.8 nats above them. The gap to the original rows is a row-group difference that train-extra-03 shares, not evidence that the larger pool is under-fitted (batch-16 review).
- **Distances.** The end states lie 3.0% (seed 7) and 4.8% (seed 17) from E0076's end states and 6.8% and 9.9% from E0073's (relative L2, raw and EMA alike): the new data and the fresh stream move the end state about as far from E0076's as halving the rate did (E0077: 3.5% and 4.3%), without a better development optimum.
- **Errors.** Pooled over seeds, E0079 EMA made 589 false proposals against E0073's 620 and missed 1,096 cover links against 1,114 (410 missed because blocked, against 429). At E0073's cutoffs it made 611 false proposals and missed 1,098. The free versus true-prefix gap was 0.004873 against E0073's 0.005208: −0.000335 [−0.000851, 0.000184], unresolved, at different cutoffs (seed 17 0.62 against 0.60); at E0073's cutoffs the gap is 0.005240, +0.000032, unresolved.
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` in the selected EMA and raw states lowered F1 on all 64 graphs for both seeds (by 0.19 to 0.79). These measure co-adaptation, not attribution.
- **Batch 16.** E0079 is batch 16's fourth counted record. Its matched contrast is not positive on both seeds, so the pool does not enter Q16. With rate 0.00025 (E0077) and the tail average (E0078) also out, Q16 is empty, and under item 5 E0080's base B is E0076's lineage.

## Checks

All gates passed for both seeds; `all_gates_passed` is true and `qualifies` is false.

- **Data.** train-extra-04 (base seed 111904, seeds 111,905–118,048) and train-extra-05 (base seed 118048, seeds 118,049–124,192), 6,144 graphs of 64 atoms each, generated by `generate.jl` (byte-identical to E0039's, `d7776277…`) from CausalSets.jl 67c21ae exported with `git archive` (clone left on `main`). Checks 1–4 passed on both: thread invariance, validity, fingerprint disjointness against the pilot training and development graphs, train-extra-01 to -03 and each other (duals included), KS p ≥ 0.43 on all four statistics. Manifests `fcd3e730…` and `8bc58cec…`, sealed and read back before the fit; the coordinator re-hashed both.
- **Loaded state.** File digests, raw hashes at look 4,320, counters, Adam state, RNG and the look-4,320 EMA and raw NLLs (`loaded_state_nll_equals_E0073_look_4320_bitwise`) equal E0073's on both seeds.
- **Stream.** The fresh stream equals an independent regeneration of `randperm(24576)` from `manual_seed(20261216 + seed)`, in preflight (passes 1–2, the adapted full-pool gate on 1,536 trained updates) and post-fit (all 360 passes, each covering every row once, duals exactly on even global passes).
- **Cache prefix, resume, rate, optimizer, frozen tensors, closure and input.** All passed; rows 0–12,287 of the 24,576-row cache equal an independent build of E0076's pool; the lr is 0.0005 on every update; every tensor ends at 1,105,920 Adam steps.
- **Truncation arm and replays.** The splice reproduces E0070's and E0073's sealed curves bitwise; selection restricted to looks 0–4,320 gives E0073's selections; E0073's four selected states re-score to its attempt-02 grids bitwise; E0076's grids were verified against its manifest.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) (SHA-256 `8a9383a0aaaa8adb37a8d51397f7b0d88df98e76e923ca49ea36b7a0355b5c99`) was registered and launched at commit `fb5d14b`. A fresh Claude Sonnet worker at low effort generated and sealed the two data directories, built the sources from E0076's committed sources, ran a non-evidential smoke test (1,536 updates, both declared-case branches forced; sealed and read back), the storage, provenance and preflight gates, and launched the detached `pipeline.py` at 2026-12-16T16:02:04Z.

| Stage | Time |
| --- | ---: |
| Fit (seeds in parallel) | 68,107 s |
| Select and score | 410 s |
| Analyse | 10 s |
| Sum of pipeline stage seconds | 68,528 s |

The fits ran at 0.240 and 0.244 s per update per process (projection 87,961 s at ×1.2; deadline 258,600 s). Peak total RSS was 28.0 GiB (cap 56 GiB; preflight projection 30.2 GiB).

Deviations, all non-evidential:
- CausalSets.jl was exported with `git archive` into `~/.cache/quantumgrav-e0079-julia/` instead of the named worktree path, which does not exist on this host (as the plan prescribes); Julia 1.13.2 (E0039 used 1.13.4 on arm64).
- The runner is built from E0076's committed sources; the fresh stream, the 24,576-row pool, the matched contrast, the three-way loss split and the train-extra-04 subset NLL are new; E0076's stream gate against the continued 20261215 stream and the first-update and rate-ratio gates are dropped as the plan states.
- A smoke-only `E0079_SMOKE_FORCE` switch forced both declared-case analysis branches in the smoke test; it is inactive in the real run (`smoke_non_evidential` false).
- `analysis/` is absent on this host; H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- HEAD at launch was a coordinator commit after the launch commit; the launch commit is recorded as base and launch commit in the manifest.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0079/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `6bc142b17a6807ef6475fc086ebb8a3c7544877dba907bbb2d70cac2129b1dc9`.
- It covers 660 artifacts totalling 277,134,875 bytes, all verified; `verify_seal.py` read-back passed. Sealed 2026-12-17T11:04:13Z.
- Its base and launch commits are both `fb5d14bda83e66adfc88839f5b01d697bd5390b8`.
- Data manifests: `data/train-extra-04/artifact-manifest.json` `fcd3e730e310b950cd7c61ed15e342e91c6b0199df5f81093fa75b5aadbe1856`, `data/train-extra-05/artifact-manifest.json` `8bc58cec7092f876cea56f4b0bc927bd8c36086f162f76502a60c22993164466`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA, look 5,751 (`segment_best_ema.pt`) | `598674d573b897e3d8d4062a2027f2f8e2b62cea13887c4545feb43da3f084e8` |
| Seed 17 EMA, look 5,758 (`segment_best_ema.pt`) | `15688ff40a3eb4d7cfbdfc1099e57b1d796427c5b3e07624e9c29f1babea5122` |
| Seed 7 raw, look 5,606 | `ae4479bc85f8126fbbb426ddf66a4e3facd9c62662ac76b9d73e91c449fc20ba` |
| Seed 17 raw, look 5,311 | `c3fc55d067d1d69623187c748cd6b1110a46f00c0a43f3549b987fe7f9489f49` |
| Seed 7 end state (1,105,920) | `e242d17b30dd623e0137a631faa9b88e785e175df332cbfae3f6565283d04d00` |
| Seed 17 end state (1,105,920) | `36d0a8285e6e67c113fbe45fc8545cd87cac16fbeae25a602f48b902d631186c` |

| Source (`experiments/E0079/`) | SHA-256 |
| --- | --- |
| `e0079_base.py` | `0b308521f4c686c391c2865369e809d9b4edb8d8dc15f1d211adc607852b879e` |
| `build_runner.py` | `c87e38f20732499a4b9511dfa930de051464b9b20eabda05d534e8ead1e1df9e` |
| `run_experiment.py` | `002d039060d44aa3b51b3e76da0cd34f47f7dbdbff31cf0d19aa0aff801ae583` |
| `e0079.py` | `51409294222625035269d0cd493242ae04a6c65f78a58aa96b344dab02e87fcd` |
| `analysis_extra.py` | `672aef529dd73e0feadfb9451ce7e2757be7da8333a231a175640e63c69ecf91` |
| `pipeline.py` | `45be588b9127a75626d7fa27a191c7dea30d9aa3348ea37adde9314462c7a895` |
| `seal.py` | `286b25d24fee2feda2ac9b75134d6409e531a282633b0158c105043cf4fa07c3` |
| `verify_seal.py` | `3f792cea4ba23dd1b211fb4ebc3b042f5f9f549817ac8ec68bd0f0285603a4ab` |
| `generate.jl` | `d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3` |
| `check_data.py` | `977c533d1a8ca89e7caffd702ff2af8c97a72e49741316d156254fa7c5549cad` |
| `verify_data.py` | `b8b2f92b79f3200edf308b83c21e3ac4b3e5d9088f36cfbb183f9859a835511c` |
| `mk_gen_info.py` | `939855aa2d8e361028c43001036f686deec24661f7a155fc6325418830a8a76a` |
| `gen_data.sh` | `397982b0d0afce33e3f6b472aa1e948e6fed6f31f8d2cd17aa0eb8593713f9b0` |
| `run_checks.sh` | `c13447a03f2f4238dba4c2aa7148aca5a272520deb3fc0f713d5b8af0da27492` |
