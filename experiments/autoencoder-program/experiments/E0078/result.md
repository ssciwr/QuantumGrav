# E0078 tail weight average (scoring only): the uniform average of E0076's last 30 archived EMA states

**Decision: valid non-improvement; the count rises from four to five.** The uniform float64 average, cast to float32, of E0076's 30 EMA states archived at looks 5,412, 5,424, …, 5,760 (the last 69,120 updates of B16, which is E0076's lineage) gave mean development free ordered cover-link F1 0.9629997, against the incumbent E0073 EMA's 0.9620315. No training ran.

- The paired difference was **+0.000968**, with a 95% interval of [−0.000178, 0.002100]: unresolved, and 6.9 SE below the 0.005 margin.
- Both seeds were positive: +0.001506 for seed 7 and +0.000430 for seed 17.
- One of the three counting criteria holds (both seeds positive); the lower bound is below zero and the gain is about a fifth of the margin, so E0078 is not promoted.
- **Against its matched reference E0076 EMA** (the NLL-selected state of the same lineage), E0078 − E0076 was **−0.000119** [−0.000984, 0.000679], unresolved, seeds split (+0.000178 / −0.000415). The registered batch-16 rule (positive mean with both seeds positive) is not met: **the tail average does not enter Q16** for E0080.

The coordinator re-verified the manifest (111 artifacts, 7,818,922 bytes, none bad; `verify_seal.py` read-back passed) and recomputed the primary independently from the sealed grids `{7,17}/tail_average/grid_f1_per_graph_99_thresholds.npy` against E0073 attempt-02's sealed grids (`393a7b11…`, `95872d69…`) at 0.62 / 0.60, with the bootstrap `default_rng(20261202)`, using a scratch copy of `tools/recompute_primary.py` patched for the candidate's `tail_average/` path and the control's `attempt-02/` path. It reproduced exactly (+0.000968 [−0.000178, 0.002100], SE 0.000581), found the same cutoffs (0.63 / 0.51), and reproduced the matched contrast against E0076 (−0.000119 [−0.000984, 0.000679]) and the contrast against E0077 (+0.000405 [−0.000680, 0.001541]). The replayed E0073 EMA grids equal the archived attempt-02 grids bitwise.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0078 tail average (primary)** | avg 5,412–5,760 / 0.63 / 0.9630896 | avg 5,412–5,760 / 0.51 / 0.9629098 | 0.9629997 |
| E0076 EMA (matched reference) | 5,649 / 0.65 / 0.9629117 | 5,724 / 0.56 / 0.9633250 | 0.9631183 |
| E0076 raw | 5,480 / 0.53 / 0.9630569 | 5,710 / 0.55 / 0.9626689 | 0.9628629 |
| E0077 EMA | 5,747 / 0.51 / 0.9623284 | 5,711 / 0.55 / 0.9628609 | 0.9625946 |
| E0073 EMA (control, incumbent) | 4,312 / 0.62 / 0.9615832 | 4,288 / 0.60 / 0.9624799 | 0.9620315 |
| E0073 raw (registered raw secondary) | 4,208 / 0.57 / 0.9602281 | 4,124 / 0.54 / 0.9618642 | 0.9610461 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **Tail average − E0073 EMA (primary)** | +0.000968 | [−0.000178, 0.002100] | +0.001506 / +0.000430 |
| Primary at E0073's cutoffs (common-cutoff) | +0.000701 | [−0.000288, 0.001708] | +0.001163 / +0.000240 |
| Tail average − E0073 raw, each at its own cutoff | +0.001954 | [0.000537, 0.003320] | +0.002862 / +0.001046 |
| Matched − shuffled (averaged state) | +0.8317 | [0.8236, 0.8397] | +0.8322 / +0.8312 |

Graph-paired, the primary favours the candidate on 41 of 64 graphs and the control on 20 (3 ties); per seed 28 / 14 (seed 7) and 36 / 22 (seed 17). The per-graph median delta is +0.001431 (per seed 0.0 and +0.000208).

**Matched and descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| **Tail average − E0076 EMA, each at its own cutoff (batch-16 decision input)** | −0.000119 | [−0.000984, 0.000679] | +0.000178 / −0.000415 | unresolved |
| Tail average − E0076 EMA at E0076's cutoffs (0.65 / 0.56) | −0.000738 | [−0.001421, −0.000085] | −0.000752 / −0.000723 | resolved |
| Tail average − E0076 raw, each at its own cutoff | +0.000137 | [−0.001160, 0.001458] | +0.000033 / +0.000241 | unresolved |
| Tail average − E0077 EMA, each at its own cutoff | +0.000405 | [−0.000680, 0.001541] | +0.000761 / +0.000049 | unresolved |
| E0076 EMA − E0073 EMA (recomputed from sealed grids) | +0.001087 | [0.000030, 0.002142] | +0.001328 / +0.000845 | resolved |

Fragility: the primary is 6.9 SE below the margin, outside the registered 1-SE window, so only the always-reported items apply. The per-graph median delta is +0.001431. The threshold-only conventions: leave-one-out +0.0005 and split-half +0.0011 (control re-calibrated), −0.0004 and +0.0005 (control locked), all unresolved.

## Reading

- **Averaging did not beat NLL selection.** The plan expected 0 to +0.001 over E0076 EMA; the result, −0.0001 (unresolved, seeds split), is just below that band. At E0076's own cutoffs the average is −0.0007 and resolved, but those cutoffs are E0076's in-sample optimum, so that contrast favours E0076 by construction: the average gives up 0.0006 by not using its own cutoffs (0.63 and 0.51 against E0076's 0.65 and 0.56). The tail average sits between E0077 (+0.0004 above it) and E0076 (−0.0001 below it).
- **Against the incumbent** the gain, +0.0010, is about E0076's (+0.0011) but unresolved; at E0073's cutoffs it is +0.0007 (unresolved). Against E0073 raw the average is +0.0020 and resolved (E0076's raw secondary, raw against raw, was +0.0018 and resolved).
- **NLL.** The averaged state's EMA-style development NLL is 25.671 (seed 7) and 25.283 (seed 17): 0.073 and 0.072 nats below the mean of E0076's EMA curve over the 30 averaged looks, but 0.148 and 0.141 above E0076's selected looks (5,649, 5,724) and 0.077 and 0.141 above the curve minimum over the 30 averaged looks, so it does not beat the best input state (`average_below_every_input_look` false on both seeds). Averaging smooths the tail but does not reach the selected state's NLL.
- **Distances.** The average is 0.33% (seed 7) and 0.85% (seed 17) from E0076's selected EMA state and 0.79% and 1.07% from its look-5,760 EMA state (relative L2); the 30 inputs lie on average 0.45% and 0.59% from their average (0.14–0.82% and 0.19–1.08%). The tail of the EMA trajectory is narrow, so averaging moves the state little.
- **Errors.** Pooled over seeds, the tail average made 635 false proposals against E0076's 591 and E0073's 620, and missed 1,058 cover links against 1,093 and 1,114 (459 missed because blocked, against 428 and 429): seed 17's lower cutoff trades misses for false proposals. At E0073's cutoffs it made 596 false proposals and missed 1,106. The free versus true-prefix gap was 0.005466 against E0076's 0.005076: +0.000389 [0.000016, 0.000775], resolved, but at different cutoffs; at E0073's cutoffs the gap is 0.005372 against E0073's 0.005208, +0.000164, unresolved.
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` in the averaged state lowered F1 on all 64 graphs for both seeds (by 0.19 to 0.77). These measure co-adaptation, not attribution.
- **Batch 16.** E0078 is batch 16's third counted record. Its matched contrast is not positive on both seeds, so the tail average is not in Q16. With rate 0.00025 also out (E0077), Q16 can contain at most the 24,576 pool (E0079).

## Checks

All gates passed for both seeds; `all_gates_passed` is true and `qualifies` is false.

- **Inputs.** The 30 EMA files per seed (looks 5,412–5,760, step 12, in order) match E0076's manifest entries and dense index (epoch and arm); the 9 frozen tensors are equal in all 30 states and to E0019's; 31 trainable tensors differ across states.
- **Averaging identity.** Averaging a single state reproduces it bitwise; averaging two identical states reproduces it bitwise.
- **NLL consistency (added gate).** `C.validation` on E0076's archived EMA states equals E0076's sealed EMA curve bitwise at every averaged look, so the averaged state's NLL is evaluated exactly as the curve computes it.
- **Replays.** E0073's EMA and raw grids and E0076's matched-reference grids replayed on this host equal the archived grids bitwise; E0077's sealed grids were verified against its manifest.
- **Consumed manifests.** The 32-row manifest-digest check equals E0077's record; 14 locked inputs passed provenance (plan digest, launch commit an ancestor of HEAD).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) (SHA-256 `83cb918ac81440d7f35db0e44527f2fb53fa0f9e6dd4523413fc03923e7f7a73`) was registered and launched at commit `34ca614`. A fresh Claude Sonnet worker at low effort built the sources from E0077's committed sources, ran a non-evidential smoke test (a two-state average of looks 5,748 and 5,760; preflight and the full pipeline sealed and read back), the storage, provenance and preflight gates, and launched the detached `pipeline.py` at 2026-12-16T05:51:42Z.

| Stage | Time |
| --- | ---: |
| Average and score (seeds in parallel) | 245 s |
| Analyse | 5 s |
| Sum of pipeline stage seconds | 250 s |

Peak total RSS was 10.3 GiB (cap 56 GiB; preflight projection 12.3 GiB).

Deviations, all non-evidential:
- The runner is built from E0077's committed sources; the fit, stream, resume, rate-ratio, truncation and dense-archive parts are dropped, and the relabelled runner still defines the unused fit functions.
- The NLL-consistency preflight gate was added to implement the plan's "EMA-style evaluation exactly as the curve computes it".
- The inherited training-subset NLL and end-of-budget dynamics blocks are dropped (no training); the development NLL, distances, contrasts and decision flag are new.
- `analysis/` is absent on this host; H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- HEAD at launch was a coordinator commit after the launch commit; the launch commit is recorded as base and launch commit in the manifest.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0078/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `a71d1a17cb7f11499565bae3270148b939821cdbec423cb2aa440f827baf6314`.
- It covers 111 artifacts totalling 7,818,922 bytes, all verified; `verify_seal.py` read-back passed. Sealed 2026-12-16T05:55:52Z.
- Its base and launch commits are both `34ca614c013fdb79e1e4cc4109209f4b774c039b`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 tail average (looks 5,412–5,760) | `38226423db9470da803293d8b966386ab8f8d74c20ab8c3a402b51018534ecdd` |
| Seed 17 tail average (looks 5,412–5,760) | `760efa0bbba60c296415adf67585c538a585d81d7d4f5532fc7c2631e75c29fe` |

| Source (`experiments/E0078/`) | SHA-256 |
| --- | --- |
| `e0078_base.py` | `58288cb6823430951877c7c86ed25ab124ab39ec2a4999f62aa9ca2579e0e604` |
| `build_runner.py` | `2cdbc44e06343a1b4f3c46c83325725fa2d12b19cda36b5c15870f110c587865` |
| `run_experiment.py` | `300cffa10aa2f031e61db7a463a09cc45aa0adfddb164f368756f2379a7110ea` |
| `e0078.py` | `f730b134d8f010b81a2cefe1500adc79121b5689e715a2487b978e0db36859fa` |
| `analysis_extra.py` | `b3cc9a9ffd678a83896503fdd87854804b7c053a0bdd6957dc4c3273b857cd9c` |
| `pipeline.py` | `eda6eac7da3afdcbda3350a2417bce7a4adf60a7055b2bb8886ea2830302e345` |
| `seal.py` | `250019fad4859551afc397cdbb994def03e5325d9d640c9bf6795fcb5e69f86d` |
| `verify_seal.py` | `54e594f7f23f9e7d1d57a968307ed99bf72adaab71bed428794979e93c2aeab0` |
