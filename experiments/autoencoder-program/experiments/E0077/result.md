# E0077 the incumbent lineage continued at 0.00025: E0073's end state resumed for updates 829,441–1,105,920 at Adam 0.00025

**Decision: valid non-improvement; the count rises from three to four.** Resuming E0073's 829,440 end state on the identical stream as E0076 and training 276,480 more updates at Adam 0.00025 (the loaded 0.0005 asserted, then set once before the first step; Intel host) gave mean development free ordered cover-link F1 0.9625946 on the EMA primary arm, against the incumbent E0073 EMA's 0.9620315.

- The paired difference was **+0.000563**, with a 95% interval of [−0.000776, 0.001878]: unresolved, and 6.5 SE below the 0.005 margin.
- Both seeds were positive: +0.000745 for seed 7 and +0.000381 for seed 17.
- One of the three counting criteria holds (both seeds positive); the lower bound is below zero and the gain is about a ninth of the margin, so E0077 is not promoted.
- **Against its matched reference E0076** (same host, start state, stream and budget; only the rate differs), E0077 − E0076 was **−0.000524** [−0.001796, 0.000685], unresolved, both seeds negative (−0.000583 / −0.000464). The registered batch-16 rule is therefore not met: **B16 is E0076's lineage** for E0078, and E0079 runs its 24,576-pool arm.

The declared rule did not trigger: over the 5,761 spliced looks (E0070's sealed 0–2,880, E0073 attempt-02's 2,881–4,320, this record's 4,321–5,760) the earliest EMA development-NLL minima are looks 5,747 (seed 7, 25.473) and 5,711 (seed 17, 25.243), and the raw minima looks 5,440 (25.643) and 5,738 (25.565), all in this record's segment.

The coordinator re-verified the manifest (644 artifacts, 268,027,696 bytes, none bad) and recomputed the primary independently from the sealed grids against E0073 attempt-02's sealed grids (`393a7b11…`, `95872d69…`) at 0.62 / 0.60, with the bootstrap `default_rng(20261202)`, using a scratch copy of `tools/recompute_primary.py` patched for the control's `attempt-02/` path and the spliced curve key `ema_nll_by_look`. It reproduced exactly (+0.000563 [−0.000776, 0.001878], SE 0.000683), found the same selected looks (5,747 and 5,711 of 5,761) and cutoffs, and reproduced the matched contrast against E0076 (−0.000524 [−0.001796, 0.000685]). The replayed E0073 EMA grids equal the archived attempt-02 grids bitwise.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0077 EMA (primary)** | 5,747 / 0.51 / 0.9623284 | 5,711 / 0.55 / 0.9628609 | 0.9625946 |
| E0077 raw | 5,440 / 0.61 / 0.9623051 | 5,738 / 0.56 / 0.9622149 | 0.9622600 |
| E0076 EMA (matched reference) | 5,649 / 0.65 / 0.9629117 | 5,724 / 0.56 / 0.9633250 | 0.9631183 |
| E0076 raw | 5,480 / 0.53 / 0.9630569 | 5,710 / 0.55 / 0.9626689 | 0.9628629 |
| E0073 EMA (control, incumbent) | 4,312 / 0.62 / 0.9615832 | 4,288 / 0.60 / 0.9624799 | 0.9620315 |
| E0073 raw (registered raw secondary) | 4,208 / 0.57 / 0.9602281 | 4,124 / 0.54 / 0.9618642 | 0.9610461 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0073 EMA (primary)** | +0.000563 | [−0.000776, 0.001878] | +0.000745 / +0.000381 |
| Primary at E0073's cutoffs (common-cutoff) | −0.000361 | [−0.001510, 0.000721] | −0.000500 / −0.000222 |
| Raw − E0073 raw (registered) | +0.001214 | [−0.000136, 0.002522] | +0.002077 / +0.000351 |
| EMA − own raw | +0.000335 | [−0.000982, 0.001615] | +0.000023 / +0.000646 |
| Raw matched − shuffled | +0.8312 | [0.8233, 0.8390] | +0.8315 / +0.8310 |

Graph-paired, the primary favours the candidate on 35 of 64 graphs and the control on 28 (1 tie); per seed 35 / 23 (seed 7) and 29 / 25 (seed 17). The per-graph median delta is +0.001296 (per seed +0.000354 and 0.0).

**Matched and descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| **E0077 EMA − E0076 EMA, each at its own look and cutoff (batch-16 decision input)** | −0.000524 | [−0.001796, 0.000685] | −0.000583 / −0.000464 | unresolved |
| E0077 EMA − E0076 EMA at E0076's cutoffs | −0.001033 | [−0.002010, −0.000082] | −0.001433 / −0.000632 | resolved |
| E0077 raw − E0076 raw, each at its own look and cutoff | −0.000603 | [−0.002075, 0.000800] | −0.000752 / −0.000454 | unresolved |
| E0076 EMA − E0073 EMA (recomputed from sealed grids) | +0.001087 | [0.000030, 0.002142] | +0.001328 / +0.000845 | resolved |

Fragility: the primary is 6.5 SE below the margin, outside the registered 1-SE window, so only the always-reported items apply. The per-graph median delta is +0.001296. The threshold-only conventions are mixed: leave-one-out +0.0008 and split-half −0.0003 (control re-calibrated), −0.00004 and −0.0009 (control locked). Jackknife leave-one-graph-out means lie in [+0.00040, +0.00084]; removing the five most favourable graphs leaves −0.00019.

## Reading

- **Halving the rate did not help this segment.** The plan expected −0.0005 to +0.001 over E0076; the result, −0.0005 (unresolved, both seeds negative), sits at the bottom of that band. At E0076's cutoffs the deficit is −0.0010 and resolved, but those cutoffs are E0076's in-sample optimum, so that contrast favours E0076 by construction (E0077 gives up 0.0005 by not using its own cutoffs); it does not show that the 0.00025 states are worse. Against the incumbent the gain is +0.0006 at re-calibrated cutoffs and −0.0004 at E0073's (both unresolved): the cutoff moved down on seed 7 (0.62 to 0.51) and on seed 17 (0.60 to 0.55).
- **NLL.** The EMA development-NLL minimum fell by 0.74 and 0.70 nats against the minimum over looks 0–4,320 (seed 7 / 17); against E0076 it is 0.050 lower on seed 7 and 0.101 higher on seed 17, so the lower rate gave no consistent NLL advantage. The raw minimum is 0.226 lower than E0076's on seed 7 and 0.050 higher on seed 17; the raw iterate at look 5,760 is 0.72 (seed 7) and 0.17 (seed 17) nats lower than E0076's, consistent with less iterate noise at the smaller rate.
- **End-of-budget dynamics.** Over looks 5,520–5,760 the EMA-NLL slopes were −0.20 and −0.25 nats per 100,000 updates (E0076: −0.16 and −0.38), and the EMA minima lie 13 and 49 looks before the end. Fixed-cutoff EMA F1 slopes per 10,000 updates were +0.000002 (0.52 / 0.58) and +0.00005 (0.54 / 0.64) for seed 7 and +0.00009 and +0.00001 for seed 17; raw F1 slopes were all slightly negative. F1 is close to flat in this lineage at either rate.
- **Iterate noise.** EMA − own raw is +0.0003 (unresolved), as for E0076 (+0.0003). The raw secondary, +0.0012 against E0073 raw, is unresolved (E0076's was +0.0018, resolved).
- **Training subset.** At the selected EMA looks, NLL on pool rows 0–63 was 23.00 and 23.46 (E0076 23.43 and 23.89), and on train-extra-03 rows 6,144–6,207 20.51 and 20.97 (E0076 20.88 and 21.29), at about 3,594 and 3,576 presentations per pool graph. Training NLL is lower than E0076's on both seeds while development F1 is not higher, a mild sign that the smaller rate fits the training set more closely without improving rollout.
- **End states.** E0077's end states are 4.3% and 5.4% (relative L2, EMA) from E0073's end states (seed 7 / 17) and 3.5% and 4.3% from E0076's.
- **Gradients.** Pre-clip gradient norms peaked at 2,829 and 3,404; none exceeded 10⁴. The clip at 1,000 acted on 6,263 and 13,164 of 276,480 updates (2.3% and 4.8%; E0076 3.5% and 7.0%). All values were finite.
- **Errors.** Pooled over seeds, E0077 EMA made 674 false proposals against E0076's 591 and E0073's 620, and missed 1,041 cover links against 1,093 and 1,114 (514 missed because blocked, against 428 and 429): its lower cutoffs trade misses for false proposals. At E0073's cutoffs it made 602 false proposals and missed 1,146. The free versus true-prefix gap was 0.006358 against E0073's 0.005208: +0.001150 [0.000599, 0.001766], resolved, but at different cutoffs; at E0073's cutoffs the difference is +0.000335 [−0.000089, 0.000773], unresolved.
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` at the selected EMA and raw states lowered F1 on all 64 graphs for both seeds (by 0.18 to 0.79). These measure co-adaptation, not attribution.
- **Batch 16.** E0077 is batch 16's second counted record. E0077 − E0076 is negative on both seeds, so B16 is E0076's lineage: E0078 averages E0076's last 30 archived EMA states, and E0079 takes the 24,576-pool arm. Rate 0.00025 does not enter Q16.

## Checks

All gates passed for both seeds; `all_gates_passed` is true and `qualifies` is false.

- **Loaded state.** E0073's 829,440 end states were loaded with everything in them; lr 0.0005 was asserted on load and 0.00025 set once before the first step. The look-4,320 EMA and raw NLLs from the loaded state equal E0073's curve values bitwise on both seeds.
- **Rate.** The rate-ratio gate (Adam moments bitwise; first-step update at 0.00025 against half the 0.0005 update, element-wise within 10⁻⁵ relative plus one float32 ulp) passed; the final Adam lr is 0.00025 on both seeds and the in-segment saved states assert it.
- **Stream.** The preflight checked the first two stream passes against the regeneration and E0076's archived trace; the post-fit gate checked all 720 segment passes against both the regeneration and E0076's archived trace and `row_dual_flags`.
- **Resume, full pool and cache.** Resume equality (192 updates against 96 + 96) is bitwise; the adapted full-pool gate (768 updates) and the cache-prefix gate passed.
- **Truncation arm and replays.** Selection restricted to looks 0–4,320 reproduces E0073's selections; E0073's EMA and raw grids and E0076's matched-reference grids replayed on this host equal the archived grids bitwise.
- **Consumed manifests.** All 32 consumed manifest digests equal the runner constants and are recorded (`manifest-digest-check.json`); 17 locked inputs passed provenance.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) (SHA-256 `526d96041827acdfef7e42730c2e671e833780a634616ecbe42be717f8471bd9`) was registered and launched at commit `47d64b6`. A fresh Claude Sonnet worker at low effort built the sources from E0076's committed sources, ran two non-evidential smoke tests (the natural path and a forced own-segment path, so both analyse branches were exercised before launch), the storage, provenance and preflight gates, and launched the detached `pipeline.py` at 2026-12-15T03:31:51Z.

| Stage | Time |
| --- | ---: |
| Parallel fits | 82,253 s |
| Select and score | 290 s |
| Analyse | 10 s |
| Sum of pipeline stage seconds | 82,553 s |

The fits ran at 0.296 and 0.290 s per update per process, against the padded projection of 86,262 s and the 258,600 s deadline. Peak total RSS was 17.5 GiB (cap 56 GiB).

Deviations, all non-evidential:
- The runner is E0076's with the single rate switch `LR_NEW` from E0073 attempt-02's `build_runner.py`; the rate-ratio gate is adapted from E0073 attempt-02 (0.00025 against 0.0005).
- Hard-coded true entries of inherited gate dictionaries were moved to notes fields. The first-update gate was dropped (no schedule).
- E0075's selections and grids are not used (E0076's descriptive comparator); E0075's manifest remains a verified locked input.
- `analysis/` is absent on this host; H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- HEAD at the end of the run was a coordinator commit after the launch commit; both are recorded in `provenance.json`.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0077/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `c07d6cf009e6ad2f5fbad143fc67c2f18e0841fec4d5f6d0e5f1e5512ee31751`.
- It covers 644 artifacts totalling 268,027,696 bytes, all verified; `verify_seal.py` read-back passed. Sealed 2026-12-16T02:27:46Z.
- Its base and launch commits are both `47d64b6a81d00b4b9e3d2c44da2feb5a60116ac5`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 5,747) | `4c27409bb7abc126457dd976542f98cb7e182938f4358c5f3a87661dc14b765d` |
| Seed 17 EMA (look 5,711) | `ecdc393c65f50cbfa7b97067eff66729dc7b20fd501ed8bda4c61fd0b70dd600` |
| Seed 7 raw (look 5,440) | `d5ea2f03fb68ecb4aa63932a0691dbb66848398f26ae1bcafce0b72bce3c5a97` |
| Seed 17 raw (look 5,738) | `c75f9e2b11a1c1643682de5bfcdff9f239cefbf4a8676644aa801fbd0e44282b` |
| Seed 7 resumable end state (1,105,920) | `6cd3022ac83eb1e094e53f0991e10902f6d5a3b77e531d2aa1d06ece265172ed` |
| Seed 17 resumable end state (1,105,920) | `41ae82cbd5a9ad52ba980fffbd397e70be0ddb27240a08bfd7b7cece7b4d5d26` |

Intermediate resumable states at updates 898,560, 967,680 and 1,036,800 and the dense EMA and raw states (120 looks each per seed) are listed in the manifest.

| Source (`experiments/E0077/`) | SHA-256 |
| --- | --- |
| `e0077_base.py` | `fff1a2ee14be840d2ba72c3fb2e7610f8ac4f20fa9c9db690bce68a775a9c337` |
| `build_runner.py` | `8dc1e2187598adc44bcde1d4aff3cf17c16fa757caa60553f929f50632f972c3` |
| `run_experiment.py` | `4a76febdd0e30cb71821d9fc31e406314e9023bc29381d2a74b0ccdffb268948` |
| `e0077.py` | `60d74c534f5fc5c4045bd66b0a9c380837c0ae007aacb908a331eba62378483d` |
| `analysis_extra.py` | `83b87bdadedeab43579a7d1c2cdce2a34570be6ccafce914389a35a4aa9f747b` |
| `pipeline.py` | `00652c5ec4a7100e1757b462c5c4eae694086261fcd5a7f58bf1c06f6eaaca7c` |
| `seal.py` | `6740716d34a9fc5da7b4f8851a9754765847807da0377ffe5c3666774a0757d7` |
| `verify_seal.py` | `be85524fb0fd9583fd15d0305b191c24b062f0a05af0eaf2303e881122eeccdc` |
