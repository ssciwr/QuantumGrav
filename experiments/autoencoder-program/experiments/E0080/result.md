# E0080 batch 16's closing record: E0076's end state resumed for updates 1,105,921–1,382,400 at Adam 0.0005 on the continuation of its stream

**Decision: valid non-improvement; the count rises from six to seven. This closes batch 16.** E0076's end state, resumed at Adam 0.0005 for a further 276,480 updates on the continued 20261215 stream, selected its EMA states in its own segment (looks 6,929 / 7,156 over all 7,201 spliced looks). It gave mean development free ordered cover-link F1 0.9635859, against the incumbent E0073 EMA's 0.9620315.

- The paired difference was **+0.001554**, with a 95% interval of [0.000101, 0.002975]. This is resolved positive but 4.7 SE below the 0.005 margin.
- Both seeds were positive: +0.001984 for seed 7 and +0.001125 for seed 17.
- Two of the three counting criteria hold (both seeds positive, lower bound above zero), and neither seed's EMA minimum lies in looks 0–5,760. The gain is about a third of the margin, so E0080 is not promoted.
- **Against its matched reference E0076 EMA** (the lineage it continues), E0080 − E0076 was **+0.000468** [−0.000687, 0.001596], unresolved, with both seeds positive (+0.000656 / +0.000280). The step over E0076 is unresolved (upper bound +0.0016).
- Neither seed's EMA minimum lies in looks 0–5,760, so the declared case (E0076's state re-scored) does not apply to the EMA arm. For the raw arm it applies on seed 7: that seed's raw minimum over all looks is E0076's look 5,480.

The coordinator re-verified the manifest (641 artifacts, 267,757,468 bytes, none bad; `verify_seal.py` read-back passed). It recomputed the primary independently from the sealed grids `{7,17}/ema/grid_f1_per_graph_99_thresholds.npy` against E0073 attempt-02's sealed grids (`393a7b11…`, `95872d69…`) at 0.62 / 0.60, with the bootstrap `default_rng(20261202)`. It used a scratch copy of `tools/recompute_primary.py` patched for the control's `attempt-02/` path and the curve key `validation_nll_by_look`.
- The primary reproduced exactly: +0.001554 [0.000101, 0.002975], SE 0.000739, at the same cutoffs (0.59 / 0.47).
- The matched contrast reproduced (+0.000468 [−0.000687, 0.001596]), and so did the contrast against E0079 (+0.000495 [−0.000751, 0.001758]).
- The own-segment curves have their earliest EMA-NLL minima at indices 1,168 and 1,395, which are looks 6,929 and 7,156. The spliced 7,201-look curves in `{7,17}/spliced_curves.json` give the same looks for EMA, with minima 25.353 / 24.503 against 25.523 / 25.142 over looks 0–5,760. For raw they give 5,480 (seed 7, in E0076's looks) and 6,448.
- The replayed E0073 EMA grids equal the archived attempt-02 grids bitwise.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0080 EMA (primary)** | 6,929 / 0.59 / 0.9635673 | 7,156 / 0.47 / 0.9636045 | 0.9635859 |
| E0080 raw (selection over all looks; seed 7 is E0076's state) | 5,480 / 0.53 / 0.9630569 | 6,448 / 0.56 / 0.9623875 | 0.9627222 |
| E0080 raw, own-segment minimum (descriptive) | 6,969 / 0.62 / 0.9620520 | 6,448 / 0.56 / 0.9623875 | 0.9622197 |
| E0076 EMA (matched reference) | 5,649 / 0.65 / 0.9629117 | 5,724 / 0.56 / 0.9633250 | 0.9631183 |
| E0079 EMA | 5,751 / 0.62 / 0.9635663 | 5,758 / 0.62 / 0.9626146 | 0.9630904 |
| E0073 EMA (control, incumbent) | 4,312 / 0.62 / 0.9615832 | 4,288 / 0.60 / 0.9624799 | 0.9620315 |
| E0073 raw (registered raw secondary) | 4,208 / 0.57 / 0.9602281 | 4,124 / 0.54 / 0.9618642 | 0.9610461 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **E0080 EMA − E0073 EMA (primary)** | +0.001554 | [0.000101, 0.002975] | +0.001984 / +0.001125 |
| Primary at E0073's cutoffs (common-cutoff) | +0.001099 | [−0.000288, 0.002419] | +0.001805 / +0.000393 |
| E0080 raw − E0073 raw (registered secondary) | +0.001676 | [0.000163, 0.003153] | +0.002829 / +0.000523 |
| E0080 EMA − own raw (descriptive) | +0.000864 | [−0.000459, 0.002200] | +0.000510 / +0.001217 |
| Raw matched − shuffled | +0.8307 | [0.8224, 0.8388] | +0.8301 / +0.8312 |

Graph-paired, the primary favours the candidate on 40 of 64 graphs and the control on 23, with 1 tie. Per seed the split is 36 / 18 with 10 ties (seed 7) and 42 / 20 with 2 ties (seed 17). The per-graph median delta is +0.002903 (per seed +0.002314 and +0.003095).

**Matched and descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| **E0080 EMA − E0076 EMA, each at its own look and cutoff (matched)** | +0.000468 | [−0.000687, 0.001596] | +0.000656 / +0.000280 | unresolved |
| E0080 EMA at E0076's cutoffs (0.65 / 0.56) − E0076 EMA | +0.000070 | [−0.001016, 0.001183] | +0.000409 / −0.000268 | unresolved |
| E0080 EMA − E0079 EMA, each at its own look and cutoff | +0.000495 | [−0.000751, 0.001758] | +0.000001 / +0.000990 | unresolved |
| E0080 raw − E0076 raw, each at its own look and cutoff | −0.000141 | [−0.001148, 0.000814] | 0 (same state) / −0.000281 | unresolved |
| E0080 own-segment raw − E0076 raw | −0.000643 | [−0.002249, 0.000944] | −0.001005 / −0.000281 | unresolved |
| E0080 own-segment EMA − own-segment raw | +0.001366 | [0.000054, 0.002700] | +0.001515 / +0.001217 | resolved |
| E0076 EMA − E0073 EMA (recomputed from sealed grids) | +0.001087 | [0.000030, 0.002142] | +0.001328 / +0.000845 | resolved |

Fragility: the primary is 4.7 SE below the margin, outside the registered 1-SE window, so only the always-reported items apply.
- Leave-k-out with the most favourable graphs removed gives +0.00135 (k = 1) down to +0.00074 (k = 5).
- With the control re-calibrated, the threshold-only conventions give +0.0012 (leave-one-out) and +0.0013 (split-half). With the control locked they give +0.0003 and +0.0007, both unresolved.

## Reading

- **More budget on E0076's lineage gave a small, unresolved step.** The coordinator expected +0.0005 to +0.0025 over E0073 and −0.0005 to +0.0015 over E0076. The result, +0.0016 and +0.0005, sits inside both bands. Like E0076's (+0.0011), the primary is resolved positive. But the step over E0076 is unresolved, and at E0076's cutoffs, which favour E0076 by construction, it is +0.00007 with the seeds split. Seed 17's cutoff moves from 0.56 to 0.47. At E0073's cutoffs the primary drops to +0.0011 and is unresolved. Part of the gain is therefore re-calibration, which the locked-control threshold conventions (+0.0003 / +0.0007) also show.
- **NLL.** Over the segment, the EMA development-NLL minimum fell 0.17 nats (seed 7) and 0.64 nats (seed 17) below E0076's. E0076's own step over E0073 was 0.69 and 0.80. Seed 7's EMA NLL flattened: its minimum is 271 looks before the end, and the slope over looks 6,960–7,200 is +0.03 nats per 100,000 updates. Seed 17 is still falling (−0.21; minimum 44 looks before the end). The raw NLL rises at the end on both seeds (+0.20 / +0.08), and on seed 7 the raw segment minimum (25.943) lies above E0076's (25.868). The fixed-cutoff EMA F1 slopes over the last 240 looks are small: about +0.00006 per 10,000 updates on seed 7 and −0.00006 on seed 17. At 1.38 M updates the rate-0.0005 lineage's free F1 is flat; seed 7's EMA NLL has flattened, and seed 17's is still falling.
- **Training fit.** On pool rows 0–63 the EMA training NLL at the selected looks is 22.66 / 23.45, against E0076's 23.43 / 23.89. On train-extra-03 rows it is 20.67 / 21.06, against 20.88 / 21.29. Training-subset NLL fell more than development NLL on seed 7 (pool rows 0.77 against 0.17 nats) but less on seed 17 (0.45 against 0.64).
- **Distances.** The end states lie 5.3% (seed 7) and 10.0% (seed 17) from E0076's end states, and 12.4% and 18.4% from E0073's (relative L2, raw and EMA alike).
- **Errors.** Pooled over seeds, E0080 EMA made 664 false proposals against E0073's 620, and missed 1,006 cover links against 1,114 (486 missed because blocked, against 429). The lower cutoffs trade false proposals for recall. At E0073's cutoffs it made 598 false proposals and missed 1,087.
  - The free versus true-prefix gap was 0.005493, against E0073's 0.005208: +0.000285 [−0.000308, 0.000900], unresolved, but at different cutoffs (0.59 / 0.47 against 0.62 / 0.60).
  - At E0073's cutoffs the gap is 0.005013, which is −0.000195 against E0073 and unresolved.
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` in the selected EMA and raw states lowered F1 on all 64 graphs for both seeds, by 0.20 to 0.79. These measure co-adaptation, not attribution.
- **Batch 16.** E0080 is batch 16's fifth record and closes it with no promotion, so the count stands at seven (E0074–E0080). Per the proposal, the batch-16 review of E0076–E0080 runs before any further experiment, and it should recommend stopping and running C0002.

## Checks

All gates passed for both seeds; `all_gates_passed` is true and `qualifies` is false.

- **Loaded state.** The file digests, counters, Adam state, RNG and the look-5,760 EMA and raw NLLs equal E0076's end state on both seeds, including the bitwise look-5,760 NLL equality.
- **Stream.** The continued 20261215 stream equals an independent regeneration. It was checked in preflight (the loaded state against the 2,160-pass regeneration, and passes 2,161–2,162 in the adapted full-pool gate on 768 trained updates) and post-fit (all 720 passes).
- **Cache prefix, resume, rate, optimizer, frozen tensors, closure and input.** All passed. The lr is 0.0005 on every update.
- **Splice and replays.** E0076's sealed spliced curve for looks 0–5,760 was cross-checked against E0076's segment curve and against E0073's and E0070's curves. E0073's four selected states re-score to its attempt-02 grids bitwise. E0076's four selected states were replayed as a gating check.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) (SHA-256 `8ef84ce28d91acce5a48793898c0a964fb582b5040e779e17e1451bec0afbd8b`) was registered and launched at commit `463700c`. A fresh Claude Sonnet worker at low effort then:
- built the sources from E0076's committed sources;
- ran a non-evidential smoke test (768 updates, both declared-case branches forced; sealed and read back);
- ran the storage, provenance and preflight gates;
- launched the detached `pipeline.py` at 2026-12-17T12:06:47Z.

| Stage | Time |
| --- | ---: |
| Fit (seeds in parallel) | 67,680 s |
| Select and score | 310 s |
| Analyse | 10 s |
| Sum of pipeline stage seconds | 68,001 s |

The fits ran at 0.239 and 0.244 s per update per process. The projection was 93,328 s at ×1.2, against a deadline of 258,600 s. Peak total RSS was 17.5 GiB (cap 56 GiB; preflight projection 18.2 GiB).

Deviations, all non-evidential:
- The runner is built from E0076's committed sources, with E0076's end-state start constants and the full-pool gate adapted to them (`build_runner.py`). The two-source splice, the matched replay and contrast against E0076, and the descriptive contrast against E0079 are new.
- The first-update gate is dropped (there is no schedule), and the rate-ratio gate does not apply. Hard-coded True entries of inherited gate dictionaries were moved to notes fields.
- A smoke-only `E0080_SMOKE_FORCE` switch forced both declared-case analysis branches in the smoke test. It is inactive in the real run (`smoke_non_evidential` false).
- `analysis/` is absent on this host. H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- HEAD at launch was a coordinator commit after the launch commit. The launch commit is recorded as both base and launch commit in the manifest.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0080/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `5a28996fd95d6884fbfa7bed86ae61bf91f743b09f796f2f3cf585411098687b`.
- It covers 641 artifacts totalling 267,757,468 bytes, all verified, and the `verify_seal.py` read-back passed. It was sealed at 2026-12-18T07:00:09Z.
- Its base and launch commits are both `463700cd263cf4fdaa10b38a39980960170f13e2`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA, look 6,929 (`segment_best_ema.pt`) | `62af53ad7f2fa9615b64cb088a841cc90a0135030384237a35d223bc895bd72d` |
| Seed 17 EMA, look 7,156 (`segment_best_ema.pt`) | `f207f5ca4d320e001ff331895c46a294f1d659193616990475d5bb72c230a562` |
| Seed 7 raw, own segment, look 6,969 (`segment_best_raw.pt`) | `02f5401fd2b1fcac64e186f3975d1c3a1517c8f6951433c1722b3e9daeecc7d5` |
| Seed 17 raw, look 6,448 (`segment_best_raw.pt`) | `5ca6b3c44a786d95c8fdae765aa94c380874d7a5eeb209f9fd50c8234b31a7a1` |
| Seed 7 end state (1,382,400) | `8d2178ccc6c43baff59517e7e5920cbc1e216e9e936980fcb5851b8d20bd14b9` |
| Seed 17 end state (1,382,400) | `3629a9e97941ca22ae177205be646bdbd723b82fb544b254ef303d1ef23c20a2` |

| Source (`experiments/E0080/`) | SHA-256 |
| --- | --- |
| `e0080_base.py` | `1e76e164dc97f163ff3910afc7296da0eeaa6e22aa4e5556592ea045b399e6f0` |
| `build_runner.py` | `d2155c6024b8fb70a1b6d4e78a5587e074a63b96ac48d9f69f9619358e67c406` |
| `run_experiment.py` | `aa8bec03c716c3d9b6f9c168eb6f2a6959c501ed86d8253ed3da0fb24bebda0a` |
| `e0080.py` | `3bf007ff6783dfacc202b44f45f26546558f9438da4b68c801b83543123e2c97` |
| `analysis_extra.py` | `ead26b802779ac8cdc340383beabdffa2d7df67b62cbeae8ea35ff06f42911de` |
| `pipeline.py` | `a7e08f4dc355556f49811e43077174a514bf0683ee79928f3b8e3b6df137db41` |
| `seal.py` | `1f285ee8fccf22c7a5750f7664b51e3c291578f41fb8aa2216c56c4f2d4104bc` |
| `verify_seal.py` | `1fd4efb90079868c3b6c7862e99c4584b2cf91c362cf73cd2735c15eda252d4c` |
