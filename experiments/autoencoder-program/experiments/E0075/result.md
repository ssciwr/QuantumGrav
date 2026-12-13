# E0075 linear cool-down on the incumbent: E0073's 760,320 state resumed with the rate decayed from 0.0005 to zero over updates 760,321–829,440

**Decision: valid non-improvement; the count rises from one to two.** Resuming E0073's 760,320 state on E0071's stream and decaying Adam's rate linearly from 0.0005 to zero over the last 69,120 updates (Intel host) gave mean development free ordered cover-link F1 0.9616504 on the EMA primary arm, against the incumbent E0073 EMA's 0.9620315.

- The paired difference was **−0.000381**, with a 95% interval of [−0.001387, 0.000590]: unresolved, 10.7 SE below the margin.
- Both seeds were negative: −0.000170 for seed 7 and −0.000593 for seed 17.
- None of the three counting criteria holds, so E0075 is not promoted.
- E0073 is both the control and the matched reference (same host, same start state, same stream), so the primary is also the Q15 contrast: the cool-down did not carry over from E0072's +0.001116 (rate 0.001, unresolved) to the incumbent's rate 0.0005.
- E0075 is batch 15's fifth counted record. The batch-15 review follows.

The declared rule did not trigger: over the 4,321 spliced looks (E0070's sealed 0–2,880, E0073 attempt-02's 2,881–3,960, this record's 3,961–4,320) the earliest EMA development-NLL minima are looks 4,240 (seed 7, 26.103) and 4,292 (seed 17, 25.957), and the raw minima looks 4,307 (26.105) and 4,280 (25.985), all in this record's segment. The minima over looks 0–3,960 are 26.383 and 26.222 (EMA) and 26.989 and 27.003 (raw).

The coordinator re-verified the manifest (143 artifacts, none bad) and recomputed the primary independently from the sealed grids against E0073 attempt-02's sealed grids (`393a7b11…`, `95872d69…`) at 0.62 / 0.60, with the bootstrap `default_rng(20261202)`. It reproduced exactly (−0.000381 [−0.001387, 0.000590], SE 0.000501). The replayed E0073 EMA grids equal the archived attempt-02 grids bitwise. The coordinator also rebuilt the spliced EMA and raw curves from E0070's and E0073's sealed curve files and this record's own, and found the same four selected looks.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0075 EMA (primary)** | 4,240 / 0.56 / 0.9614135 | 4,292 / 0.58 / 0.9618873 | 0.9616504 |
| E0075 raw | 4,307 / 0.56 / 0.9618161 | 4,280 / 0.60 / 0.9619384 | 0.9618772 |
| E0073 EMA (control, incumbent, matched reference) | 4,312 / 0.62 / 0.9615832 | 4,288 / 0.60 / 0.9624799 | 0.9620315 |
| E0073 raw (registered raw secondary) | 4,208 / 0.57 / 0.9602281 | 4,124 / 0.54 / 0.9618642 | 0.9610461 |
| E0071 EMA (arm64, H0001 host grids) | 3,883 / 0.61 / 0.9608681 | 4,243 / 0.61 / 0.9606333 | 0.9607507 |
| E0071 raw (H0001 host grids) | 4,074 / 0.56 / 0.9585480 | 4,257 / 0.56 / 0.9592964 | 0.9589222 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0073 EMA (primary and Q15 contrast)** | −0.000381 | [−0.001387, 0.000590] | −0.000170 / −0.000593 |
| Primary at E0073's cutoffs (common-cutoff) | −0.000840 | [−0.001771, 0.000090] | −0.000872 / −0.000807 |
| Raw − E0073 raw (registered) | +0.000831 | [−0.000439, 0.002073] | +0.001588 / +0.000074 |
| EMA − own raw | −0.000227 | [−0.001045, 0.000581] | −0.000403 / −0.000051 |
| Raw matched − shuffled | +0.8311 | [0.8232, 0.8391] | +0.8310 / +0.8312 |

Graph-paired, the primary favours the candidate on 34 of 64 graphs and the control on 27 (3 ties); per seed 32 / 22 (seed 7) and 21 / 23 (seed 17).

**Descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| E0075 − E0071, own looks and cutoffs (rate, schedule and host drift together) | +0.000900 | [−0.000763, 0.002542] | +0.000545 / +0.001254 | unresolved |
| E0075 − E0071 at E0071's cutoffs (0.61 / 0.61) | +0.000417 | [−0.001193, 0.002044] | +0.000047 / +0.000788 | unresolved |
| E0075 raw − E0071 raw, own looks and cutoffs | +0.002955 | [0.000972, 0.005027] | +0.003268 / +0.002642 | resolved |
| E0071 − E0073 (recomputed on host grids) | −0.001281 | [−0.002811, 0.000195] | −0.000715 / −0.001847 | unresolved |
| E0072 cool-down − T (rate 0.001, quoted) | +0.001116 | [−0.000184, 0.002416] | | unresolved |
| H0001 T − E0070 (host noise, quoted) | −0.000212 | [−0.000524, 0.000019] | | unresolved |

Fragility does not apply: the primary is 10.7 SE below the margin, outside the registered 1-SE window. The threshold-only conventions are all negative: split-half −0.0001 and leave-one-out −0.0008 (control re-calibrated), −0.0007 and −0.0016 (control locked; the last is resolved). Jackknife leave-one-graph-out means lie in [−0.00051, −0.00023]; removing the three least favourable graphs turns the mean positive (+0.00005).

## Reading

- **The cool-down did not help at the incumbent's rate.** The plan expected 0 to +0.001 over E0073; the result, −0.0004 (unresolved, both seeds negative), sits just below that band. E0072's cool-down from rate 0.001 gained +0.0011 over its constant-rate tail; from 0.0005, where the raw iterate is already much less noisy, the schedule leaves F1 unchanged within noise. Together with E0072 this is consistent with a cool-down's benefit shrinking with the rate it starts from: the graph-paired difference of the two cool-down effects, (E0075 − E0073) − (E0072 − T), is −0.001497 [−0.002989, −0.000028], barely resolved (batch-15 review). The two decays also differ in start state and budget, and this one removes half of E0072's step mass, so the mechanism is not established.
- **NLL fell, F1 did not follow.** Over looks 3,961–4,320 the EMA development NLL averaged 0.13 and 0.11 nats below E0073 (seed 7 / 17; same host, start state and stream), and the raw NLL 0.94 and 0.94 below. EMA minima 26.10 and 25.96 (E0073 26.22 and 25.95); raw minima 26.10 and 25.98 (E0073 26.95 and 26.84). So the cool-down mainly removed the raw iterate's noise: the raw arm reached the EMA arm's NLL and F1. The lower development NLL did not turn into higher free F1.
- **Iterate noise.** EMA − own raw is −0.0002 (unresolved), against +0.0010 for E0073 and +0.0004 for E0072's cool-down: at the end of a decay to zero the EMA no longer averages out noise. The raw secondary, +0.0008 against E0073 raw, is unresolved; E0075 raw (0.9618772) is still below the incumbent EMA.
- **Training subset.** At the selected EMA looks, NLL on pool rows 0–63 was 23.79 and 24.31 (E0073 24.13 and 24.78), and on train-extra-03 rows 6,144–6,207 21.07 and 21.61 (E0073 21.42 and 21.76), at matching exposures (2,840 and 2,866 presentations per pool graph against 2,876 and 2,864). Training and development NLL fell together, so there is no sign of over-fitting.
- **End-of-budget dynamics.** Over looks 4,080–4,320 the EMA-NLL slopes were −0.52 and −0.40 nats per 100,000 updates (E0073 −0.33 and −0.31) and the raw slopes −3.06 and −3.20 (E0073 −0.53 and −0.63), the decay's signature. The EMA minima lie 80 and 28 looks before the end. Fixed-cutoff EMA F1 slopes per 10,000 updates were +0.00005 (0.52 / 0.58) and −0.00001 (0.54 / 0.64) for seed 7, and −0.00002 and +0.00013 for seed 17. Last-look EMA F1 was 0.9608 / 0.9607 (seed 7) and 0.9620 / 0.9615 (seed 17) at those cutoffs.
- **End states.** E0075's end states are 1.07% and 1.22% (relative L2, EMA) from E0073's end states (seed 7 / 17): the cool-down moved the model very little.
- **Gradients.** Pre-clip gradient norms peaked at 2,029 and 2,335; none exceeded 10⁴. The clip at 1,000 acted on 535 and 1,213 of 69,120 updates (0.8% and 1.8%). All values were finite.
- **Errors.** Pooled over seeds, E0075 EMA made 659 false proposals against E0073's 620 and missed 1,096 cover links against 1,114 (474 missed because blocked, against 429): at its lower cutoffs it trades misses for false proposals. At E0073's cutoffs it made 614 false proposals and missed 1,157. The free versus true-prefix gap was 0.005739 against E0073's 0.005208; the paired difference, +0.000531 [0.000123, 0.000997], is resolved, but at E0073's cutoffs it is +0.000202 [−0.000225, 0.000682], unresolved, so most of it comes from the cutoff and not the state.
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` at the selected EMA and raw states lowered F1 on all 64 graphs for both seeds (by 0.17 to 0.79). These measure co-adaptation, not attribution.
- **Batch 15.** Batch 15 is complete: E0071 (non-improvement), E0072 (non-improvement), E0073 (promoted), E0074 (resolved regression) and E0075 (non-improvement), with H0001 outside the count. The batch-15 review follows this record.

## Checks

All gates passed for both seeds; `all_gates_passed` is true and `qualifies` is false.

- **Loaded state.** E0073's 760,320 states hash to the plan digests (`ad08bc37…`, `f234c3d1…`); Adam state, lr 0.0005 (asserted at load, never set), global RNG, stream generator, permutation, position and pass counter restored. The look-3,960 EMA and raw NLLs from the loaded state equal E0073's curve values bitwise on both seeds (descriptive, as registered; same host).
- **Schedule.** The per-update lr log equals 0.0005 × (829,441 − u) / 69,120 on all 69,120 updates, one parameter group, zero weight decay; the final Adam lr equals the schedule at the last update. The first-update gate passed.
- **Stream.** The stream gate regenerated all 180 segment passes in the preflight and the fit checked all 180 again.
- **Resume.** Resume equality with the schedule active is bitwise, with the global RNG gated.
- **Truncation arm.** The spliced looks 0–3,960 equal E0070's and E0073's sealed curves (curve-file digests recorded in `summary.json`).
- **Control replay.** E0073's EMA and raw grids replayed on this host equal its archived attempt-02 grids bitwise; the control checkpoints equal the plan digests.
- **Consumed manifests.** All 32 consumed manifest digests equal the runner constants and are recorded (`manifest-digest-check.json`).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) (SHA-256 `b5dbec362d0a466d78b5fcdf91b28da0c023d6b311fc6aedfeae1aa8b7889541`) was registered and launched at commit `449fc04`. A fresh Claude Sonnet worker at low effort built the sources from E0073 attempt-02's committed files and E0074's pipeline, seal and base layout, ran the smoke test (non-evidential, which exercised the declared case as intended), the storage, provenance and preflight gates, and launched the detached `pipeline.py` at 2026-12-13T12:02:56Z.

| Stage | Time |
| --- | ---: |
| Parallel fits | 19,391 s |
| Select and score | 250 s |
| Analyse | 5 s |
| Sum of pipeline stage seconds | 19,646 s |

The fits ran at 0.269 and 0.276 s per update per process; the padded projection was 24,261 s against the 258,600 s deadline. Peak total RSS was 17.5 GiB (projection 18.1 GiB; cap 56 GiB).

Deviations, all non-evidential:
- The sources sit directly in `experiments/E0075/`. The runner is E0073 attempt-02's with the constant-rate switch replaced by the per-update schedule hook `LR_SCHED` (`build_runner.py`).
- The first provenance run aborted on a wrong file name for E0073's second-cutoff F1 curves (they are keys of `free_f1_curve.json`). It was fixed in `e0075.py` before any gate or fit; the partial snapshot `launch-source-digests-2ff67240e047.txt` remains as superseded (`repair-log.json`).
- The optimizer gate is reduced to the properties that apply to a resumed trained state; E0073's rate-ratio gate is replaced by the first-update gate, and its inherited full-pool gate (an E0070-end-state check) is not run because the plan does not list it.
- The stream gate regenerated all 180 passes in the preflight (the plan requires the first pass).
- No intermediate resumable snapshots were written (end state only).
- `analysis/` is absent on this host; H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- HEAD at the end of the run was a coordinator commit after the launch commit (STATE.md only); both are recorded in `provenance.json`.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0075/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `27fc53d19aa61ea867fa6a8fc2e24de090d7212c176d735daa67060d9a61b435`.
- It covers 143 artifacts totalling 64,400,465 bytes, all verified; `verify_seal.py` read-back passed. Sealed 2026-12-13T17:30:22Z.
- Its base and launch commits are both `449fc048cb0f2627c29437445ed2c4ff1c9b0dca`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 4,240) | `fe03e12ecb7e0ed0f407bdaec4a2782fc6a75bd4a7a899cc05b277b5715d7485` |
| Seed 17 EMA (look 4,292) | `fe0f3c809466c3bb2e280ac9adcde18fe765317761f4789ae026d7fd9a5336c5` |
| Seed 7 raw (look 4,307) | `ad06f26c40930ed55c4ec5722ac51f3bcb5e99cac72fbe5d0fab7d1491b2fd9b` |
| Seed 17 raw (look 4,280) | `63b2249d5d3fdb8c7aef640907b6bdacbc4f10f2d914938b1c4d6ff530f612cd` |
| Seed 7 resumable end state (829,440) | `e0c7c6fd56b3b1bad14d6c14d4f7a88a3e9bec884e9192f5d84185a1e95cf010` |
| Seed 17 resumable end state (829,440) | `c623862aad507edffa5f17fbdb547d52c97c0f4eb19270acf2cd60e5288f89af` |

| Source (`experiments/E0075/`) | SHA-256 |
| --- | --- |
| `e0075_base.py` | `ec363b10dd6402a1e064e4a288e311649341a7d7626a796aceb4476773031165` |
| `build_runner.py` | `f6fd5e15807f0df2eac480955f3762df2cd169ff9d4d0da3a3f9455a5110fefa` |
| `run_experiment.py` | `de39101a4de90f786bc2e28e73a7eeae6af6600c6ccf13ea9cc31eb043f85abf` |
| `e0075.py` | `9ffc3fc147850dc4515c477a408ba2c9a0a89a97b8f9a52775e60665a9c96b85` |
| `analysis_extra.py` | `e91732d92a0b7c15a93c0ba091e481c61ae7a451a409180eaa4c3265bfcc5f2e` |
| `pipeline.py` | `e7695dc7a86991f75229781d967dcb3ebf8621101c7990665daad92af42e5f1e` |
| `seal.py` | `d067e886b86c54915efead71c851a241e58f44997c7448ba3dfb9011668fad55` |
| `verify_seal.py` | `3ee2b31f97ac2478cf31a0a5a59641d5d0f73b4441c64df79a621a9824530c43` |
