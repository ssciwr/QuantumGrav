# E0073 the rate-0.0005 continuation: E0070's end state resumed for updates 552,961–829,440 at Adam 0.0005

**Decision: promoted; E0073 EMA becomes the incumbent.** Resuming E0070's end state for updates 552,961–829,440 at constant Adam 0.0005, on E0071's stream (Intel host), changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9565918 (E0066, scored on this host) to 0.9620315.

- The paired gain was **+0.005440**, with a 95% interval of [0.003384, 0.007465]: positive, resolved and above the margin.
- Both seeds were positive: +0.005874 for seed 7 and +0.005005 for seed 17.
- All three counting criteria hold (gain ≥ 0.005, both seeds positive, lower bound > 0), so E0073 is promoted. The count of consecutive valid non-improvements resets from six to zero.
- The promotion is **narrow**: the gain is 0.42 bootstrap SE above the margin, seed 17 clears 0.005 by 0.000005, and the estimate conditional on clearing the margin is +0.0040 (see Fragility). As with E0058 and E0066, it is valid under the registered rule.
- Against its matched reference E0071 (arm64, re-scored on this host by H0001), E0073 − E0071 is +0.001281 [−0.000195, 0.002811], both seeds positive (+0.000715 / +0.001847): unresolved. It includes cross-host drift; H0001's host noise on a 69,120-update tail was −0.000212.

The declared rule did not trigger: over the 4,321 spliced looks the earliest EMA development-NLL minima are looks 4,312 (seed 7) and 4,288 (seed 17), both in this record's segment. The minima over looks 0–2,880 (E0070's sealed curves, 27.767 and 27.329) are above the segment minima (26.217 and 25.946). Raw selections are looks 4,208 and 4,124, also in the segment.

The coordinator re-verified the manifest (151 artifacts, none bad). `tools/recompute_primary.py` reads `attempt-01/` and scores the control from the arm64 archive, so the coordinator recomputed the primary independently from the sealed attempt-02 grids against H0001's host grids (`8c97a26e…`, `1db6966d…`) at 0.61 / 0.59, with the bootstrap `default_rng(20261202)`. It reproduced exactly (+0.005440 [0.003384, 0.007465], SE 0.001057; 46 of 64 graphs favour the candidate). The replayed E0066 EMA grids equal H0001's host grids bitwise. The selections over the spliced 4,321-look curves, the cutoffs, the registered raw secondary, EMA − own raw, the common-cutoff primary and E0073 − E0071 (own cutoffs and at 0.61 / 0.61) reproduce the sealed values.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0073 EMA (primary)** | 4,312 / 0.62 / 0.9615832 | 4,288 / 0.60 / 0.9624799 | 0.9620315 |
| E0073 raw | 4,208 / 0.57 / 0.9602281 | 4,124 / 0.54 / 0.9618642 | 0.9610461 |
| E0071 EMA (arm64, H0001 host grids; matched reference) | 3,883 / 0.61 / 0.9608681 | 4,243 / 0.61 / 0.9606333 | 0.9607507 |
| E0071 raw (H0001 host grids) | 4,074 / 0.56 / 0.9585480 | 4,257 / 0.56 / 0.9592964 | 0.9589222 |
| E0070 EMA (arm64) | 2,851 / 0.52 / 0.9590985 | 2,864 / 0.65 / 0.9593289 | 0.9592137 |
| E0066 EMA (control, locked, host grids) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |
| E0066 raw (locked, host grids) | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0066 EMA (primary)** | +0.005440 | [0.003384, 0.007465] | +0.005874 / +0.005005 |
| Primary at E0066's cutoffs (common-cutoff) | +0.005326 | [0.003226, 0.007404] | +0.005674 / +0.004978 |
| Primary, split-half, control re-calibrated | +0.006364 | [0.004256, 0.008421] | +0.007023 / +0.005706 |
| Primary, split-half, control locked | +0.004853 | [0.002789, 0.006836] | +0.004865 / +0.004841 |
| Primary, leave-one-out, control re-calibrated | +0.005935 | [0.003933, 0.007951] | +0.006416 / +0.005454 |
| Primary, leave-one-out, control locked | +0.004602 | [0.002524, 0.006652] | +0.004584 / +0.004619 |
| Raw − E0066 raw (registered) | +0.008204 | [0.005951, 0.010453] | +0.009057 / +0.007352 |
| EMA − own raw | +0.000985 | [−0.000344, 0.002304] | +0.001355 / +0.000616 |
| Raw matched − shuffled | +0.8295 | [0.8216, 0.8373] | +0.8284 / +0.8305 |

Graph-paired, the primary favours the candidate on 46 of 64 graphs (per seed 46 and 40 of 64).

**Descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| E0073 − E0071 (matched; the rate effect plus host drift), own looks and cutoffs | +0.001281 | [−0.000195, 0.002811] | +0.000715 / +0.001847 | unresolved |
| E0073 − E0071 at E0071's cutoffs (0.61 / 0.61) | +0.000918 | [−0.000574, 0.002492] | +0.000514 / +0.001322 | unresolved |
| E0073 raw − E0071 raw, own looks and cutoffs | +0.002124 | [0.000029, 0.004381] | +0.001680 / +0.002568 | resolved |
| E0073 − E0070, own looks and cutoffs | +0.002818 | [0.001414, 0.004220] | +0.002485 / +0.003151 | resolved |
| E0073 − E0070 at E0070's cutoffs | +0.001702 | [0.000569, 0.002859] | +0.002233 / +0.001171 | resolved |
| E0071 − E0070 (recomputed on host grids) | +0.001537 | [−0.000028, 0.003067] | +0.001770 / +0.001304 | unresolved |
| H0001 T − E0070 (host noise, quoted) | −0.000212 | [−0.000524, 0.000019] | | unresolved |

H0001's host-noise estimate (−0.0002, SE 0.00014) covers a 69,120-update constant-rate tail, a quarter of this segment; drift over 276,480 updates is unmeasured, so E0073 − E0071 (+0.0013, SE 0.00077) does not separate the rate effect from host drift.

**Fragility.** The primary is 0.42 SE above the margin, inside the registered 1-SE window, so the block applies.
- Removing the 1, 2, 3 or 5 most favourable graphs leaves +0.005102, +0.004802, +0.004504 and +0.004059 (below the margin from k = 2; the per-graph median delta is +0.004758); removing the least favourable raises it to +0.005708 … +0.006682. Jackknife leave-one-out means span 0.005102–0.005708.
- The median-unbiased estimate conditional on clearing the margin is **+0.003979** (normal approximation with the bootstrap SE).
- Per seed: seed 7 +0.005874 [0.002963, 0.008568] (46 / 16 / 2), seed 17 +0.005005 [0.001769, 0.008212] (40 / 21 / 3).
- The control-locked threshold conventions give +0.0049 (split-half) and +0.0046 (leave-one-out), below the margin; the re-calibrated ones, which cross-fit both arms symmetrically, give +0.0064 and +0.0059. All are descriptive.

## Reading

- **The continuation at half the rate gained over E0070 (+0.0028, resolved); its edge over E0071 is unresolved and confounded with host drift.** The plan expected −0.001 to +0.002 over E0071 (+0.003 to +0.006 over E0066). E0073 − E0071 is +0.0013 (+0.0009 at E0071's cutoffs), both seeds positive but unresolved and confounded with host drift; against E0066 the gain, +0.0054, sits near the top of the planned band. The plan's qualifying chance was 0.15–0.25.
- **NLL.** The lower rate lowered both EMA and raw development NLL against E0071 over looks 2,881–4,320: EMA by 0.58 and 0.25 nats on average (seed 7 / 17), raw by 1.79 and 1.49. Minima: EMA 26.22 and 25.95 (E0071 26.72 and 25.80), raw 26.95 and 26.84 (E0071 28.07 and 27.27). Seed 17's EMA minimum is 0.14 nats above E0071's, yet its F1 is higher. These differences mix the rate effect with cross-host drift.
- **Training subset.** At the selected looks, NLL on pool rows 0–63 was 24.13 and 24.78 (E0071 24.85 and 25.22) and on train-extra-03 rows 6,144–6,207 21.42 and 21.76 (E0071 22.25 and 22.89). E0073 and E0071 have equal exposure per look (same stream), but their selected looks differ (4,312 / 4,288 against 3,883 / 4,243), so exposure at the selected states is not equal; no over-fitting statement is made.
- **End-of-budget dynamics.** Over looks 4,080–4,320 the EMA-NLL slopes were −0.33 and −0.31 nats per 100,000 updates (E0071 −0.26 and −0.43), and the raw slopes −0.53 and −0.63 (E0071 −0.26 and −0.88). The minima lie 8 and 32 looks before the end (E0071 437 and 77). Fixed-cutoff EMA F1 slopes per 10,000 updates were +0.00003 (0.52 / 0.58) and +0.00007 (0.54 / 0.64) for seed 7 and +0.00002 and +0.00005 for seed 17 (E0071 +0.00009, +0.00012 and +0.00001, +0.00009): F1 is flat at the end while NLL still falls slowly.
- **Iterate noise.** EMA − own raw is +0.0010 (unresolved; E0072 +0.0004, E0071 about +0.0018): at half the rate the raw iterate moved closer to the EMA. The raw secondary, +0.0082 [0.0060, 0.0105], clears the margin on its own mean but does not qualify a record.
- **End states.** E0073's end states are 11.4% and 9.9% (relative L2) from E0071's.
- **Gradients.** Pre-clip gradient norms peaked at 2,735 and 2,883; none exceeded 10⁴. The clip at 1,000 acted on 4,068 and 8,742 of 276,480 updates (1.5% and 3.2%). All values were finite.
- **Errors.** Pooled over seeds, E0073 EMA made 620 false proposals against E0066's 761 and missed 1,114 cover links against 1,222 (429 missed because blocked, against 492). The free versus true-prefix gap was 0.005208 against E0066's 0.005864; the paired difference, −0.000656 [−0.001530, 0.000232], is unresolved, and at E0066's cutoffs it is −0.000341 [−0.001191, 0.000537].
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` at the selected states lowered F1 on all 64 graphs for both seeds (by 0.18 to 0.78). These measure co-adaptation, not attribution.
- **Q15 and E0075.** The plan's Q15 condition for rate 0.0005 holds (E0073 − E0071 positive with both seeds positive), but batch 15's item 5 defines Q15 as the factors that were *not* promoted. Rate 0.0005 was promoted, so under item 5's "otherwise" branch the base B for E0075 becomes the new incumbent E0073, and Q15 is {cool-down} unless E0074 adds the 6,144 lineage. The batch-15 review confirmed this reading; under the alternative reading (rate 0.0005 as a Q15 segment factor) item 5 prescribes the same run.
- **Next.** E0074, the 6,144-graph lineage continued from E0068's end state at 0.001, runs as registered; under the common-basis rule its promotion is now judged against E0073 EMA, with E0073 raw as the raw secondary, and E0071 stays its matched reference.

## Checks

All gates passed for both seeds; `all_gates_passed` and `all_checks_passed` are true and `qualifies` is true.

- **Loaded state.** E0070's end states (`6c76f5ea…`, `a506d69c…`) hash to the plan digests; Adam state, lr 0.001 as loaded, global RNG, stream generator, permutation, position and pass counter restored, then the single group set to 0.0005. The keys the loaded-state gate records as false are the cross-host look-2,880 NLL equalities (EMA differences +1.5 × 10⁻⁵ and −9.5 × 10⁻⁶ nats), descriptive under amendment 1 item 3; none is a gating key.
- **Rate ratio and resume.** The first update at 0.0005 against one at 0.001 from two loads satisfies the registered element-wise bound (largest left-hand side over bound 0.64 and 0.50); Adam moments and step counts are bitwise equal between the two. Resume equality (192 continuous against 96 + save + reload + 96) is bitwise, with the global RNG gated.
- **Stream.** The stream gate regenerated all 720 passes in the preflight and the fit checked all 720 again against E0071's archived trace.
- **Truncation arm.** The spliced looks 0–2,880 equal E0070's sealed curves and raw hashes bitwise, and the restricted selections give EMA looks 2,851 / 2,864 and raw looks 2,848 / 2,792, as registered.
- **Control replay.** E0066's EMA and raw grids replayed on this host equal H0001's host grids bitwise; the control checkpoints equal the plan digests.
- **Consumed manifests.** All 32 consumed manifest digests equal the runner constants and are recorded (`manifest-digest-check.json`).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) was registered at commit `822248d` and re-launched as attempt-02 at commit `53d129d` (SHA-256 `d3adaddda9ca21d175a6e3d31e56a1c62ea839c8bf2054a5db7bc110ffa65a21`). Attempt-01's worker died after its smoke-test preflight and before the real preflight or any launch; nothing was fitted. On 2026-12-11 the user chose a fresh worker under the same plan. A fresh Claude Sonnet worker at low effort copied attempt-01's untracked sources with path and label changes only (their digests are sealed in `attempt01-source-sha256.txt`), redid the storage, provenance, smoke and preflight gates, and launched the detached `pipeline.py`.

| Stage | Time |
| --- | ---: |
| Preflight | 1,018 s |
| Parallel fits | 66,880 s |
| Select and score | 305 s |
| Analyse | 5 s |
| Sum of pipeline stage seconds | 67,190 s |

The fits ran at 0.235 and 0.241 s per update per process; the padded projection was 90,331 s against the 258,600 s deadline. Peak total RSS was 16.8 GiB (projection 18.1 GiB; cap 56 GiB).

Deviations, all non-evidential:
- Attempt-02 replaces attempt-01 (user decision); its source lives under `experiments/E0073/attempt-02/`. Attempt-01's untracked sources in `experiments/E0073/*.py` are kept unchanged and are not committed.
- The run is built on E0072's committed sources; the runner is E0072's with the schedule hook replaced by a single constant-rate switch (`build_runner.py`). Cross-host float equalities are recorded, not asserted.
- `analysis/` is absent on this host; H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- The optimizer gate is reduced to the properties that apply to a resumed trained state. The inherited full-pool gate runs at constant 0.001; the rate-ratio and resume gates exercise 0.0005.
- The stream gate regenerated all 720 passes in the preflight (the plan requires the first pass).
- HEAD at launch was a coordinator commit after the launch commit (STATE.md only); both are recorded in `provenance.json`.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0073/attempt-02/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7`.
- It covers 151 artifacts totalling 216,700,118 bytes, all verified; `verify_seal.py` read-back passed. Sealed 2026-12-12T09:14:00Z.
- Its base and launch commits are both `53d129d99b01f5b2e7c58d88ba1ed43913925619`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 4,312; incumbent) | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323` |
| Seed 17 EMA (look 4,288; incumbent) | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7` |
| Seed 7 raw (look 4,208) | `461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918` |
| Seed 17 raw (look 4,124) | `871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5` |
| Seed 7 EMA, internal selection copy | `ac1d81695cf88ed1ce9212e6a733513d8ad04d973a5fb54feca62874d84d99b7` |
| Seed 17 EMA, internal selection copy | `a704d1c224768c2b6d0ceaea717f54ce63e1ecda547aa29d4a119b0c82423939` |
| Seed 7 resumable state 622,080 | `1c7fbfb5ab25cadfcac425a33216c8acdfe29d4964f7ee9ab51cd562985c5a2e` |
| Seed 17 resumable state 622,080 | `d0bee8449d7a7047cd140ce1eeaa8b547432534d56126d41b639caef4009d979` |
| Seed 7 resumable state 725,760 | `e39c5fba4205a2e8d1adf454b0f66fdf8648cd148983cf8363298520cfb39478` |
| Seed 17 resumable state 725,760 | `3564a395ef445bedaf4ab7d72d01b65edcac6e6ac9432f51395b685b880ae6eb` |
| Seed 7 resumable state 760,320 | `ad08bc37a8eb4a771a81adc03c63f22d70986718ec9387b396c3a769117cfdc3` |
| Seed 17 resumable state 760,320 | `f234c3d1dac6e684c6617307c390c53c960915148177bef287e4aa2a1c31a959` |
| Seed 7 resumable end state (829,440) | `0c2138d1af73a1cea21ff98738f81753cf796b2e135640cfef81d61875ab782a` |
| Seed 17 resumable end state (829,440) | `fef16ae3c1f74731ec151fae7f3dbaef42b9709b1cad4af5af0df0950911891a` |

| Source (`experiments/E0073/attempt-02/`) | SHA-256 |
| --- | --- |
| `e0073_base.py` | `a98729f8a0d7362e20842614ba4c64e6357469dfe35efb77f95b7b26374fc81d` |
| `build_runner.py` | `d7ce887461a5a0fdfd128f0f2cb33038e575423a9ce066de8869cc4102db0c9b` |
| `run_experiment.py` | `2cbc788f2b87a4d6df5d65a4019d7e12d5cae203f1c2e5c1dcc454721ae5d3dc` |
| `e0073.py` | `5394c543a982245416bfb0717e635ca811b5f2676e3b8b770193a1bccdf0194e` |
| `analysis_extra.py` | `5ed5f1847a4f11746fbfc7530a5ae8a5b5eb04d113aa31c2d8a49eef59bd7d56` |
| `pipeline.py` | `93d3776d2337aa9d6991636d15b4721cf9c07df7b60cda61cfc3fd0313bdcf80` |
| `seal.py` | `e354cfbdd83b7fc6f675851691d2c95db2c89cc99b9ffc87b69b085b69841c32` |
| `verify_seal.py` | `83b48fee48367cd842f80dde02fefbc4210b1eccdec1e9acb9d6ab08be97f34a` |
