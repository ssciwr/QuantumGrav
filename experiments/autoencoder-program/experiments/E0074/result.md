# E0074 the 6,144-graph lineage continued: E0068's end state resumed for updates 552,961–829,440 at Adam 0.001

**Decision: valid non-improvement; the count rises from zero to one.** Resuming E0068's end state for updates 552,961–829,440 at constant Adam 0.001, on the continuation of its own 6,144-graph stream (Intel host), gave mean development free ordered cover-link F1 0.9598894 on the EMA primary arm, against the incumbent E0073 EMA's 0.9620315.

- The paired difference was **−0.002142**, with a 95% interval of [−0.004303, −0.000017]: negative and resolved by a narrow edge (upper bound −0.000017), 6.6 SE below the margin.
- Both seeds were negative: −0.002599 for seed 7 and −0.001685 for seed 17.
- None of the three counting criteria holds, so E0074 is not promoted.
- Against its matched reference E0071 (arm64, H0001 host grids), E0074 − E0071 is −0.000861 [−0.002967, 0.001172], seeds split (−0.001884 / +0.000162): unresolved. It includes a batch-stream redraw and cross-host drift; H0001's host noise on a 69,120-update tail was −0.000212.
- **Q15.** The mean of E0074 − E0071 is negative and the seeds split, so the 6,144 lineage does **not** enter Q15. With E0073 promoted (base B = E0073) and rate 0.0005 promoted, Q15 = {cool-down}, and E0075 is the linear cool-down on E0073's 760,320 state (batch 15, item 5).

The declared rule did not trigger for the EMA arm: over the 4,321 spliced looks (E0068's sealed 0–2,880 and this record's 2,881–4,320) the earliest EMA development-NLL minima are looks 4,223 (seed 7, 28.570) and 4,246 (seed 17, 27.434), both in this record's segment; E0068's own minima over looks 0–2,880 are 29.011 (look 2,777) and 28.001 (look 2,842). For the raw arm, seed 7's minimum lies in E0068's looks (look 2,749, 30.044), so its raw candidate is E0068's selected raw state (`109433cd…`), re-scored on this host; seed 17's raw minimum is look 3,323 in the segment.

The coordinator re-verified the manifest (168 artifacts, none bad) and recomputed the primary independently from the sealed grids against E0073 attempt-02's sealed grids (`393a7b11…`, `95872d69…`) at 0.62 / 0.60, with the bootstrap `default_rng(20261202)`. It reproduced exactly (−0.002142 [−0.004303, −0.000017], SE 0.001083). The replayed E0073 EMA grids equal the archived attempt-02 grids bitwise. The selections over the spliced curves (whose looks 0–2,880 come from E0068's sealed curves, digests `640466bd…` and `02a55448…`, re-checked), the cutoffs and E0074 − E0071 against H0001's host grids at 0.61 / 0.61 also reproduce.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0074 EMA (primary)** | 4,223 / 0.58 / 0.9589839 | 4,246 / 0.64 / 0.9607949 | 0.9598894 |
| E0074 raw | 2,749 (E0068) / 0.57 / 0.9559220 | 3,323 / 0.56 / 0.9575401 | 0.9567310 |
| E0073 EMA (control, incumbent) | 4,312 / 0.62 / 0.9615832 | 4,288 / 0.60 / 0.9624799 | 0.9620315 |
| E0073 raw (registered raw secondary) | 4,208 / 0.57 / 0.9602281 | 4,124 / 0.54 / 0.9618642 | 0.9610461 |
| E0071 EMA (arm64, H0001 host grids; matched reference) | 3,883 / 0.61 / 0.9608681 | 4,243 / 0.61 / 0.9606333 | 0.9607507 |
| E0071 raw (H0001 host grids) | 4,074 / 0.56 / 0.9585480 | 4,257 / 0.56 / 0.9592964 | 0.9589222 |
| E0068 EMA (host re-scoring) | 2,777 / 0.65 / 0.9585363 | 2,842 / 0.63 / 0.9597414 | 0.9591388 |
| E0068 raw (host re-scoring) | 2,749 / 0.57 / 0.9559220 | 2,789 / 0.52 / 0.9583793 | 0.9571507 |
| E0066 EMA (previous incumbent, H0001 host grids) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0073 EMA (primary)** | −0.002142 | [−0.004303, −0.000017] | −0.002599 / −0.001685 |
| Primary at E0073's cutoffs (common-cutoff) | −0.002587 | [−0.004503, −0.000683] | −0.003081 / −0.002092 |
| Raw − E0073 raw (registered) | −0.004315 | [−0.006380, −0.002204] | −0.004306 / −0.004324 |
| EMA − own raw | +0.003158 | [0.001579, 0.004662] | +0.003062 / +0.003255 |
| Raw matched − shuffled | +0.8247 | [0.8162, 0.8330] | +0.8236 / +0.8257 |

Graph-paired, the primary favours the candidate on 27 of 64 graphs (per seed 28 and 27 of 64; seed 17 has two ties).

**Descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| E0074 − E0071 (matched; the lineage and pool effect plus stream redraw and host drift), own looks and cutoffs | −0.000861 | [−0.002967, 0.001172] | −0.001884 / +0.000162 | unresolved |
| E0074 − E0071 at E0071's cutoffs (0.61 / 0.61) | −0.001205 | [−0.003150, 0.000709] | −0.002038 / −0.000372 | unresolved |
| E0074 raw − E0071 raw, own looks and cutoffs | −0.002191 | [−0.004146, −0.000146] | −0.002626 / −0.001756 | resolved |
| E0074 − E0068, own looks and cutoffs (E0068 host re-scoring) | +0.000751 | [−0.000982, 0.002474] | +0.000448 / +0.001054 | unresolved |
| E0074 − E0068 at E0068's cutoffs | +0.000391 | [−0.001170, 0.001933] | −0.000254 / +0.001037 | unresolved |
| E0074 − E0066, own cutoffs against 0.61 / 0.59 | +0.003298 | [0.001557, 0.005022] | +0.003275 / +0.003320 | resolved |
| E0074 − E0066 at 0.61 / 0.59 | +0.002969 | [0.001258, 0.004685] | +0.003122 / +0.002815 | resolved |
| E0071 − E0073 (recomputed on host grids) | −0.001281 | [−0.002811, 0.000195] | −0.000715 / −0.001847 | unresolved |
| H0001 T − E0070 (host noise, quoted) | −0.000212 | [−0.000524, 0.000019] | | unresolved |

The E0074 − E0066 rows are in the old common basis only to place the record; E0074 would not have qualified against E0066 either (+0.0033, below the margin).

Fragility does not apply: the primary is 6.6 SE below the margin, outside the registered 1-SE window. The threshold-only conventions agree in sign: split-half −0.0023 and leave-one-out −0.0023 (control re-calibrated), −0.0029 and −0.0031 (control locked).

## Reading

- **The 6,144 lineage gained no resolved F1 from a third segment (E0074 − E0068 +0.0008 [−0.0010, +0.0025]).** The plan expected −0.002 to +0.001 against E0071; the result, −0.0009 (unresolved, seeds split), sits inside that band. Against its own previous state, E0068, the continuation added +0.0008 (unresolved), whereas the 12,288 lineage's continuation added +0.0015 (E0071 − E0070, unresolved) at the same rate. Against the incumbent the record is resolved negative.
- **NLL.** E0074's development NLL is well above both 12,288-lineage continuations over looks 2,881–4,320: EMA by 1.64 and 1.05 nats on average against E0071 (seed 7 / 17; mixed with host drift) and by 2.22 and 1.30 against E0073 (same host; start state, pool, stream and rate differ). EMA minima 28.57 and 27.43 (E0073 26.22 and 25.95; E0071 26.72 and 25.80); raw minima 30.04 (E0068's look 2,749) and 28.93 (E0073 26.95 and 26.84).
- **Training subset.** At the selected EMA looks, NLL on pool rows 0–63 was 23.93 and 24.94 (E0073 24.13 and 24.78), while on train-extra-03 rows 6,144–6,207, which this lineage never trains on, it was 23.64 and 24.29 (E0073 21.42 and 21.76, where those rows are in the pool). The exposures differ: each 6,144-pool graph was presented 4,223 and 4,246 times against 2,876 and 2,864 for E0073's pool rows 0–6,143. So the larger subset-to-development gap is not called over-fitting; it is consistent with more presentations per graph on a smaller pool.
- **End-of-budget dynamics.** Over looks 4,080–4,320 the EMA-NLL slopes were −0.21 and −0.30 nats per 100,000 updates (E0073 −0.33 and −0.31; E0071 −0.26 and −0.43). The raw slope was −0.64 for seed 7 but **+0.69** for seed 17, whose raw NLL rose at the end. The EMA minima lie 97 and 74 looks before the end. Fixed-cutoff EMA F1 slopes per 10,000 updates were −0.00003 (0.52 / 0.58) and +0.00004 (0.54 / 0.64) for seed 7, and +0.00007 and +0.00009 for seed 17. Last-look EMA F1 was 0.9584 / 0.9590 (seed 7) and 0.9601 / 0.9609 (seed 17) at those cutoffs.
- **Iterate noise.** EMA − own raw is +0.0032, resolved and both seeds positive, larger than E0073's +0.0010 and E0071's about +0.0018: this is consistent with a noisier raw iterate at rate 0.001 on the smaller pool, but seed 7's raw comparator is E0068's look-2,749 state (1,474 looks before its EMA state) and seed 17's raw NLL rose at the end, so the contrast also reflects where the raw selections fell. The raw secondary, −0.0043 [−0.0064, −0.0022], is resolved negative.
- **End states.** E0074's end states are 10.8% and 21.2% (relative L2) from E0071's and 14.7% and 22.5% from E0073's (seed 7 / 17).
- **Gradients.** Pre-clip gradient norms peaked at 2,390 and 3,553; none exceeded 10⁴. The clip at 1,000 acted on 1,991 and 5,399 of 276,480 updates (0.7% and 2.0%). All values were finite.
- **Errors.** Pooled over seeds, E0074 EMA made 687 false proposals against E0073's 620 and missed 1,148 cover links against 1,114 (442 missed because blocked, against 429). The free versus true-prefix gap was 0.005491 against E0073's 0.005208; the paired difference, +0.000283 [−0.000497, 0.001091], is unresolved, and at E0073's cutoffs it is +0.000442 [−0.000354, 0.001273].
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` at the selected EMA and raw states lowered F1 on all 64 graphs for both seeds (by 0.21 to 0.75). These measure co-adaptation, not attribution.
- **Q15 and E0075.** Q15 = {cool-down}. B is the incumbent E0073 (batch 15, item 5, "otherwise" branch), so E0075 resumes E0073's 760,320 state (`ad08bc37…`, `f234c3d1…`) on E0071's stream and decays the rate linearly to zero over updates 760,321–829,440. E0075 is batch 15's fifth record; the batch-15 review follows it.

## Checks

All gates passed for both seeds; `all_gates_passed` is true and `qualifies` is false.

- **Loaded state.** E0068's end states hash to the plan digests (seed 17 `f228216f…`); Adam state, lr 0.001 (never set), global RNG, stream generator, permutation, position, pass counter and next-batch indices restored. The cross-host look-2,880 NLL equalities are descriptive under amendment 1 item 3 (EMA differences of order 10⁻⁵ nats); none is a gating key.
- **Rate and pool.** The per-update lr log equals 0.001 on all 276,480 updates. Training used only the 6,144 pool rows (post-fit gate: max batch index < 6,144); train-extra-03 rows were loaded only for the descriptive subset NLL.
- **Stream.** The stream gate regenerated all 1,440 passes independently in the preflight, and the fit checked all 1,440 again, each pass covering all 6,144 rows once with duals on even global passes.
- **Resume.** Resume equality (192 continuous against 96 + save + reload + 96) is bitwise, with the global RNG gated.
- **Truncation arm.** The spliced looks 0–2,880 equal E0068's sealed curves and raw hashes, and the restricted selections give E0068's EMA looks 2,777 / 2,842 and raw looks 2,749 / 2,789.
- **Control replay.** E0073's EMA and raw grids replayed on this host equal its archived attempt-02 grids bitwise; the control checkpoints equal the plan digests.
- **Consumed manifests.** All 32 consumed manifest digests equal the runner constants and are recorded (`manifest-digest-check.json`).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) (SHA-256 `26afa9b21586bc45b439fa83b7c6a7f3e998c54cf045d346426966c5607561a8`) was registered and launched at commit `1a2f2ed`. A fresh Claude Sonnet worker at low effort built the sources from E0073 attempt-02's committed files, ran the smoke test (384 updates, non-evidential), the storage, provenance and preflight gates, and launched the detached `pipeline.py` at 2026-12-12T12:05:15Z.

| Stage | Time |
| --- | ---: |
| Parallel fits | 77,817 s |
| Select and score | 285 s |
| Analyse | 10 s |
| Sum of pipeline stage seconds | 78,112 s |

The fits ran at 0.273 and 0.280 s per update per process (E0073 0.235 and 0.241); the padded projection was 93,786 s against the 258,600 s deadline. Peak total RSS was 16.1 GiB (projection 18.1 GiB; cap 56 GiB).

Deviations, all non-evidential:
- The sources sit directly in `experiments/E0074/`. The runner is E0073's with the constant-rate switch removed, training restricted to E0068's 6,144 pool rows and E0068's end state loaded (`build_runner.py`). E0068's 15-key end state is read with defaults for the absent stream and training-new keys.
- E0073's rate-ratio and 12,288-row full-pool gates are replaced by a rate check and a 6,144-row pool gate; the optimizer gate is reduced to the properties that apply to a resumed trained state.
- The stream gate regenerated all 1,440 passes in the preflight (the plan requires the first pass).
- `analysis/` is absent on this host; H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- The pipeline sends SIGKILL 30 s after SIGTERM when it terminates children.
- HEAD at the end of the run was a coordinator commit after the launch commit (STATE.md only); both are recorded in `provenance.json`.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0074/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `4f3040477eb99d53db5c9b637bcb440c051b3e05ec39a5218ce9e60861d0f2ea`.
- It covers 168 artifacts totalling 210,873,618 bytes, all verified; `verify_seal.py` read-back passed. Sealed 2026-12-13T09:47:07Z.
- Its base and launch commits are both `1a2f2ed11ac961a5e037f92aa505dacb2e92023e`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 4,223) | `a2145e7e40649b225f8165fdb9a0bb758c9444b3ab8f74652f2b069ff59b184d` |
| Seed 17 EMA (look 4,246) | `2dca1989dd1cf286f9abfd63b86dd8ba7df9a2142cd00c973956a497c28a1a63` |
| Seed 7 raw (E0068's look 2,749) | `109433cde41be28d5412278e2931b03b5ad4884a587272ed3a21817565dbb454` |
| Seed 7 raw, segment best (not selected) | `0cae082359fb72fb4f384ee174a02fcf613f8f375859f1297259c99231175cf6` |
| Seed 17 raw (look 3,323) | `dfff1491dcee8c69384c9b10cd2ed171d180f33700e0c63d1ee4827935469f3e` |
| Seed 7 resumable state 622,080 | `3fb2d16be0b51487b7e0aa127e2254a59dc0189397c4d7ec278eda8c76b8fdde` |
| Seed 17 resumable state 622,080 | `f7810064d4a471cad514a837347438d095597489c6bc137798c3be5feac82f9e` |
| Seed 7 resumable state 725,760 | `73ef18ab72d16655649413513d4d5f180367db5d663c6ac669ed31c74eb4dec2` |
| Seed 17 resumable state 725,760 | `e9480c1bd7745671befbe974a8159f122b3877f0181463275205ded242dfac02` |
| Seed 7 resumable state 760,320 | `74d7f4686fa58af6c5458d4d8ba3039a35b6ee8930934d58bb98b4a770386426` |
| Seed 17 resumable state 760,320 | `9a9ac894c1f3a6d4eea0b645f720865dc27e6d9abb56cce83a04745f1952631f` |
| Seed 7 resumable end state (829,440) | `db93287426131054ee0b2372c2f9f8151ecc817db50cc88861839c12b2e17ed3` |
| Seed 17 resumable end state (829,440) | `2f04954425d799542b91499ff5407de0ac004935ce61104f794a9e72f54dc8f4` |

| Source (`experiments/E0074/`) | SHA-256 |
| --- | --- |
| `e0074_base.py` | `08935150f4a7202e087c22437ae9a9df1830272db17f02092a23b7ed516560c5` |
| `build_runner.py` | `aa52f7e0ffe444aea807222c8a936c79bc4f77aba84ad4ce7450f7b198fd5ae2` |
| `run_experiment.py` | `e992ce2031a790d26c674b81fe21f07b1198c7046f1649755ab9f8ee0c15e4fb` |
| `e0074.py` | `db6a800bfcae5307ff249cbb508b7f09d6f137cbfadb217d8bc92024ffd4b00c` |
| `analysis_extra.py` | `f9a0a26a1137c5d8166b10cf1bcfb397f102b2fc58750272334bcac6173531e3` |
| `pipeline.py` | `49b05318a2dbe942aa7ed60baa2ed63ff05daef759f35e57311c01b3286656c1` |
| `seal.py` | `0b595c0a81a32ed59a52f3d971a2df92ec3cf89ebfae0747d56ca8cee3355d6c` |
| `verify_seal.py` | `4cfc25c8f430e61ad2fcb3354df53a308ae4f76d7770fe13362702068de6af92` |
