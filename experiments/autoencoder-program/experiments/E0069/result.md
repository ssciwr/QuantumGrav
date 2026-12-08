# E0069 rate warm start: Adam 0.004 for updates 1–69,120, then 0.002

**Decision: not promoted; valid completion.** A fresh run of the incumbent recipe to 552,960 updates, with Adam 0.004 for updates 1–69,120 and 0.002 thereafter, changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9565918 (E0066) to 0.9567670.

- The paired gain was **+0.000175**, with a 95% interval of [−0.002236, 0.002553]: unresolved.
- The seeds split: −0.000502 for seed 7 and +0.000852 for seed 17.
- The gain is 4.0 bootstrap SE below the 0.005 margin, so E0069 is not promoted. The count of consecutive valid non-improvements rises from two to three.
- Seed 7 is negative, so under batch 14's closing rule E0069 does **not** enter Q14. Q14 stays {E0067, E0068}.

The coordinator re-verified the manifest (706 artifacts, none bad) and recomputed the primary from the sealed grids with the bootstrap `default_rng(20261202)`; it reproduced exactly (+0.000175 [−0.002236, 0.002553], SE 0.001214), and the replayed E0066 control equals its archive. The selections (EMA looks 2,819 and 2,400) are the earliest EMA-NLL minima of this record's own 2,881-look curves.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0069 EMA (primary)** | 2,819 / 0.59 / 0.9552068 | 2,400 / 0.61 / 0.9583271 | 0.9567670 |
| E0069 raw | 2,820 / 0.57 / 0.9510476 | 2,723 / 0.63 / 0.9539626 | 0.9525051 |
| E0069 EMA, looks 0–1,440 (descriptive) | 1,305 / 0.58 / 0.9515320 | 1,435 / 0.65 / 0.9585849 | 0.9550584 |
| E0069 raw, looks 0–1,440 (descriptive) | 1,014 / 0.66 / 0.9467531 | 1,189 / 0.58 / 0.9538686 | 0.9503109 |
| E0066 EMA (control, locked) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |
| E0066 raw (locked) | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0066 EMA (primary)** | +0.000175 | [−0.002236, 0.002553] | −0.000502 / +0.000852 |
| Primary, split-half, control re-calibrated | +0.001134 | [−0.001323, 0.003576] | +0.001105 / +0.001163 |
| Primary, split-half, control locked | −0.000378 | [−0.002809, 0.002022] | −0.001054 / +0.000299 |
| Primary, leave-one-out, control re-calibrated | +0.001110 | [−0.001234, 0.003429] | +0.000533 / +0.001687 |
| Primary, leave-one-out, control locked | −0.000223 | [−0.002567, 0.002132] | −0.001299 / +0.000852 |
| Raw − E0066 raw (registered) | −0.000337 | [−0.003521, 0.002905] | −0.000123 / −0.000550 |
| EMA − own raw | +0.004262 | [0.002590, 0.005870] | +0.004159 / +0.004365 |
| E0066 EMA − own raw (reference) | +0.003750 | [0.002073, 0.005460] | +0.004538 / +0.002962 |
| Raw matched − shuffled | +0.8220 | [0.8140, 0.8301] | +0.8208 / +0.8231 |

Graph-paired, the primary favours the candidate on 35 of 64 graphs. Dropping the single most favourable graph turns it negative (−0.000200); dropping the least favourable raises it to +0.000515. The control-locked threshold diagnostics are negative and the re-calibrated ones about +0.0011, all unresolved: the small positive mean depends on cutoff calibration.

**Descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| Half budget EMA − E0065 EMA (warm start at 276,480 updates) | +0.001155 | [−0.001568, 0.003894] | −0.002995 / +0.005305 | unresolved |
| Half budget raw − E0065 raw | +0.000777 | [−0.002103, 0.003630] | −0.004233 / +0.005787 | unresolved |
| E0069 EMA − E0064 EMA (context: E0064 is E0058's recipe at constant 0.004, 276,480 updates) | +0.008901 | [0.005505, 0.012282] | +0.009441 / +0.008360 | resolved |

**Fragility.** Not applicable: the primary is 4.0 SE below the margin. The block was computed anyway and is in `analysis-extra.json`.

## Reading

- **The warm start bought early speed that the run gave back.** At matched looks (fixed curve cutoffs 0.54/0.64; E0065's curves for looks ≤ 1,440, E0066's after), E0069's EMA development NLL was 6.4 and 3.5 nats lower at look 360 and 3.4 and 3.6 lower at look 720 (seeds 7 / 17), with EMA free F1 +0.009 at look 360 on both seeds. By look 1,440 the seeds diverged: seed 7 was 1.0 nats worse (F1 −0.002), seed 17 still 3.3 nats better (F1 +0.006). By look 2,880 the gaps were +0.9 and −0.03 nats, and F1 within ±0.002 at every fixed cutoff. The expectation was −0.001 to +0.003; the estimate, +0.0002, is inside it.
- **The half-budget arm shows the same seed split.** Over looks 0–1,440, seed 17's EMA selection beat E0065's by +0.0053 and seed 7's lost by −0.0030; the mean, +0.0012, is unresolved. The warm start does not reliably substitute for budget.
- **The 0.004 phase was rough.** In updates 1–69,120 the pre-clip gradient norm exceeded 10⁴ on 10 updates (seed 7, maximum 407,666) and 19 (seed 17, maximum 787,756); the clip at 1,000 acted on 0.56% and 0.29% of warm-phase updates. After the switch none exceeded 10⁴ (maxima 2,272 and 2,371) and the clip acted on 0.15% and 0.32%. All values were finite. Compared with E0064's constant 0.004 on E0058's recipe (clip 10), E0069 is +0.0089 higher, resolved, but that contrast mixes recipe, clip and budget and is context only.
- **Iterate noise is unchanged in kind.** EMA − own raw was +0.0043, against E0066's +0.0038 (difference not tested); the raw secondary was −0.0003, unresolved. Unlike E0068's lower second-half rate, the warm start did not narrow the raw–EMA gap.
- **Errors.** At the selected cutoffs, pooled over seeds: 1,230 missed cover links (488 blocked, 742 never proposed), 680 spacelike false proposals, 66 comparable non-cover proposals and 21,812 correct accepts, against E0066's 1,222 (492, 730), 691, 70 and 21,820. These compare different cutoffs (0.59 and 0.61 against 0.61 and 0.59). The true-prefix minus free gap was +0.006147 [0.004874, 0.007462], against E0066's +0.005864: essentially the same.
- **Co-adaptation.** Zero-ablations at the selected EMA states are in the sealed summary (`ablation_details`); as before they measure co-adaptation, not attribution.
- **Next.** E0069 is not in Q14, and Q14's two factors (12,288-graph second-half pool, second-half rate 0.001) both act only after update 276,480. Under batch 14's closing rule E0070 is one second-half branch from E0065's end state combining them (gate: start identity). After E0070 the batch-14 review runs.

## Checks

All gates passed for both seeds; `all_checks_passed` is true and `qualifies` is false.

- **Start identity.** For both seeds the fresh look-0 raw state hashes to E0065's archived look-0 hash and the look-0 EMA and raw development NLL equal E0065's bitwise.
- **First-update ratio.** Adam moments after update 1 at 0.004 and at 0.002 are bitwise equal; the parameter change ratio is 2.0 within relative 10⁻⁵ plus one float32 ulp (worst element 0.841 and 0.857 of the bound; maximum relative L2 deviation 1.96 × 10⁻⁵ and 1.80 × 10⁻⁵). The 0.002 path reproduces E0065's archived look-1 (update 192) raw state and NLLs bitwise; this is an enforced key of the passing ratio gate (E0065 archives no update-1 state).
- **Rate switch.** The schedule returns 0.004 at update 69,120 and 0.002 at 69,121; the optimizer `lr` after the switch is exactly 0.002 with moments and step counts unchanged.
- **Stream and resume.** The stream gates (E0065 updates 1–276,480, E0066 276,481–552,960, E0059 all) passed. 192 continuous updates against 96 + save/reload + 96 across a rate switch are bitwise equal in raw, EMA, Adam state including `lr`, stream state, permutation, position and next-batch indices.
- **Inherited checks.** Closure and input gate, dual checks, full-pool and pool gates, replays of E0066 and E0065 with grids equal to their archives, post-fit identity checks for both seeds.
- **Consumed manifests.** All 27 consumed manifest digests equal the runner constants and are recorded in earlier results or plans (`manifest-digest-check.json`).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread (`pilot_test_payloads_or_scores_read: false`).

## Run and deviations

The [plan](plan.md) was pushed at launch commit `6aac55c` (SHA-256 `9aa7d1e7b3599dbcabde23d1f82b54dbe70f17c06edddc847e9452eec5ca29cf`). A fresh Claude Sonnet 5.5 worker at low effort implemented it, ran the smoke test and preflight, and launched the detached `pipeline.py`, which ran the fits, scoring, analysis, report and seal unattended.

| Stage | Time |
| --- | ---: |
| Preflight | 179 s |
| Parallel fits | 30,049 s |
| Scoring | 103 s |
| Whole run clock | 30,357 s |

The pre-fit projections, multiplied by 1.2, were 34,535 s (seed 7) and 35,019 s (seed 17), against the 42,600 s deadline. The plan expected 8.2–8.8 hours for the fits; they took 8.3.

**Deviations.** `scientific_protocol_deviations` is empty, but one registered check was weakened:
- **Global RNG check made informational.** The plan's start-identity gate included "the global RNG state at the first update equals E0065's runner's". The worker compared against E0065's sealed end state, which is not a valid reference because training consumes global RNG; the first smoke preflight failed on it, and the worker made the check informational. A second check ("training consumes no global RNG"), which the worker had added to the resume gate and which is in neither the plan nor E0068's runner, was false and was also made informational. The coordinator accepts the run as valid because the stronger substantive checks passed: the look-0 states and NLL equal E0065's bitwise, the 0.002 path reproduces E0065's archived update-192 state bitwise, and the resume equality across a save/reload is bitwise. The batch-14 review upheld the run: in E0066's, E0068's and E0069's resume gates the raw, EMA and Adam states were bitwise equal although the global RNG states differed, so the global RNG does not steer the parameters. A worker should still stop and report rather than relax a registered gate.
- Three smoke directories failed and are preserved (`smoke-test-failed-01` to `-03`, `repair-log.json`): the two RNG checks above and a renamed report key in `pipeline.py`.
- The time projection was built component-wise from the smoke fit (per-update, per-look and per-evaluation costs), taking the maximum with the preflight-based value; E0068's linear scaling is recorded alongside.
- `pipeline-status.json` and `pipeline.log` are excluded from the sealed manifest because they change after sealing. HEAD moved from the launch commit to `d1d0af6` during the run (coordinator state commit only); `launch.json` records both.

## Archive

The coordinator re-verified `E0069/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `6d6ba6a154a1a9c73bbcab90f383d17bae4984734899636633da73b67937e427`.
- It covers 706 artifacts totalling 556,165,305 bytes, all verified.
- Its base and launch commits are both `6aac55cd20bcf45e6e66980d80618507f971b3e0`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 2,819) | `d422c122f96c662f04f202be062edc6a99e8a123a12201f9572b843462f9d297` |
| Seed 17 EMA (look 2,400) | `601ede37bc5b2e7944ed4e0e3afee95e3f2bd4df2c81087c9a1dce1006adb8fa` |
| Seed 7 raw (look 2,820) | `40c670dd938d1cc10eec4d081b001bef9faa4e4888eee622ad3dfe1a8a841b19` |
| Seed 17 raw (look 2,723) | `8776a33a4ac5ae69ceb01ba02b3b4dff8d80c46d744ac076a378fc14d7e8a5bd` |
| Seed 7 EMA, looks 0–1,440 (look 1,305) | `2dae0d44baf3400670c1f1cefede380a59a11575291e82872b8751a77c33984e` |
| Seed 17 EMA, looks 0–1,440 (look 1,435) | `0e838eda7ca21ff4f55c344823d0ccc95dd31401dc536ca123b47d2fbcc48e22` |

| Resumable state | Seed 7 | Seed 17 |
| --- | --- | --- |
| Update 69,120 (switch) | `68182a6aae53e6b5b363578a8de023c3e8301eee2e41f6d2c0429d9e1844d80d` | `d7a98dff4dfdd8e3ca171146d664419880aba4d7880e347bc5c7183ba67125d6` |
| Update 276,480 (50%) | `3065b5ed4935cbef4af43bcab9cfbe2f482b84a5744b671cb5bc23cc98b5e639` | `a8c55c496a97f9fe515b648299a672c3fd26f5df9c2fb415872110002606cdcb` |
| Update 414,720 (75%) | `d786b37c6c5b4a4bb503d41578a6247aea2f3622287a09bb93f6c7259140cbb6` | `3b10e69d69cba33e84c0922523c76afc37538826ca1d21dd3a6db28ae906bae6` |
| Update 483,840 (87.5%) | `95ba96a2f0283217b6c17acb23f67f4352323497204bb33b2af2b4a76f803dd6` | `9e06d05993e97083f5080e33d066ca279bc744e0eb2fa3cfa31ffed16b37f59c` |
| Update 552,960 (end) | `be416841c81129d6a0b6f01ed6693e48ea3c5f3f56f88ed617c8c502db678f1d` | `99e747e2e7d6ad82ffdd53b111181b94b9595d08021f0bf69aec955ff1b117ab` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `3b6340dc7cfb944ded67950c9a2babfdab4732f5cbfad4d9f7ee2f19a91f40f6` |
| `launch.py` | `b5c2aa142eedb20a84072797de7aa894efe0813b6bc2b5a4f55e6300bb2eb7d3` |
| `seal.py` | `e1082ae03e2b98f7ff687e9553e0640db0b8d299f04292e742b08137638683e4` |
| `verify_seal.py` | `65ec793261b7fef171c95ffcbdd0952099ada7b749a57914631800d42a47cab4` |
| `analysis_extra.py` | `0aba9bf86d8dbdac67eef85a2b3475346c84c10764327afa8f4203feb817854a` |
| `pipeline.py` | `3947c4e944783f7e4eb47db79f3dcb13ad6c2f1945311e534f05b8e181b81eab` |
| `build_runner.py` | `9a1fd0fdffa3f8eb7315e7e5edf22e2d832ab138f55fda72592ea624ebf9a090` |
| `check_digests.py` | `2620562a2287cee2f9909663c6e728b44901fdbe7c1438a21d73227f80d2d27f` |
