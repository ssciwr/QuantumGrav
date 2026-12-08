# E0066 E0065's recipe resumed to 552,960 updates

**Decision: promoted.** Resuming E0065's end state (second pair-scorer branch, second global block, clip 1,000, constant Adam 0.002) for updates 276,481–552,960 changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9503455 (E0058) to 0.9565918.

- The paired gain was **+0.006246**, with a 95% interval of [0.003155, 0.009466].
- Both seeds were positive: +0.005567 for seed 7 and +0.006926 for seed 17.
- The gain clears the 0.005 margin, both seeds favour the candidate and the lower bound is above zero, so E0066 becomes the incumbent. The count of consecutive valid non-improvements resets from seven to zero.
- The promotion is narrow: 0.78 bootstrap SE above the margin (fragility block below).

The coordinator re-verified the manifest, recomputed the primary from the sealed grids, checked the selection over all 2,881 looks in the sealed `selection_table`, and recomputed the E0066 − E0059, E0066 − E0065 and interaction contrasts (E0059 seed 17 from its `ema-score-retry-02` grid), all with the bootstrap `default_rng(20261202)`. All reproduced exactly, as did the conditional estimate.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0066 EMA (primary)** | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |
| E0066 raw | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |
| E0066 EMA, truncated to looks 0–1,440 | 1,365 / 0.61 / 0.9545268 | 1,436 / 0.60 / 0.9532804 | 0.9539036 |
| E0066 raw, truncated | 1,323 / 0.54 / 0.9509863 | 1,414 / 0.57 / 0.9480814 | 0.9495339 |
| E0058 EMA (control, locked) | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| E0058 raw (locked) | 1,360 / 0.54 / 0.9465535 | 1,305 / 0.54 / 0.9464771 | 0.9465153 |

The truncated arms equal E0065's selections exactly (same checkpoint digests, bitwise-equal grids).

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0058 EMA (primary)** | +0.006246 | [0.003155, 0.009466] | +0.005567 / +0.006926 |
| Primary, split-half, control re-calibrated | +0.005870 | [0.003017, 0.008799] | +0.004029 / +0.007710 |
| Primary, split-half, control locked | +0.004735 | [0.001797, 0.007795] | +0.003408 / +0.006061 |
| Primary, leave-one-out, control re-calibrated | +0.005672 | [0.002619, 0.008746] | +0.003735 / +0.007609 |
| Primary, leave-one-out, control locked | +0.004913 | [0.001871, 0.008022] | +0.003735 / +0.006092 |
| Raw − E0058 raw (registered) | +0.006326 | [0.002677, 0.010093] | +0.004617 / +0.008035 |
| EMA − own raw | +0.003750 | [0.002073, 0.005460] | +0.004538 / +0.002962 |
| Raw matched − shuffled | +0.8213 | [0.8128, 0.8298] | +0.8196 / +0.8231 |

**Descriptive: the budget step and its interaction** (EMA, each record at its own selected looks and cutoffs).

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| E0066 − E0059 (Q at 552,960 updates) | +0.003150 | [0.000317, 0.005882] | +0.002697 / +0.003603 |
| E0066 − E0065 (budget step on E0065's recipe) | +0.002688 | [0.000301, 0.005069] | +0.001182 / +0.004194 |
| Interaction (E0066 − E0065) − (E0059 − E0058) | −0.000408 | [−0.003628, 0.002728] | −0.001688 / +0.000871 |

**Fragility (within 1 SE of the margin, so the standing block applies).** The primary is 0.78 bootstrap SE (0.001599) above the margin. Leave-one-out means range from +0.005694 to +0.006882; removing the single most favourable graph leaves +0.005694, still above the margin. Removing the 1, 2, 3 and 5 most favourable graphs leaves +0.005694, +0.005178, +0.004723 and +0.003947 (below the margin from k = 3; sealed in `analysis-extra.json`); removing the least favourable gives +0.006882 (k = 1) to +0.008191 (k = 5). Per-seed intervals were [0.000942, 0.010275] (seed 7) and [0.002757, 0.011074] (seed 17). Per graph the candidate is favoured 36 to 27 (1 tie) on seed 7 and 41 to 23 on seed 17. The median-unbiased estimate conditional on clearing the margin is +0.005411 (descriptive). Both split-half and both leave-one-out intervals exclude zero; the two control-locked means (+0.0047 and +0.0049) fall just below the margin and the two re-calibrated means (+0.0059 and +0.0057) above it.

**Reading.**
- **The budget step adds about the same on both recipes.** On E0065's recipe the doubling added +0.0027 [0.0003, 0.0051]; on E0058's recipe (E0059) it added +0.0031. The interaction is −0.0004 [−0.0036, +0.0027], unresolved: no evidence that Q changes the return to budget, in either direction. The promotion stacks two resolved sub-margin steps (E0065's +0.0036, then +0.0027) that the margin could not promote singly.
- **Fit kept improving.** Over looks 2,760–2,880 EMA development NLL was 30.69 and 28.71 against E0059's 31.65 and 31.97, and training loss 34.5 and 35.3 against 36.9 and 37.9. The training-subset to development gap (EMA) was 4.1 and 2.0 nats against E0059's 3.5 and 1.7, so part of the extra fit again does not transfer. The selected EMA states (looks 2,817 and 2,837) have development NLL 30.32 and 28.35, below E0059's 552,960-update states (31.33 and 31.60).
- **F1 has flattened.** Over looks 2,640–2,880 the free-F1 curve slopes are within about 1 × 10⁻⁵ per 10,000 updates of zero at both curve cutoffs, where E0059's were still rising (seed 7 raw at 0.52: −4.5 × 10⁻⁶ against +3.5 × 10⁻⁴). A further doubling of this recipe at this rate is unlikely to clear the margin.
- **Errors.** The true-prefix minus free gap was +0.005864 [0.004666, 0.007168]. Paired against E0058's (+0.007184) it is −0.001320 [−0.002367, −0.000302] at the selected cutoffs and −0.000750 [−0.001788, 0.000262] at E0058's cutoffs, so about half of the narrowing comes from the higher selected cutoffs. Pooled over seeds: 1,222 missed cover links (492 blocked, 730 never proposed), 691 spacelike false proposals, 70 comparable non-cover proposals, and 21,820 correct accepts. These are at the selected cutoffs; the sealed summary also has them at E0058's cutoffs.
- **Co-adaptation.** Zeroing `second_glob2`, `second_glob` or `branch2_out` on seed 7 raw costs 0.26–0.40 F1 on every graph. As in E0065 this measures co-adaptation, not attribution.
- **Clip.** In the resumed segment the clip at 1,000 acted on 164 of 276,480 updates on seed 7 (0.06%, maximum 1,565, none above 10⁴), against 839 (0.30%, maximum 6.9 × 10⁴) in E0065's half. All values were finite.

## Checks

All gates passed for both seeds; `all_checks_passed` and `qualifies` are true.

- **Loaded state.** E0065's end-state files match the plan and E0065's manifest; the raw state hash at look 1,440 matches E0065's archive; raw and EMA development NLL at look 1,440 equal E0065's bitwise; every one of the 31 Adam tensors has 276,480 steps; the next-batch indices equal E0059's archived trace at update 276,481.
- **Resume.** 192 continuous updates and 96 + save/load + 96 are bitwise equal in raw, EMA, Adam and stream state, orientation and final-look NLL. The stream and orientation for updates 276,481–276,672 equal E0059's archived trace and log.
- **Inherited checks.** Closure, optimizer, full-pool and pool gates; replays of E0058 and E0065 with grids equal to their archives; post-fit `identity_checks.all_passed` for both seeds.
- **Truncation arm.** Reproduces E0065's EMA and raw selections exactly (identical checkpoints, grid max difference 0.0).
- **Ablations.** Every ablation restores exactly (rescore maximum difference 0.0).
- **Consumed manifests.** Every consumed manifest digest is recorded in the ledger; B0000's (`542ab36f…`) appears in README and plans but in no `result.md`, as before.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `fe44a62` (SHA-256 `4c64522d12d798b3e8bc807fa73c3a68ea2606c4bce6166f93487526be54caf6`). A fresh Claude Sonnet 5.5 worker at low effort ran it, after a passing non-evidential smoke run preserved in `smoke-test/`.

| Stage | Time |
| --- | ---: |
| Preflight | 153 s |
| Parallel fits | 15,090 s (15,014 s per seed) |
| Scoring | 99 s |

The pre-fit projection, multiplied by 1.2, was about 15,200–15,400 s, against the 42,600 s run-stage deadline.

**Deviations.** None is scientific, and no launch failed. The inherited launcher removed its own write-probe files and the resume gate removed its 96-update scratch state under the attempt directory, contrary to the plan's rule; neither held evidence (batch-14 review).

## Archive

The coordinator re-verified `E0066/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f`.
- It covers 377 artifacts totalling 284,228,546 bytes, all verified.
- Its base and launch commits are both `fe44a62bcf58c099f9a4b70abff00a335eb53d66`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 2,817) | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed` |
| Seed 17 EMA (look 2,837) | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe` |
| Seed 7 raw (look 2,697) | `c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a` |
| Seed 17 raw (look 2,877) | `c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df` |

| Resumable state | Seed 7 | Seed 17 |
| --- | --- | --- |
| Update 414,720 (75%) | `7b81b39774508d2b1dfab5365be7c7b54957d985c91483b7bb0e8f7c2a9ee0d6` | `b5faaa508b826701f54db49f267f230ef71ea4ce95596aabfab175bd3f5cfc74` |
| Update 483,840 (87.5%) | `cd00fb63660aa77bb67a68507bf2ab5c3e7ce4ea6a4262d5f9e1750125077219` | `929e6312fc371a5344e293781db95e18664713640bd311cd2188dfc7941af619` |
| Update 552,960 (end) | `380a4702763d9834d9aa73f40e18366b3bb3baecb9db66222ac978a5ec27c808` | `66916b108f3ea3ddd78290446ec47b70356d157c13e8dcdddda8a1fae4d4da35` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `e69e240c9880cdbe916ebb9377f4df79db86f62293e1b079d6768c411eff5c3c` |
| `launch.py` | `b3e314e9d4d00e0febb816eb9e90b0f70760e683beda473258ae72d290cb9a3b` |
| `seal.py` | `b552d902cbb7fe48a097d2ecc2020b88274a97e9d123d5546997b7559a495b20` |
| `verify_seal.py` | `5202cbaafb5f9fbbe861ec07e23574ee39dc49cd5851d7172947d48c1f154769` |
| `analysis_extra.py` | `defff7a8ae7b09dc5f5c0bf794259e1f6aa3dfd43918ffe205e4661064b94c25` |
