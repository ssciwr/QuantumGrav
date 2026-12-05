# E0059 the closing budget step: E0058's recipe at 552,960 updates

**Decision: not promoted.** Doubling E0058's budget to 552,960 updates changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9503455 (E0058) to 0.9534420.

- The paired gain was **+0.003096**, with a 95% interval of [0.000910, 0.005456].
- Both seeds were positive: +0.002870 for seed 7 and +0.003323 for seed 17.
- The gain is resolved but below the 0.005 margin. E0058 remains the incumbent. The count of consecutive valid non-improvements rises from zero to one.

Under the registered rule, Q was empty after E0058's promotion, so this record is E0058's recipe with only the budget doubled. The coordinator recomputed the primary contrast from the sealed grids and reproduced it exactly. That covered the earliest EMA-NLL minima (looks 2,867 and 2,873), the argmax over cutoffs, E0058's archived grids at its locked cutoffs, and the bootstrap with `default_rng(20261202)`.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0059 EMA (primary)** | 2,867 / 0.55 / 0.9530121 | 2,873 / 0.59 / 0.9538719 | 0.9534420 |
| E0059 raw | 2,760 / 0.51 / 0.948552 | 2,854 / 0.63 / 0.950770 | 0.949661 |
| E0058 EMA (control, locked) | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| E0058 raw (locked) | 1,360 / 0.54 / 0.9465535 | 1,305 / 0.54 / 0.9464771 | 0.9465153 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0058 EMA (primary)** | +0.003096 | [0.000910, 0.005456] | +0.002870 / +0.003323 |
| Raw − E0058 raw (registered) | +0.003146 | [0.000064, 0.006336] | +0.001999 / +0.004293 |
| EMA − own raw | +0.003781 | [0.001636, 0.006026] | +0.004460 / +0.003102 |
| Raw matched − shuffled | +0.8182 | [0.8106, 0.8259] | +0.8168 / +0.8196 |

**Threshold cross-fits** (sealed in `summary-score-retry-02.json` under `descriptive_selection_corrected`, reproduced by the batch-12 review): split-half +0.003691 [0.001507, 0.006034] (seeds +0.003305 / +0.004077) with the control re-calibrated and +0.002556 [0.000402, 0.004852] with it locked; leave-one-out +0.003475 [0.001334, 0.005819] and +0.002716 [0.000451, 0.005155]. The raw secondary does not survive cross-fitting (+0.000999 to +0.002082, all lower bounds below zero). The coordinator's first version of this record wrongly said these diagnostics were missing.

**Reading.**
- **Returns to budget at this rate are below the margin.** The second 276,480 updates added +0.0031, resolved in both seeds and every cross-fit. E0055's budget step (+0.0105) was at rate 0.001 and half the budget, so the two are not like for like. Another doubling from scratch (about 43,000 s per seed) would exceed the 42,600 s deadline.
- **NLL kept falling, but F1 flattened.** Over looks 2,760–2,880, the EMA development NLL medians were 31.65 and 31.97, against 33.92 and 33.46 over looks 1,320–1,440. Training loss was 36.92 and 37.86, against 39.38 and 39.52. The training-subset NLL (EMA) was 28.18 and 30.32, about 1.6–3.5 nats below development NLL, the same gap as at half the budget.
- **Curves.** At E0058's cutoffs, the EMA F1 slopes over looks 2,400–2,880 were +0.0002 and +0.0000 per 10,000 updates. Seed 17's raw F1 fell over the last 240 looks.
- **Diagnostics** (descriptive, E0051's definitions). The free versus true-prefix gap was +0.007331 and +0.005951 by seed, against +0.007564 and +0.006804 for E0058. It is still below the 0.01 exposure-bias condition.

## Checks

All gates passed for both seeds, and `all_checks_passed` is true.

- **Prefix gate.** Looks 0–1,440 equal E0058's archive bitwise: batch trace, orientation log, raw state hash per look, and raw and 0.99 EMA NLL per look. At look 1,440, the raw, 0.99 EMA and Adam states equal E0058's resumable end state, with 276,480 Adam steps.
- **Truncation-arm gate.** The earliest EMA and raw minima over looks 0–1,440 reproduce E0058's selections exactly: looks, cutoffs, grids (maximum difference 0.0) and checkpoint digests (`512b18fc…`, `2d8ff0ef…`, `26a2b337…`, `10f0cf69…`).
- **Start identity against E0058, first 192 updates and tracker isolation.** All bitwise. The 0.999 tracker leaves the raw and 0.99 states and the RNG unchanged.
- **Stream and post-fit.**
  - 2,880 passes with 1,440 presentations per orientation.
  - Every tensor took 552,960 steps at a constant 0.002 with zero decay.
  - The decoder stayed bitwise frozen. Every gradient norm was finite.
- **Inherited checks.** Closure and input gates, perturb-and-restore, the resume-equality gate, and replays of E0058 raw and EMA equal to the archive all passed.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `ab3a8df` (SHA-256 `850c6d27156d7fa52c6ec437df29b00da66f03c780bf649842253a6541b0c753`), together with [E0060's](../E0060/plan.md). A fresh Claude Sonnet 5.5 worker at low effort ran both.

| Stage | Time |
| --- | ---: |
| Parallel fits | 21,575 and 21,568 s per seed |
| Clock at score end | 21,995 s, against the 42,600 s deadline |

**Deviations**, all in the sealed `repair-log.json` and `protocol-deviations.json`:
1. **First score launch failed.** A descriptive norm summary indexed E0058's 1,441-look trajectories with E0059's selected looks and raised an `IndexError`. The repair indexes E0058's trajectories at E0058's own selections. The fit was not rerun and no fit evidence changed. The accepted score is `score-retry-02`.
   - The fit ran from the launch snapshot in `launch-records/fit-seed-*`. The working-tree runner differs only by this score-stage repair.
   - For seed 7, the failed launch's EMA grid is byte-identical to the retry's. For seed 17, the failed launch wrote no grid.
2. The smoke test ran before a comment-only edit and is non-evidential.

## Archive

The coordinator re-verified `E0059/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `152e13d3aab9838cd1965f9ea9a8c124e9033360a7f6ac51e3a7c8025cf61b96`.
- It covers 416 artifacts totalling 532,448,288 bytes, all verified.
- Its base and launch commits are both `ab3a8df818d0c063d6ce45c37caffc24659c7ebf`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `db5bf491b18963cf33f6471f7a1c0c1a952985b3d59405676b45424778406b85` |
| Seed 17 EMA | `0e3a98bdc3f13c93f1e515b527c631e388ba5085608bcaae4fc79c5b204fd3b2` |
| Seed 7 raw | `d6cba26fbb75ac184fc7af464b0ee6750fcdfaadb265c277a5e4a064232a7882` |
| Seed 17 raw | `b270b0b45b91519377181716e126de79993f983947a50b0c70b288570aede050` |

The truncation-arm checkpoints are byte-identical to E0058's.

The fit ran from runner snapshot `ccf59f8269063c7aaab4049ce2d1deabf3f1251a2cd78cba4184fd3760b5bede`; the committed runner below adds only the score-stage repair.

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `10364a9f06b99757649a7891a2498fc71790f4f46233b47e77e3f81d4c2dbb54` |
| `launch.py` | `cf1e577a850d9a8caceb264466fe5a46ab5d65acbf8a6bcee4b302d890c888a2` |
| `seal.py` | `d08d23d392dd8be315ed23f25e9b4ccc9d5624faed50d31f52401b776134ccc2` |
| `verify_seal.py` | `7c749508472fea9efac15b4da93230bcbc70328e830ca6def45277eea8d8c419` |
