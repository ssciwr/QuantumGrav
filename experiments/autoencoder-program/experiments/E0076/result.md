# E0076 the incumbent lineage continued at 0.0005: E0073's end state resumed for updates 829,441–1,105,920 at Adam 0.0005

**Decision: valid non-improvement; the count rises from two to three.** Resuming E0073's 829,440 end state on the continuation of its stream and training 276,480 more updates at constant Adam 0.0005 (Intel host) gave mean development free ordered cover-link F1 0.9631183 on the EMA primary arm, against the incumbent E0073 EMA's 0.9620315.

- The paired difference was **+0.001087**, with a 95% interval of [0.000030, 0.002142]: resolved, but 7.2 SE below the 0.005 margin.
- Both seeds were positive: +0.001328 for seed 7 and +0.000845 for seed 17.
- Two of the three counting criteria hold (both seeds positive, lower bound above zero); the gain is about a fifth of the margin, so E0076 is not promoted.
- E0073 is both the control and the matched reference (same host, identical lineage through look 4,320), so the primary is the budget step at 0.0005.
- **The registered saturation trigger did not trip:** E0076 − E0073 is positive with both seeds positive, and neither seed selected in looks 0–4,320. Batch 16 continues with E0077.

The declared rule did not trigger: over the 5,761 spliced looks (E0070's sealed 0–2,880, E0073 attempt-02's 2,881–4,320, this record's 4,321–5,760) the earliest EMA development-NLL minima are looks 5,649 (seed 7, 25.523) and 5,724 (seed 17, 25.142), and the raw minima looks 5,480 (25.868) and 5,710 (25.515), all in this record's segment. The minima over looks 0–4,320 are E0073's selections: 26.217 and 25.946 (EMA) and 26.953 and 26.836 (raw).

The coordinator re-verified the manifest (638 artifacts, 265,470,441 bytes, none bad) and recomputed the primary independently from the sealed grids against E0073 attempt-02's sealed grids (`393a7b11…`, `95872d69…`) at 0.62 / 0.60, with the bootstrap `default_rng(20261202)`, using a scratch copy of `tools/recompute_primary.py` patched for the control's `attempt-02/` path and the spliced curve key `ema_nll_by_look`. It reproduced exactly (+0.001087 [0.000030, 0.002142], SE 0.000540) and found the same selected looks (5,649 and 5,724 of 5,761) and cutoffs. The replayed E0073 EMA grids equal the archived attempt-02 grids bitwise.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0076 EMA (primary)** | 5,649 / 0.65 / 0.9629117 | 5,724 / 0.56 / 0.9633250 | 0.9631183 |
| E0076 raw | 5,480 / 0.53 / 0.9630569 | 5,710 / 0.55 / 0.9626689 | 0.9628629 |
| E0073 EMA (control, incumbent, matched reference) | 4,312 / 0.62 / 0.9615832 | 4,288 / 0.60 / 0.9624799 | 0.9620315 |
| E0073 raw (registered raw secondary) | 4,208 / 0.57 / 0.9602281 | 4,124 / 0.54 / 0.9618642 | 0.9610461 |
| E0075 EMA (same-host cool-down of E0073's last 69,120 updates) | 4,240 / 0.56 / 0.9614135 | 4,292 / 0.58 / 0.9618873 | 0.9616504 |
| E0075 raw | 4,307 / 0.56 / 0.9618161 | 4,280 / 0.60 / 0.9619384 | 0.9618772 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0073 EMA (primary and matched contrast)** | +0.001087 | [0.000030, 0.002142] | +0.001328 / +0.000845 |
| Primary at E0073's cutoffs (common-cutoff) | +0.000572 | [−0.000577, 0.001707] | +0.000714 / +0.000430 |
| Raw − E0073 raw (registered) | +0.001817 | [0.000431, 0.003244] | +0.002829 / +0.000805 |
| EMA − own raw | +0.000255 | [−0.000993, 0.001539] | −0.000145 / +0.000656 |
| Raw matched − shuffled | +0.8308 | [0.8227, 0.8388] | +0.8301 / +0.8315 |

Graph-paired, the primary favours the candidate on 40 of 64 graphs and the control on 23 (1 tie); per seed 30 / 26 (seed 7) and 33 / 18 (seed 17). The per-graph median delta is +0.001374 (per seed 0.0 and +0.000183).

**Descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| E0076 EMA − E0075 EMA, each at its own look and cutoff | +0.001468 | [0.000159, 0.002854] | +0.001498 / +0.001438 | resolved |
| E0075 EMA − E0073 EMA (recomputed from sealed grids) | −0.000381 | [−0.001387, 0.000590] | −0.000170 / −0.000593 | unresolved |
| E0073 EMA − own raw (quoted) | +0.000985 | | | |

Fragility: the primary is 7.2 SE below the margin, outside the registered 1-SE window, so only the always-reported items apply. The per-graph median delta is +0.001374. The threshold-only conventions are all positive: split-half +0.0008 and leave-one-out +0.0017 (control re-calibrated), +0.0002 and +0.0008 (control locked). Jackknife leave-one-graph-out means lie in [+0.00088, +0.00134]; removing the five most favourable graphs leaves +0.00038.

## Reading

- **The budget step at 0.0005 still pays, but little.** The plan expected +0.0005 to +0.002 over E0073; the result, +0.0011 (resolved, both seeds positive), sits in the middle of that band. The previous 276,480-update step of this lineage, E0073 over E0070 (rate 0.0005 against 0.001 before it), raised mean F1 by +0.002818 [0.001414, 0.004220] (graph-paired on H0001's host grids, batch-16 review), so returns are diminishing but not yet zero. At E0073's cutoffs the gain is +0.0006 and unresolved, so about half of it comes with the re-calibrated cutoff (seed 7 moved from 0.62 to 0.65, seed 17 from 0.60 to 0.56).
- **NLL kept falling.** The EMA development-NLL minimum fell by 0.69 and 0.80 nats against the minimum over looks 0–4,320 (seed 7 / 17), and the raw minimum by 1.09 and 1.32. Look 5,760 lies 0.48 and 0.84 nats (EMA) and 0.35 and 0.53 (raw) below look 4,320. The raw value at look 5,760 (27.80 and 27.44) is well above the raw minimum, so the raw iterate stays noisy at this rate.
- **End-of-budget dynamics.** Over looks 5,520–5,760 the EMA-NLL slopes were −0.16 and −0.38 nats per 100,000 updates (E0073 over looks 4,080–4,320: −0.33 and −0.31), and the raw slopes −0.01 and −0.57 (E0073 −0.53 and −0.63). The EMA minima lie 111 and 36 looks before the end (E0073: 8 and 32). Seed 7 is flattening; seed 17 is not. Fixed-cutoff EMA F1 slopes per 10,000 updates were +0.00004 (0.52 / 0.58) and +0.00003 (0.54 / 0.64) for seed 7, and +0.000003 and +0.00002 for seed 17 (E0073 recomputed: +0.00003 and +0.00007; +0.00002 and +0.00005). Last-look EMA F1 was 0.9613 / 0.9617 (seed 7) and 0.9632 / 0.9622 (seed 17) at those cutoff pairs. The F1 slopes are near zero: F1 is close to saturating in this lineage even though NLL still falls.
- **Iterate noise.** EMA − own raw is +0.0003 (unresolved, seeds split), against E0073's +0.0010. The raw secondary, +0.0018 against E0073 raw, is resolved with both seeds positive; E0076 raw (0.9628629) also lies above the incumbent EMA.
- **Cool-down versus continuation.** E0076 − E0075 is +0.0015, resolved with both seeds positive: continuing at 0.0005 for 276,480 more updates beat cooling E0073's last 69,120 updates to zero on the mean, though more graphs favour E0075 (33 against 30; per-graph median −0.00002). The two differ in budget (1,105,920 against 829,440 updates), so this is not a schedule comparison at equal budget.
- **Training subset.** At the selected EMA looks, NLL on pool rows 0–63 was 23.43 and 23.89 (E0073 24.13 and 24.78), and on train-extra-03 rows 6,144–6,207 20.88 and 21.29 (E0073 21.42 and 21.76), at about 3,545 and 3,582 presentations per pool graph (E0073 2,876 and 2,864). Training and development NLL fell together, so there is no sign of over-fitting.
- **End states.** E0076's end states are 7.1% and 8.7% (relative L2, EMA) from E0073's end states (seed 7 / 17), against 1.07% and 1.22% for E0075's cool-down.
- **Gradients.** Pre-clip gradient norms peaked at 3,076 and 3,937; none exceeded 10⁴. The clip at 1,000 acted on 9,743 and 19,459 of 276,480 updates (3.5% and 7.0%). All values were finite.
- **Errors.** Pooled over seeds, E0076 EMA made 591 false proposals against E0073's 620 and missed 1,093 cover links against 1,114 (428 missed because blocked, against 429): fewer errors of both kinds. At E0073's cutoffs it made 600 false proposals and missed 1,108. E0076 raw missed only 1,009 but made 696 false proposals. The free versus true-prefix gap was 0.005076 against E0073's 0.005208; the paired difference, −0.000132 [−0.000666, 0.000431], is unresolved (at E0073's cutoffs +0.000090 [−0.000393, 0.000589]).
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` at the selected EMA and raw states lowered F1 on all 64 graphs for both seeds (by 0.18 to 0.79). These measure co-adaptation, not attribution.
- **Batch 16.** E0076 is batch 16's first counted record. The saturation trigger did not trip, so batch 16 continues with item 2.

## Checks

All gates passed for both seeds; `all_gates_passed` is true and `qualifies` is false.

- **Loaded state.** E0073's 829,440 end states were loaded with everything in them (raw and EMA parameters, `ema_pending`, `ema_updates`, Adam state with 829,440 steps on 31 tensors, global RNG, stream generator, permutation, position, pass counter and next-batch indices); lr 0.0005 was asserted, never set. The look-4,320 EMA and raw NLLs from the loaded state equal E0073's curve values bitwise on both seeds (same host).
- **Rate.** No schedule hook in the runner; the final Adam lr is 0.0005 on both seeds.
- **Stream.** The preflight checked the first two stream passes (and the loaded state against the 1,440-pass regeneration); the post-fit gate checked all 720 segment passes.
- **Resume.** Resume equality (192 updates against 96 + 96) is bitwise, with Adam state and lr included.
- **Full pool and cache.** The adapted full-pool gate (768 updates against stream passes 1,441–1,442) and the cache-prefix gate passed.
- **Truncation arm.** The spliced looks 0–4,320 equal E0070's and E0073's sealed curve files (digests equal to the plan's) and E0073's `spliced_curves.json`; selection restricted to looks 0–4,320 reproduces E0073's four selections.
- **Control replay.** E0073's EMA and raw grids replayed on this host equal its archived attempt-02 grids bitwise; the control checkpoints equal the plan digests.
- **Consumed manifests.** All 32 consumed manifest digests equal the runner constants and are recorded (`manifest-digest-check.json`).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) (SHA-256 `5761053c0cf1d9fbfe1cc10ba86c4589faea7f7ac6c948d1341bf1769eaaea1b`) was registered and launched at commit `316bcc4`. A fresh Claude Sonnet worker at low effort built the sources from E0075's committed sources (with E0073 attempt-02's as the constant-rate reference), ran the smoke test (non-evidential; it hit the declared case on both seeds, so the non-declared path in analyse was not exercised before launch), the storage, provenance and preflight gates, and launched the detached `pipeline.py` at 2026-12-14T03:04:19Z.

| Stage | Time |
| --- | ---: |
| Parallel fits | 72,370 s |
| Select and score | 265 s |
| Analyse | 5 s |
| Sum of pipeline stage seconds | 72,640 s |

The fits ran at 0.259 and 0.260 s per update per process; the padded projection was 95,908 s against the 258,600 s deadline. Peak total RSS was 17.1 GiB (projection 18.15 GiB; cap 56 GiB).

Deviations, all non-evidential:
- The sources sit directly in `experiments/E0076/`. The runner is E0075's with the schedule hook removed and a dense-state hook added (EMA and raw states archived every 12 looks) (`build_runner.py`).
- Hard-coded true entries of inherited gate dictionaries were moved to notes fields. The first-update gate was dropped (no schedule); the rate-ratio gate does not apply.
- The preflight stream gate checked the first two passes, and the full-pool gate was adapted to this record's start state; the post-fit gate covers all 720 passes.
- The worker removed an empty scratch file `pipeline-status.json.tmp` it had created seconds earlier (`repair-log.json`); no evidence file was affected.
- `analysis/` is absent on this host; H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- HEAD at the end of the run was a coordinator commit after the launch commit; both are recorded in `provenance.json`.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0076/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `326747d574481f7ea9d981e92ffc490cb716f29357d8cfdde27b3d27e7a28e4b`.
- It covers 638 artifacts totalling 265,470,441 bytes, all verified; `verify_seal.py` read-back passed. Sealed 2026-12-14T23:15:01Z.
- Its base and launch commits are both `316bcc4da008c1a6ef34bd04af6e596aba904c2e`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 5,649) | `ed638bc12d6d3b398048e9438f7d3e85fc529cac7d272c5bb333d4a04fc42a35` |
| Seed 17 EMA (look 5,724) | `f7b0f0fd44e583207d880a25268141dd867f202e88a464296e0739323b53097b` |
| Seed 7 raw (look 5,480) | `2bad15338885b692b4125cdd6443982390ebb9ccf18b487710666089c28303f7` |
| Seed 17 raw (look 5,710) | `e8a8aa61471a6bf40d4543f34bf7e24908b57d81b1bb9b1e8850834a6d7e1d1c` |
| Seed 7 resumable end state (1,105,920) | `02a2725d7c4b77d2c6a0d481f3ee0186a7278915202f568932b6b2a61431674f` |
| Seed 17 resumable end state (1,105,920) | `77f14e7517a03c8a0cc3eed416c26b1fccb03bdffec98295b6fd7721582e5804` |

Intermediate resumable states at updates 898,560, 967,680 and 1,036,800 and the dense EMA and raw states (120 looks each per seed) are listed in the manifest.

| Source (`experiments/E0076/`) | SHA-256 |
| --- | --- |
| `e0076_base.py` | `99f492a3d55339c622c8253cc06a1f9d9ab84df9ffbbf06f4185da054f30b70e` |
| `build_runner.py` | `d1c514ea2eae8f02a4af3c43f2063078d9c8b36e7d4b8ac88027f3d1af14118c` |
| `run_experiment.py` | `57a1625f450303c8b6a63a291d10c44f507884b41659a23b7905459def8e8b41` |
| `e0076.py` | `94fe3395f1935a1e080faeeed32fbf60e511fd6cdafc0ff9487256decaedf058` |
| `analysis_extra.py` | `ddd8d89e11bcf7bfcb6540c45f20ed9c1461fea0d0b120f7427bf0a4a768a4ef` |
| `pipeline.py` | `2092b537933185fc71b83aaeac2aa55b3f768d1652025eb069c4e06d28410b1a` |
| `seal.py` | `7f079c2c218df63d7d451e67fcacfaa844b10c441ab1c328a242122e7435e5c6` |
| `verify_seal.py` | `d09407495e305a1fa0a6d683e829897891b06d629fa022bcc7ff497d9a4af12f` |
