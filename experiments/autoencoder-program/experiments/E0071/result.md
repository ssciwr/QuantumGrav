# E0071 the rate-0.001 lineage continued to 829,440 updates

**Decision: not promoted; valid completion.** Resuming E0070's end state for updates 552,961–829,440 at Adam 0.001 on the continuation of E0070's 12,288-graph stream changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9565918 (E0066) to 0.9607507.

- The paired gain was **+0.004159**, with a 95% interval of [0.002322, 0.006029]: positive and resolved, but below the margin.
- Both seeds were positive: +0.005159 for seed 7 and +0.003159 for seed 17.
- The gain is 0.89 bootstrap SE below the 0.005 margin, so E0071 is not promoted. The count of consecutive valid non-improvements rises from four to five.
- Against its matched reference, E0071 − E0070 is +0.001537 [−0.000028, 0.003067], both seeds positive (+0.001770 / +0.001304): unresolved. 0.9607507 is the highest candidate value in the ledger (previous highest E0070, 0.9592137).

The coordinator re-verified the manifest (458 artifacts, none bad) and recomputed the primary from the sealed grids with the bootstrap `default_rng(20261202)`; it reproduced exactly (+0.004159 [0.002322, 0.006029], SE 0.000948), and the replayed E0066 control equals its archive. The recomputed E0071 − E0070 equals the sealed value. The selections (EMA looks 3,883 and 4,243, both cutoffs 0.61) are the earliest EMA-NLL minima over the 4,321-look curves and match the sealed `summary.json` `selection_table` for both seeds.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0071 EMA (primary)** | 3,883 / 0.61 / 0.9608681 | 4,243 / 0.61 / 0.9606333 | 0.9607507 |
| E0071 raw | 4,074 / 0.56 / 0.9585480 | 4,257 / 0.56 / 0.9592964 | 0.9589222 |
| E0071 EMA, looks 0–2,880 (truncation gate; E0070's state) | 2,851 / 0.52 / 0.9590985 | 2,864 / 0.65 / 0.9593289 | 0.9592137 |
| E0071 raw, looks 0–2,880 (truncation gate; E0070's state) | 2,848 / 0.59 / 0.9569852 | 2,792 / 0.59 / 0.9559845 | 0.9564848 |
| E0066 EMA (control, locked) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |
| E0066 raw (locked) | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0066 EMA (primary)** | +0.004159 | [0.002322, 0.006029] | +0.005159 / +0.003159 |
| Primary at E0066's cutoffs (common-cutoff) | +0.003970 | [0.002187, 0.005808] | +0.005159 / +0.002781 |
| Primary, split-half, control re-calibrated | +0.005117 | [0.003224, 0.007089] | +0.007318 / +0.002917 |
| Primary, split-half, control locked | +0.003605 | [0.001765, 0.005468] | +0.005159 / +0.002052 |
| Primary, leave-one-out, control re-calibrated | +0.005026 | [0.003159, 0.006972] | +0.006991 / +0.003060 |
| Primary, leave-one-out, control locked | +0.003692 | [0.001874, 0.005546] | +0.005159 / +0.002226 |
| Raw − E0066 raw (registered) | +0.006081 | [0.003350, 0.008736] | +0.007377 / +0.004784 |
| EMA − own raw | +0.001829 | [0.000288, 0.003406] | +0.002320 / +0.001337 |
| E0066 EMA − own raw (reference) | +0.003750 | [0.002073, 0.005460] | +0.004538 / +0.002962 |
| Raw matched − shuffled | +0.8273 | [0.8190, 0.8354] | +0.8267 / +0.8280 |

Graph-paired, the primary favours the candidate on 43 of 64 graphs (per seed 43 of 64 and 37 of 64). Removing the 1, 2, 3 or 5 most favourable graphs leaves +0.003824, +0.003526, +0.003260 and +0.002805; removing the least favourable raises it to +0.004471 … +0.005204.

**Descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`, each record's EMA at its own selected looks and cutoffs).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| E0071 − E0070 (matched reference: the third 276,480 updates at 0.001) | +0.001537 | [−0.000028, 0.003067] | +0.001770 / +0.001304 | unresolved |
| E0071 − E0065 (the second and third segments together) | +0.006847 | [0.004076, 0.009713] | +0.006341 / +0.007353 | resolved |

**Fragility.** The primary is 0.89 SE below the margin, inside the registered 1-SE window. The threshold conventions split by how the control is treated: with the control re-calibrated inside each split, both conventions clear 0.005 (+0.0051, +0.0050); with the control locked, as in the primary, they fall to +0.0036 and +0.0037. The common-cutoff primary is +0.0040. The registered decision rests on the primary alone; the re-calibrated conventions do not qualify a record. The median-unbiased conditional estimate is null because the primary is below the margin.

## Reading

- **The continuation moved F1 by about the planned amount; the step over E0070 is positive on both seeds but unresolved.** The plan expected +0.001 to +0.003 over E0070 (+0.0035 to +0.0055 over E0066); the estimates, +0.0015 and +0.0042, sit inside both ranges. The step over E0070 is positive on both seeds but its interval touches zero. Under batch 15's branches neither (a) (promotion) nor (b) (E0071 − E0070 negative on both seeds) applies, so E0072 runs as written and E0073 and E0074 stay in the batch.
- **NLL kept improving, with diminishing returns.** The EMA development NLL minima were 26.72 (look 3,883) and 25.80 (look 4,243), against E0070's 27.77 and 27.33; the last-block (looks 4,200–4,320) EMA medians were 26.96 and 26.18 against E0070's 28.13 and 27.79 in its last block. The end-of-budget EMA-NLL slopes flattened to −0.26 and −0.43 nats per 100,000 updates (E0070: −0.73, −0.69), and seed 7's minimum lies 437 looks before the end (seed 17: 77). The fixed-cutoff EMA F1 slopes over looks 4,080–4,320 are +0.00009 and +0.00012 per 10,000 updates for seed 7 and +0.00001 and +0.00009 for seed 17: flat.
- **Training subset.** At the selected EMA looks the training-subset NLL (first 64 pool rows) was 24.85 and 25.22 and the train-extra-03 subset 22.25 and 22.89, against development 26.72 and 25.80; at E0070's selections they were 25.56 and 26.92, 22.73 and 23.18, against 27.77 and 27.33. The pool rows had 2,661 and 2,841 presentations here (train-extra-03 rows 1,221 and 1,401), so exposure is not equal and the gap change is not read as over-fitting. Per cover link, development NLL fell from 0.1815 and 0.1785 at E0065's end state to 0.1484 and 0.1433 at the selected states.
- **Iterate noise.** EMA − own raw fell again, to +0.0018 (E0070 +0.0027, E0066 +0.0038; differences not tested), and the raw secondary, +0.0061 [0.0034, 0.0087], is above the margin on its own mean. The raw secondary does not qualify a record.
- **Gradients.** In updates 552,961–829,440 no pre-clip gradient norm exceeded 10⁴ (maxima 2,939 and 3,199); the clip at 1,000 acted on 0.93% and 2.10% of updates, up from E0070's 0.31% and 1.05%. All values were finite.
- **Errors.** At the selected cutoffs, pooled over seeds: 1,152 missed cover links (450 blocked, 702 never proposed), 578 spacelike false proposals, 59 comparable non-cover proposals and 21,890 correct accepts, against E0066's 1,222 (492, 730), 691, 70 and 21,820. Seed 17 compares different cutoffs (0.61 against 0.59). The true-prefix minus free gap was +0.005417 [0.004194, 0.006778] against E0066's +0.005864; the paired difference, −0.000447 [−0.001307, 0.000444], is unresolved, and at E0066's cutoffs it is −0.000288 [−0.001145, 0.000592].
- **Co-adaptation.** Zero-ablations at the selected EMA states are in the sealed summary (`ablation_details`); they measure co-adaptation, not attribution.
- **Next.** E0072, the linear cool-down on E0070's 87.5% state, as registered in batch 15.

## Checks

All gates passed for both seeds; `all_checks_passed` is true, `truncation_gate_passed` is true and `qualifies` is false.

- **Loaded state.** E0070's end states (`6c76f5ea…`, `a506d69c…`) load and equal the files; Adam step counts, lr 0.001, global RNG, stream generator, permutation and position restored.
- **Stream and resume.** Resume equality (continuous against save/reload) is bitwise with the global RNG gated; the full-pool stream equals an independent regeneration; pool replays of E0065, E0066 and E0070 grids are bitwise.
- **Truncation gate.** Restricted to looks 0–2,880, the EMA and raw selections, cutoffs, checkpoints, per-graph F1 and grids equal E0070's exactly on both seeds.
- **Inherited checks.** Closure and input gate, dual checks, cache prefix and optimizer gates, post-fit identity checks for both seeds.
- **Consumed manifests.** All 32 consumed manifest digests equal the runner constants and are recorded (`manifest-digest-check.json`).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread (`pilot_test_payloads_or_scores_read: false`).

## Run and deviations

The [plan](plan.md) was pushed at launch commit `474393a` (SHA-256 `51fc83245591c6def55a25cadf00f6ad91e8e2282650700f50b4bb2079571e7a`). A fresh Claude Sonnet 5.5 worker at low effort implemented it, ran the smoke test and preflight, and launched the detached `pipeline.py`.

| Stage | Time |
| --- | ---: |
| Preflight | 340 s |
| Parallel fits | 26,722 s |
| Scoring (resume-01) | 139 s |
| Sum of stage seconds | 27,200 s |
| Wall clock since preflight start (includes the host hang) | 53,197 s |

The pre-fit projections, multiplied by 1.2, were 19,732 s and 19,758 s; the fits took 26,722 s (7.4 h), 35% above the padded projection and above the plan's 4.5 h estimate, but inside the 42,600 s run-stage budget.

**Resume deviation (judged).** Both fits finished with exit 0 at 2026-12-08T23:07Z. The score launch then failed before the interpreter started (PermissionError reading `.venv/pyvenv.cfg`); the host hung and was watchdog-reset at 05:56Z, and nothing was sealed. On the user's instruction ("rerun scoring"), `resume_pipeline.py` (`5d52b388…`) reran only select-and-score, analyse, report, seal and read-back, reusing the preflight and both fits, with every pipeline source digest unchanged. The score stage was given the unused active budget (42,600 s minus recorded stage seconds) instead of the wall-clock deadline, which the hang had exhausted. Selection and scoring are deterministic functions of the sealed curves and checkpoints, no state was refit, and the coordinator's independent recomputation matches, so the deviation does not touch the evidence; the record is valid. The first seal of the resume refused `repair-log.json` because it was one object rather than a list; it was rewritten by hand as a one-entry list, with an empty `launch_dirs` key and a `note` added, and the seal rerun alone. Prior failure files are in `attempt-01/prior-failure-01/`. `scientific_protocol_deviations` is empty.

**Provenance item (resolved by the batch-15 review).** The sealed `repair-log.json` names `resume_pipeline.py` with SHA-256 `5d52b388…`, but the copy committed at `83f31e1` hashes to `8381efb93…`, and the archive holds no copy of the script. The batch-15 review established which version ran: reverting three edits in the committed copy (`json.dumps([repair], …)` back to `json.dumps(repair, …)`, the comment line above it, and the `'launch_dirs': []` entry) reproduces `5d52b388…` byte for byte. The edits change only the repair-log format that the seal-only rerun needed; the hand-rewritten sealed log also gained the `launch_dirs` and `note` keys. The scored sources the script invoked (`run_experiment.py`, `pipeline.py`, `seal.py`, `verify_seal.py`, `analysis_extra.py`) match their sealed digests, and the coordinator's recomputation from the sealed grids reproduces the primary and the E0070 contrast exactly, so the decision does not depend on the script.

Worker pre-launch deviations, all non-evidential: a placeholder generator is constructed before the loaded state overwrites it (restore checks gate on equality); `CLIP_CTL=10` remains only as a historical assertion; an unused `control=True` path remains; the resume-gate scratch state stays at `preflight/{seed}/resume_gate_state_96.pt`; the smoke seal and verify stdout files sit outside the smoke manifest; the E0067 and E0068 manifests remain consumed though no E0067 trace is used. `pipeline-status.json` and `pipeline.log` are excluded from the sealed manifest because they change after sealing.

## Archive

The coordinator re-verified `E0071/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426`.
- It covers 458 artifacts totalling 297,758,671 bytes, all verified.
- Its base and launch commits are both `474393aafd67b4d203d2b78ca6cc88faefcdaf7f`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 3,883) | `f2cc11a0bec31c98594821c739c4dfcd1944706b3c52a9d4db01be4ba93e1392` |
| Seed 17 EMA (look 4,243) | `dea5936596137992ee6871b2119a06634c88b00b1159be4ce885df4c0e76c502` |
| Seed 7 raw (look 4,074) | `d2c92d3ce1702bd218e0b139fd645528e58ad32bccfe1b106321e267a4c9b1f4` |
| Seed 17 raw (look 4,257) | `7b05d43f8e1daf72969e48f46282a0471b4d1b8fa65dc0524caff3783270e743` |

| Resumable state | Seed 7 | Seed 17 |
| --- | --- | --- |
| Update 622,080 | `339a647b3e256d31a189952fca212ccbcc89cf89812b1d47d6e028baa77326d2` | `a38b86d7328352030cd574c581c843e7208f53eb511633bf632a0d4e628bbaa8` |
| Update 725,760 | `8ac100c10f2f931f8c5187819f69a95897f168cc1550274a1d88f269f2c8e437` | `3c93909aff3c4ae843de38328f0b980b3f3fa4d702ecbf78711b596845b8e0a9` |
| Update 760,320 | `917c6c0f44ac41c47da6b16f3823e6b8ddbb241fe832be14f22950d094ccbd71` | `87299c82791ca0908728aacecad25e0965ece70e137c78484a5268f17cfe79a3` |
| Update 829,440 (end) | `d3a895ba981b6bcf4b364cbf04aa0c10dacd8cabf37a7e2290e727b627299e3a` | `c1eb42ecc1c2fab21e54a2da76be99331419c5d239443f073b44e825895cc1cf` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `a500c7d9ce314e5dc708df1a8130af3bccf2a6e101b49da54ea867a1e8e74cd5` |
| `launch.py` | `7476427754a09b751d0167ea79cdb0a59d9cc6941fbf3e9abd7cc81690bcd4cd` |
| `seal.py` | `d676221efbfd29002cf2f7bd970b9d44b8eac06f584cac0bd3f2e1a6d74ecbf7` |
| `verify_seal.py` | `082bdd114965410f469a1a46b61e5105c904bc422ee48431574c50ec2847b377` |
| `analysis_extra.py` | `d63b80aeecff0b2b9ba92e4c23e6ef85c499836c07114122b2cff3221bc31471` |
| `pipeline.py` | `7c35a69a9c6d26f97ebd78b50956b614462e5822a535be2d9678d3285ba219b9` |
| `resume_pipeline.py` | `5d52b388109138c6727059f402964b73c4970df30ca6770359c9abf5d99321c6` |
| `build_runner.py` | `cce7d20b0ee9124712a7251119b97e2aea34d5b9a10ffdd9f4e0f8a24f5ce8a7` |
| `check_digests.py` | `e180caed3cb43efc8426dddaa513ed57f4e97c8ca68f89d3eda6d45ce48e114e` |
