# Independent review of E0021–E0025

A fresh Claude Opus 5.5 reviewer at xhigh effort inspected the published code, launch snapshots and external archives under a read-only assignment. It fitted and calibrated nothing, and used only read-only Python on saved JSON, covers and checkpoints.

**All five records clear review. There are no blocking findings.**

- E0023 remains incumbent at 0.8588785 development F1.
- The consecutive valid non-improvement count is 2 after E0025.
- All evidence is development evidence on the adaptively reused 64-graph fold. Fresh confirmation (C0002) remains pending.

| Record | Publication | Verdict | Primary paired contrast and 95% interval |
| --- | --- | --- | --- |
| E0021 | `923205b` (plan `3c7034a`, amendment `04e4674`) | Valid non-improvement | +0.0045677 [0.0022849, 0.0069307] vs E0019 |
| E0022 | `39a6567` (plan `1a3b03f`) | Valid non-improvement. Its own block was null | +0.0049031 [0.0019444, 0.0079086] vs E0019 |
| E0023 | `da155b5` (plan `e3b7ed1`) | Valid cumulative promotion. EMA attribution not established | +0.0063169 [0.0035725, 0.0090202] vs E0019 |
| E0024 | `03a3d5c` (plan `26c5d65`) | Valid non-improvement | +0.0009408 [−0.0003092, 0.0022100] vs E0023 |
| E0025 | `18aed2e` (plan `efcba11`) | Valid non-improvement. The budget helped, and EMA tied raw selection | +0.0040413 [0.0019085, 0.0062103] vs E0023 |

## Verified

- **Archives.** All five manifest digests match the ledger. All 260 listed artifacts were read back by size and SHA-256, with no unlisted or missing files.
- **Launch bytes.** The launch copies of the plan, amendment, runner, launch script and sealer are byte-identical to the committed files. The launch HEADs are `04e4674`, `1a3b03f`, `e3b7ed1`, `26c5d65` and `efcba11`. Each plan commit adds only its plan.
- **Results against the data.** Per-graph F1 was recomputed from every saved matched and shuffled cover against the development targets. It reproduces `per_graph.json` and every arm mean. Every paired mean, seed delta and interval reproduces bit-exactly. The result tables agree with `summary.json`.
- **Covers.** All covers are valid ordered reductions, with zero exact matches.
- **Reference arms.** These were neither refit nor recalibrated. Their matched covers are byte-identical to the source experiments' archived covers.
- **Split and data access.**
  - Every cohort equals B0000's, and train and development are disjoint by fingerprint and source group.
  - Test payloads are skipped, never read.
  - No runner references a test fold or a confirmation cohort.
  - `C0001/attempt-01/` is still empty and `C0001/preflight-01` is unchanged.
- **Information boundary.** Free decoding calls `rollout(model, model.residual(codes), threshold)` with no target argument. Development targets enter only through the NLL used for checkpoint selection and the F1 used for threshold calibration.
- **Selection.** Each selected epoch is the earliest argmin of its own archived curve, and each threshold is the lowest maximizer of its archived sweep. Selected-state callback errors are 0.0.

## Specific findings

### E0023 promotion

The EMA implementation is correct.

- Updates are lazy, using the parameters after each step. Exactly 720 updates were applied, over the 15 trainable tensors only.
- The in-place swap and restore do not touch Adam or the generator.
- The trajectory is bit-identical to E0022's in its trace and train-NLL column. Raw-state hashes match E0022's checkpoints only at epochs 37 and 56.

Selection was fair: one trajectory, two selections, the same rules.

**Threshold robustness.**

- At every common threshold from 0.40 to 0.75, E0023 beats E0019 in both seeds, by at least +0.00588 for seed 7 and +0.00433 for seed 17.
- Per graph, E0023 wins 46 and loses 18 against E0019.
- The bootstrap probability that the gain is at least 0.005 is 0.83.

The promotion meets the rule and matches the E0016, E0017 and E0019 precedents. It establishes a **cumulative-budget gain selected through an EMA, not an averaging effect.** EMA over raw was +0.0014139 in E0023, +0.0005789 in E0024 and −0.0000374 in E0025. Every interval spans zero, and E0024 and E0025 share their first 60 epochs.

### Reimplemented closures

The reimplemented `create`, `train_batch` and `validation` are faithful.

- They use E0019's hash-locked residual installers and the same loss algebra as E0019 and E0020.
- The cached teacher-forced base logits depend only on non-trainable tensors. These are bit-identical to E0019's in all 18 lineage checkpoints the reviewer loaded, so the caches are exact.
- The substitute checks are equivalent in substance:
  - the cache assertion at construction;
  - 0.0 callback-versus-original error;
  - `verify_nll`;
  - fit's frozen-state assertion.
- Omitting `verify_cached` is a non-blocking plan deviation.

### E0025 epoch override

- `e0002.EPOCHS` affects only fit's epoch loop and its trace-length assertion. Adam is created once and there is no scheduler.
- Nested identity was independently verified: the first 720 batches, the EMA and raw curves, and the per-epoch raw hashes for epochs 0–60 all equal E0024's.

### Retained updates

- **Raw chains:** the fields are correct.
- **EMA states:** the fields count updates executed before the selected epoch. E0023 disclosed this.
- **E0025's candidate:** it executed 4,044 (seed 7) and 4,248 (seed 17) updates since E0019, of 4,320 planned.

## Non-blocking findings and coordinator disposition

1. **The target-substitution claim is overstated.** E0021–E0025 hard-code `target_substitution_predictions_unchanged: True` after replaying `rollout` on identical inputs. Unlike E0019, they never score against altered targets. The property holds by static trace, since `rollout` has no target input.
   - *Disposition:* annotated in each result as "rollout replay determinism; target-free by static trace". Future runners restore E0019's altered-target assertion, starting with E0026.
2. **No explicit frozen-tensor check.**
   - *Disposition:* future runners assert that every loaded state's non-trainable tensors equal the cache-building model's, starting with E0026.
3. **Mislabeled E0023 preflight field.** `epoch_zero_callback_max_abs_error` (6.2458 and 10.9640) was computed against the E0022 state. The governing assertion used the correct start state and passed.
   - *Disposition:* annotated in E0023's result.
4. **Wrong ID in E0024's summary.** `summary.json` says `experiment_id` E0023, while its manifest and path say E0024.
   - *Disposition:* annotated in E0024's result. E0025 is correct.
5. **E0023 wording.** The three blocks since E0019 are the E0020 control, E0021 and E0022 blocks (2,160 updates), with averaging over the third.
   - *Disposition:* corrected in E0023's result. The ledger row now reads "Promoted cumulative continuation, EMA-selected. The averaging's contribution is not established".
6. **Repeated data order.** Every 60-epoch block replays the same 720-batch order per seed and resets Adam.
   - *Disposition:* future budget experiments use uninterrupted fits.
7. **Cumulative promotions can ratchet.** Sub-threshold budget steps against a fixed incumbent can reset the counter through budget alone.
   - *Disposition:* every budget-only extension reports its incremental step and an equal-budget control.
8. **Cosmetic issues:**
   - copied probe file names;
   - the E0023 trace JSON lacks the `matches_*` key;
   - E0021's plan names the old worker and worktree, which the amendment covers;
   - E0022's `failed-preflight-1` stopped before fitting.
   - *Disposition:* no action needed.

## Next experiments, in priority order

1. **E0026: cosine learning-rate annealing.** Run E0025's single 180-epoch fit from E0023 at equal budget, with E0025's raw arm as the equal-budget control.
2. **E0027: a 360-epoch extension.** Epochs 0–180 must stay bit-identical to E0025. Its form depends on E0026.
3. **A frozen-weight threshold-optimism diagnostic.** Calibrate on half of the development set and score on the other half, both ways, for the E0019, E0023 and E0025 states. This informs the C0002 freeze.

Keep the EMA as a free secondary selection, not the primary rule.
