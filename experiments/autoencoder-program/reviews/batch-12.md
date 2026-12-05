# Batch 12 review: E0056–E0060

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0056–E0060 and A0001 at `15e2a667781245ad5ec1817ef93fa35f4f4669fb`, which equals `origin/autoencoder-audit-fixes`. It wrote no files and ran no state-changing commands; every computation read the sealed archive. It did not touch `analysis/`, read no pilot test payloads, test scores or confirmation data, and used no A0001 number to assess any batch-12 record. The coordinator applied the required text corrections below in the commit that published this review.

## Verdict per record

| Record | Verdict | Primary, recomputed | Count |
| --- | --- | --- | ---: |
| E0056 | **Cleared with text corrections.** Valid non-improvement, correctly left out of Q | −0.000560 [−0.003335, 0.002272], −0.002024 / +0.000905 | 1 |
| E0057 | **Cleared with text corrections.** Valid non-improvement, correctly left out of Q | −0.010786 [−0.015063, −0.006636], −0.008902 / −0.012671 | 2 |
| E0058 | **Cleared with text corrections.** Valid promotion under the registered rule. The direction is robust; whether the effect reaches 0.005 is not established | +0.005473 [0.002190, 0.008697], +0.006574 / +0.004373 | 0 |
| E0059 | **Cleared with text corrections.** Valid non-improvement. The empty-Q rule, prefix gate and truncation gate were applied as registered. Its claim that the cross-fits were missing was wrong | +0.003096 [0.000910, 0.005456], +0.002870 / +0.003323 | 1 |
| E0060 | **Cleared with text corrections.** A valid single-factor record under its validity rule | −0.000042 [−0.000995, 0.000946], −0.000040 / −0.000043 | 2 |

- **Incumbent.** E0058 EMA at 0.9503455 (seed 7 look 1439 cutoff 0.52 `512b18fc…`; seed 17 look 1376 cutoff 0.58 `2d8ff0ef…`). The count is 2 after E0060. E0059's states (EMA 0.9534420) are not the incumbent. No refit or rerun is needed and nothing blocks the next step.
- **Leakage.** None found. E0056's closure comes from the encoder's own input and passed the Warshall gate on every graph. E0057–E0060 add no data path. Checkpoints are selected on development NLL only, every argmin is unique, and F1 enters only cutoff calibration and descriptive curves. The training-subset NLL is never used for selection. All five `deviations.json` record `pilot_test_payloads_or_scores_read: false` and `confirmation_work: false`. No batch-12 code or command references `data/audit-01` or A0001.
- **Registration.** The batch-12 rules were committed at `d978078` before the first batch-12 archive file, with an empty diff to HEAD. Every plan SHA-256 equals the sealed `plan_sha256`. E0060 was registered before E0059's real preflight.

## Recomputations

Every primary, registered secondary, interaction and cross-fit (both conventions) reproduced to six decimals from the sealed grids. Copied controls are bit-equal to their source archives. All six manifests and A0001's match; 1,611 files and 1,373,970,933 bytes re-hash cleanly.

Graphs favouring the candidate: E0056 28 of 64, E0057 18, E0058 47 (one tie), E0059 42, E0060 23.

| Record | Split-half, control re-calibrated | Split-half, locked | Leave-one-out, re-calibrated | Leave-one-out, locked |
| --- | --- | --- | --- | --- |
| E0056 | +0.000614 | −0.000560 | +0.000477 | −0.000723 |
| E0057 | −0.010151 | −0.011325 | −0.010920 | −0.012120 |
| E0058 | +0.005513 | +0.004339 | +0.005915 | +0.004715 |
| E0059 | +0.003691 | +0.002556 | +0.003475 | +0.002716 |
| E0060 | +0.000565 | −0.000570 | +0.000386 | −0.000372 |

The raw secondaries of E0058 (control locked) and E0059 (all variants) do not survive cross-fitting.

**Prefix gates.** Independently checked and genuinely bitwise: E0059 against E0058 over the first 276,480 trace entries, the orientation log, EMA and raw NLL and raw-state SHA-256 at all 1,441 looks; E0059's truncation-arm checkpoint files and grids are byte-identical to E0058's. E0057's looks 0–720 equal E0051's even looks.

**Score-stage repairs.** The evidence is intact and the fits were untouched. E0059's fit ran from snapshot `ccf59f82…`; the accepted score's runner `10364a9f…` differs only in the `trj()` norm-summary helper. All checkpoints were written before either score launch. The failed launch's seed-7 grids are byte-identical to the retry's for all six arms. E0060's failed launch differs only in selecting E0059's `-score-retry-02` files. Both failures are preserved in `repair-log.json`.

**Concurrency.** A0001 ran during E0058's fit; E0059 later replayed E0058's 1,440 looks bitwise while running alone, so E0058 was unaffected.

**Clip.** On every update of E0055–E0059 the pre-clip norm exceeded 10 (minimum 182–245, median 435–700, median clip coefficient 0.014–0.023). In E0058, 0.4% of updates exceeded 1,000: 22–25% of the first 1,920 and 0.25% thereafter.

**Free versus true-prefix gap.** E0048 0.0102, E0051 0.0081, E0055 0.0075, E0058 0.007184 [0.005798, 0.008650], E0059 0.006641 [0.005397, 0.007917], E0060's 0.999 states 0.006599, E0057 (no branch) 0.008868. It shrinks as fit improves.

### The E0058 promotion

The rule was applied as registered: pre-registered factor, plan before archive, bitwise start identity, update-1 gradients equal with step ratios 1.99990–2.00001, full trace equal, mean ≥ 0.005, both seeds positive, lower bound > 0. The E0057 manifest gap was resolved by verifying its recorded digest: benign, but the third time a worker resolved a plan gap itself.

It is sound under the rule; the size is fragile.

| Measure | E0058 |
| --- | --- |
| Bootstrap SE | 0.00167 |
| Distance above the margin | 0.28 SE (E0055 3.84, E0051 2.04) |
| Jackknife range | [0.005003, 0.006278] |
| Without the 1 / 2 / 3 / 5 most favourable graphs | 0.005003 / 0.004548 / 0.004155 / 0.003378 |
| Median and 10%-trimmed mean of per-graph deltas | +0.005734 / +0.005817 |
| Split halves (20261204) | 0.004430 / 0.006517 |
| Seed 17 alone | +0.004373 [−0.000130, 0.008721] |
| Candidate cutoff −2, −1, +1, +2 steps | +0.004524, +0.005099, +0.005312, +0.005025 |
| Candidate at the control's cutoffs | +0.004905 |
| Same-cutoff difference over 0.50–0.66 | all positive in both seeds |
| Median-unbiased estimate conditional on clearing 0.005 | about +0.0018, conditional 95% [−0.016, +0.008] |
| Look-to-look SD of EMA F1 near the selected looks | 0.0003–0.0005 per seed |

E0059's per-graph step anti-correlates with E0058's (r = −0.26), suggesting per-graph state noise in E0058's selected states. The control-locked cross-fits remove the candidate's cutoff optimism but keep the control's; the symmetric pair is the like-for-like reading. Under the no-re-adjudication clause the promotion stands; the record should not imply the rate effect is established at 0.005 or more. No unfair comparison was found. E0058 re-tested E0053's near-miss, which adds mild multiplicity but breaches no rule.

### E0059 and E0060 rules

Q was empty and computed as written. E0059 is E0058's recipe at 552,960 updates, with both gates passing bitwise. E0060 is valid because the prefix replay holds. Its 0.999 minima at looks 1439 and 1440 are inherent to the matched-budget design. Counting E0060 as its own record moves toward the stop rule, the conservative direction.

### A0001

Kept out of selection: E0058's decision was mechanical, E0059's and E0060's content was fixed by the rule registered before A0001 existed, and no batch-12 code reads its data. Its text overstated some points (Finding 4).

## Findings (none blocking)

1. **Medium.** E0059's text wrongly said its cross-fits were missing; they are sealed under `descriptive_selection_corrected`. Its raw secondary does not survive cross-fitting.
2. **Medium.** E0058's narrowness was reported one-sidedly: only the control-locked cross-fits, without the symmetric ones, the jackknife, the single-seed interval or the conditional estimate.
3. **Medium.** Several conclusions went beyond the evidence: E0059's "budget lever close to exhausted… a quarter of E0055's step" (not like for like: different rate and budget range); E0060's "averaging horizon is not a lever" (only two decays tested); E0056's "adds nothing beyond the global block" (mechanism untested); E0057's "fitting, not a gap" (like for like the gap widens 0.6–1.7 nats) and "a third to a fifth of E0055's slope" (different cutoffs; seed 17 not lower over 1,200–1,440); E0057's interaction needs scoping (finer look grid at 138k, all cells at rate 0.001); E0058's subset-NLL references are not the control, and part of its gain is speed.
4. **Low.** A0001: "the incumbent's level holds" (E0058 was not audited); "not borne out for E0055" overstates (the development mean's ±0.005 interval is shared, and B0000 also lost 0.0063); the larger E0055 − E0051 audit step is the same observation as E0051's shortfall.
5. **Low.** Provenance: E0059 lacked its fitted runner and checkpoint digests and printed 0.9534419 for 0.9534420; E0060 lacked its checkpoint digests and some plan-required outputs (gap, cross-fits) in its text.
6. **Info.** Clipping on every update equalises batch weights; at rate 0.002 the early maximum pre-clip norm rose to 254,060 (E0055 16,299).
7. **Info.** About 61 records have now been scored on the same 64 development graphs. Per-graph step correlations are small and no graph is at the ceiling (E0058 0.905–0.993). E0058 is the smallest promotion margin since the EMA amendment.

## Required text corrections

All applied by the coordinator in the publishing commit: `E0056/result.md` (reading), `E0057/result.md` (slopes, interaction scope, NLL reading), `E0058/result.md` (narrowness paragraph, fitting paragraph), `E0059/result.md` (mean 0.9534420, cross-fits replacing the omission note, budget reading, deviation list, checkpoint digests and fitted runner `ccf59f8269063c7aaab4049ce2d1deabf3f1251a2cd78cba4184fd3760b5bede`), `E0060/result.md` (cross-fits and gap, horizon wording, 0.999 checkpoint digests), `audit/A0001/result.md` (scope of the finding, optimism reading, dependence note) and the ledger rows and narrative.

## Recommendations

- **Standing addition.** When a promotion lands within 1 SE of the margin, report the jackknife minimum, leave-k-out, per-seed intervals, both cross-fit conventions and the conditional estimate.
- **Coordinator check.** Check any "missing" claim against the sealed summary keys before publishing.
- **Optional, for the user at the C0002 freeze.** Add E0055 EMA as a frozen comparator so the narrow rate step is checked once on fresh graphs. This is not selection.
- **Batch 13.** The ranked follow-ups and closing rule are registered in [proposals/batch-13.md](../proposals/batch-13.md).

**Not recommended now:** exposure-bias training (gap 0.0066, below 0.01 and shrinking; do not relax the condition); data scale (E0054 null; the subset–development gap did not widen from 276k to 553k updates); a 4× budget (expected mostly E0059's non-qualifying step); further EMA variants; the user-deferred latent-bottleneck track; a third-seed replication of E0058 (cannot re-adjudicate).
