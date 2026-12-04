# Batch 11 review: E0051–E0055

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0051–E0055 at `87839a0e8cb8d570267b8eaa92ed4aaa27d76160`, which equals `origin/autoencoder-audit-fixes`. It wrote no files, ran no state-changing commands, did not touch `analysis/`, and read no pilot test payloads, test scores or confirmation data. The coordinator applied the required text corrections below in the same commit that published this review.

## Verdict per record

| Record | Verdict | Primary, recomputed | Count |
| --- | --- | --- | ---: |
| E0051 | **Cleared with text corrections.** Valid promotion over E0048 EMA | +0.008752 [0.005230, 0.012260], seeds +0.008132 / +0.009372 | 0 |
| E0052 | **Cleared.** Valid non-improvement; it correctly enters Q | +0.003082 [0.000318, 0.005889], +0.001963 / +0.004202 | 1 |
| E0053 | **Cleared with text corrections.** Valid non-improvement; correctly left out of Q | +0.002566 [−0.000277, 0.005389], −0.000011 / +0.005143 | 2 |
| E0054 | **Cleared with text corrections.** Valid non-improvement; the plan's arithmetic error is accepted | −0.001545 [−0.003800, 0.000683], −0.000206 / −0.002885 | 3 |
| E0055 | **Cleared with text corrections.** Valid promotion; two factors changed together under the pre-registered rule | +0.013588 [0.009118, 0.017797], +0.011044 / +0.016132 | 0 |

- **Incumbent.** E0055 EMA at 0.9448721. No refit or rerun is needed, and nothing found blocks a decision.
- **Leakage.** None found:
  - The global block (`E0051/run_experiment.py:107-142`) computes the closure from the encoder's own children matrix. The closure gate checks it against an independent Warshall closure on every pool, dual and development graph.
  - The pair-scorer branch (`E0055/run_experiment.py:161-174`) reads only per-atom codes.
  - Checkpoints are chosen on EMA development NLL. Each selected look is the unique earliest minimum of its sealed curve. F1 enters only the registered cutoff calibration and the descriptive curves.
  - `read_pilot` reads the test IDs only for the disjointness check (`baseline/run.py:66`). All five `deviations.json` files record `pilot_test_payloads_or_scores_read: false` and `confirmation_work: false`.
- **EMA-primary amendment.** It was applied as registered: committed at `c3126e6` (10:37:44Z), before the proposal and before any plan. Every record judges the EMA arm against the incumbent's locked EMA states and reports raw minus raw as a secondary.
  - The amendment decided nothing in batch 11. Under the raw arm, E0051 and E0055 also qualify, and E0052–E0054 also miss.
  - Q would be identical under the raw arm. E0052's raw seed deltas are +0.001398 / +0.006859. E0053's are −0.000143 / +0.002980.

## Recomputations

**Method.** Contrasts were recomputed from the sealed grids with `.venv/bin/python -B`:
- each grid is 64×99; E0052's 99×64 grids were transposed;
- the cutoff is the argmax of column means over 0.01–0.99, ties to the lowest. Every argmax was unique;
- controls are read at their locked cutoffs;
- seed differences are averaged within each graph;
- the bootstrap uses `default_rng(20261202)` with 10,000 draws of `integers(0,64,64)` and percentiles at 2.5 and 97.5.

**Reproduced exactly (six decimals).** Every primary and registered secondary in the five result files:

| Contrast | Mean [95% interval] | Graphs favouring (of 64) |
| --- | --- | --- |
| E0051 raw − E0048 raw | +0.008191 [0.004144, 0.012261] | 42 |
| E0051 EMA − E0050 EMA | +0.008528 [0.004677, 0.012490] | 47 |
| E0052 raw − E0051 raw | +0.004129 [0.001328, 0.006962] | — |
| E0053 EMA − own raw | +0.004397 [0.002369, 0.006619] | — |
| E0054 raw − E0051 raw | −0.000711 [−0.003922, 0.002540] | — |
| E0055 raw − E0051 raw | +0.014984 [0.009766, 0.019902] | — |
| E0055 truncation − E0051 EMA | +0.003082 [0.000318, 0.005889] | — |
| E0055 EMA − truncation, and EMA − E0052 EMA | +0.010506 [0.006755, 0.014212] | 48 |
| E0055 EMA − own raw | +0.001853 [0.000190, 0.003563] | — |

The two primaries are favoured by 47/64 graphs (E0051) and 49/64 graphs (E0055).

**Selection.** The earliest EMA-NLL minima are unique and match the records:

| Record | Seed 7 look | Seed 17 look |
| --- | ---: | ---: |
| E0051 | 1419 | 1417 |
| E0052 | 1438 | 1434 |
| E0053 | 1355 | 1440 |
| E0054 | 1430 | 1434 |
| E0055 | 1435 | 1434 |

E0055's raw argmins are 1420 and 1371, and its truncation argmins over looks 0–720 are 719 and 717.

**Copied controls.** Every copied control grid is bit-equal to its source archive:
- E0048 EMA and raw, and E0050 EMA, inside E0051;
- E0051 EMA and raw inside E0052, E0053, E0054 and E0055;
- E0052 EMA inside E0055.

**Prefix gates and trajectories.** All checked independently, and all bitwise:
- **Batch traces.** E0055's first 138,240 updates equal E0052's trace, and so do its O/D logs. The E0052, E0051 and E0048 traces are all equal.
- **Looks 0–720 of E0055.** Raw NLL, EMA NLL and per-look raw-state hashes equal E0052's looks 0, 2, …, 1,440.
- **Truncation checkpoints.** All 34 tensors equal E0052's EMA checkpoints, and the grids are equal. The file hashes differ only because the `epoch` field reads 719/717 against 1438/1434.

**Cross-fit convention.** The split-half and leave-one-out rows in the results also re-fit the locked control's cutoff (`E0055/run_experiment.py:1272-1275`). With that convention they reproduce exactly:

| Record | Split-half | Leave-one-out |
| --- | --- | --- |
| E0055 | +0.013043 | +0.012515 |
| E0051 | +0.010493 | +0.008939 |

With the control's cutoff locked instead:

| Record | Split-half | Leave-one-out |
| --- | --- | --- |
| E0055 | +0.012414 [0.007783, 0.016853] | +0.012388 [0.007775, 0.016693] |
| E0051 | +0.008123 [0.004514, 0.011688] | +0.008625 [0.005143, 0.012102] |

Both promotions pass under either convention.

**Robustness of the promotions.**

| | E0055 | E0051 |
| --- | --- | --- |
| Jackknife range | [0.013090, 0.014380] | [0.008276, 0.009355] |
| Without the 3 most favourable graphs | +0.012128 | +0.007347 |
| Without the 5 most favourable graphs | +0.011180 | +0.006506 |
| Split halves | +0.015260 / +0.011916 | +0.007762 / +0.009743 |
| SE | 0.00224 | 0.00184 |
| Distance above the 0.005 bar | 3.84 SE | 2.04 SE |
| Median-unbiased estimate | 0.013588 | 0.008701 |

So winner's-curse truncation is negligible for both.

**E0055 manifest.** SHA-256 `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` is verified.

**Archives.**
- All five manifests match the recorded digests: `abc7f0e9…`, `c0d26019…`, `2bf7c473…`, `d9ce3675…` and `c188ffec…`.
- All 1,533 listed files re-hash cleanly, 853,652,150 bytes in total, with none unlisted or missing:

  | Record | Files | Bytes |
  | --- | ---: | ---: |
  | E0051 | 320 | 146,925,269 |
  | E0052 | 305 | 143,713,173 |
  | E0053 | 279 | 142,927,381 |
  | E0054 | 279 | 145,240,708 |
  | E0055 | 350 | 274,845,619 |

- The sealed `plan_sha256` equals the plan at its registration commit and at HEAD for all five.
- All 100 launch snapshots are byte-identical to the committed sources.
- All boolean gate checks are true: 140, 160, 154, 148 and 190 per record.
- The failed smoke launch directories are preserved, and every smoke JSON carries `non_evidential`.

**Timeline (Z).** Each plan was committed before its first archive file:

| Record | Plan committed | First archive file (smoke) | Real preflight |
| --- | --- | --- | --- |
| E0051 | 10:53:05 | 11:01:19 | 11:06:43 |
| E0052 | 12:12:05 | 12:19:22 | 12:26:47 |
| E0053 | 14:17:14 | 14:20:59 | 14:25:23 |
| E0054 | 15:35:52 | 15:39:27 | 15:48:08 |
| E0055 | 16:57:30 | 17:04:28 | 17:09:52 |

The proposal was committed at 10:44:28Z.

**Diagnostics.**
- **E0055 free versus true-prefix gap.** +0.007487 [0.006070, 0.008979]; the seeds give +0.007415 and +0.007560.
- **E0055 taxonomy.** Pooled: 1,561 misses, of which 918 were never proposed; 882 spacelike false proposals; 21,481 correct accepts at a median margin of 4.628. All as reported.

### The E0055 questions

1. **Was the rule applied as registered?** Yes.
   - The proposal text (`proposals/batch-11-12.md:114-121`) was committed at `5f35a89`, before any batch-11 plan or run. Its diff to HEAD is empty.
   - Q was computed exactly as written. E0053 is excluded by a seed-7 delta of −0.000011, applied without discretion.
   - The plan (`E0055/plan.md:34`) changes "the incumbent's even looks" to "E0052's even looks". This is a mechanical consequence of adding Q's factor. It was made at registration, before launch, and it touches only a gate.
2. **Is promotion valid with two factors changed?** Yes under the rule. It was pre-registered, and E0038, E0044 and E0048 are precedents.
   - The second-half step alone, +0.010506 [0.006755, 0.014212] with both seeds positive, clears the margin. So the promotion does not depend on E0052's small and selection-exposed +0.0031.
   - The graph-level correlation between the two steps is −0.14.
3. **Attribution.** It is a sequential split, not an attribution (Finding 1).
4. **Prefix gates.** They are genuinely bitwise; see above.
5. **Compute.** The comparison is not compute-matched and the record does not say so (Finding 1).

## Findings (by severity; none blocking)

1. **Medium: E0055's attribution is presented as decisive, and its compute is not stated.**
   - The text says "the branch accounts for +0.0031… The budget is again the dominant lever" (`E0055/result.md:38`), and the ledger row repeats the split (`README.md:62`).
   - The split follows one path only, branch first and then budget. The branch's value at 276,480 updates, the budget step without the branch, and their interaction are all unmeasured. Batches 09 and 10 both found positive capacity × budget interactions of about +0.0036.
   - The branch raises the cost per update by about 1.5 times. E0055 used 2 times E0051's updates and 3.05 times its fit time per seed (10,582 against 3,473 s; `run_clock.json`). Neither result.md nor the ledger stated this. The recipe now carries a factor whose cost competes directly with budget under the time cap.
2. **Medium: overfitting is inferred from the running training loss against development NLL.**
   - The claims are in `E0054/result.md:36` ("no overfitting for more data to cure") and `E0055/result.md:40` ("still no sign of overfitting").
   - The running loss is not comparable with development NLL: it is a mean over moving raw iterates; half of its passes are dual-oriented; and in E0055 it is compared with the EMA development NLL (38.56) rather than the raw value (41.99).
   - The like-for-like trend points the other way. In E0055, training loss minus raw development NLL shrank:

     | Looks | Seed 7 | Seed 17 |
     | --- | ---: | ---: |
     | 300–360 | 4.15 | 3.02 |
     | 660–720 | 2.83 | 1.76 |
     | 1,320–1,440 | 0.86 | 1.36 |

   - E0054 shows that E0051 fits its repeated pool graphs 0.65 and 0.98 nats better than when exposure is halved, while development NLL is unchanged.
   - This does not affect any decision. It does matter for the next budget doubling.
3. **Low: E0054's plan arithmetic error, and the stop rule not followed.**
   - The plan halves the exposure counts (`E0054/plan.md:22-23` and `:113`, "90 per orientation").
   - The worker implemented and checked the correct counts (360 passes, each covering all 12,288 rows) without stopping, despite `plan.md:83`. The deviation was written only at seal time (`protocol-deviations.json`, mtime 16:54:55Z, after the fit).
   - Accepting the record is sound, because the stream fixes the counts and only one reading exists.
   - This is the second time after E0047 that a worker resolved a plan inconsistency itself. The coordinator should check plan arithmetic (updates × 32 / pool = presentations), and workers must stop.
4. **Low: E0051 overstatements** (`E0051/result.md:41, 47, 86`; `README.md:58`).
   - "Largest single-factor gain since E0038" is wrong. E0038 changed two factors at +0.0080, and the correct reference is E0033 at +0.011866.
   - "Matched added capacity" is approximate: 3,360 against 3,072 new values.
   - "The largest NLL change in the program" is contradicted by batch 10. E0048 − E0046 gave −6.02 for seed 7, against E0051's raw −4.63.
   - The sentence that "answers" E0049 overreaches. Margins at the 25th percentile are 0.39–0.57. The beam was never measured on these margins, and the taxonomy used E0048's EMA states while E0049 decoded its raw states.
5. **Low: E0054's claims about pool history are overgeneralised** (`E0054/result.md:36`, `README.md:61`).
   - E0039's registered contrast changed pool and budget together. Its fixed-budget reading is E0039 − E0041.
   - E0040 − E0038 (+0.0012) is omitted.
   - E0033 (384 to 3,072 graphs, +0.0119 at a fixed budget) contradicts an unqualified "data is not the constraint".
6. **Low: the cross-fit convention is undocumented.** The split-half and leave-one-out rows re-calibrate the control too. The values under both conventions are given above.
7. **Low: stale ledger text.**
   - `README.md:97` ("the next doubling is likely to be worth much less") is superseded by E0055.
   - `README.md:96` does not record E0055's gap for the E0059 condition.
8. **Info: E0053.**
   - "Largest in the program so far" (`E0053/result.md:33`) is verified only for E0033–E0055. The values are 0.0002–0.0033, except E0053's 0.0044.
   - The runner was built from E0052's runner (`result.md:92`). That is acceptable, because the bitwise start, update-1 and full-trace gates confirm E0051's architecture with only the rate changed.
9. **Development-set reuse.**
   - **Extent.** 56 records have been scored on the same 64 graphs, with 19 promotions. The E0051 taxonomy on those graphs informed E0052's rationale.
   - **This batch is robust.** Successive gains are not concentrating on the same graphs: the correlation between E0051's and E0055's per-graph steps is −0.23. No graph is at the ceiling: per-graph seed-mean F1 ranges from 0.893 to 0.985. The only decision that rested on a small effect, the branch entering Q at a lower bound of 0.0003, does not carry E0055's promotion.
   - **Residual risk.** The absolute level of 0.9449 is likely a few thousandths optimistic, and small attributions are fragile.
   - **Recommendation (not blocking).** Before E0056, put an optional one-shot audit cohort to the user: fresh graphs from a newly reserved seed range, disjoint from 64001–64512, 100001–111904 and ≥1,000,000; frozen B0000, E0048 EMA, E0051 EMA and E0055 EMA, at their locked cutoffs; scored once and never used for selection; about 1 hour. The user declined a second development cohort on 2026-12-03, so this needs a fresh decision.

## Required text corrections

All applied by the coordinator in the publishing commit.

- **`E0051/result.md:41`.** "…at matched added capacity, resolved in both seeds. This is the largest single-factor gain since E0038." → "…at approximately matched added capacity (3,360 against 3,072 new values), with both seeds positive and the interval above zero. This is the largest single-factor gain since E0033 (+0.011866); E0038 (+0.008032) changed pool and budget together."
- **`E0051/result.md:47`.** "…, the largest NLL change in the program." → "(EMA medians over looks 1,320–1,440)."
- **`E0051/result.md:86`.** Replace the E0049 sentence with the measured margins, noting that the beam was not measured on these margins and that the margins come from E0048's EMA states while E0049 decoded raw states.
- **`E0051/result.md`, after line 26.** Note that both cross-fits re-calibrate the control, and give the locked-control values +0.008123 [0.004514, 0.011688] and +0.008625 [0.005143, 0.012102].
- **`E0053/result.md:33`.** "the largest in the program so far" → "the largest of any sealed record from E0033 onward".
- **`E0054/result.md:36`.** Replace the overfitting and pool-history paragraph with the qualified reading (see Finding 2 and 5).
- **`E0055/result.md:38`.** State the split as sequential, not an attribution, and that the second-half step alone clears the margin.
- **`E0055/result.md:40`.** Replace the overfitting sentence with the narrowing raw-NLL margin.
- **`E0055/result.md:42`.** Add the slower slopes over looks 1,200–1,440 (+0.0005 and +0.0003 per 10,000 updates).
- **`E0055/result.md`.** Add the locked-control cross-fits (+0.012414 [0.007783, 0.016853] and +0.012388 [0.007775, 0.016693]) and the compute statement (2× updates, 3.05× fit time per seed).
- **`README.md:58, 61, 62, 96, 97`.** As in Findings 1, 4, 5 and 7.

## Ranked follow-ups for batch 12

**Cost basis.** E0055's recipe costs 0.0383 s per update per seed (10,582 s / 276,480); E0051's recipe without the branch costs 0.0251 s. The two seeds run in parallel; the machine has 10 logical cores, 4 of them performance cores. The run-stage deadline is 11 h 50 min.

**Before E0056:**
- apply the corrections;
- register in the batch-12 proposal, before E0056 runs, the closing budget-step rule: the definition of Q, the prefix mapping when Q is non-empty, and the truncation arm;
- add to every training plan a frozen-state NLL on a fixed 64-graph subset of the training pool, original orientation, every 12th look; and a saved resumable end state (raw, EMA, Adam moments, step counts, stream position) with a resume-equality gate;
- put the audit-cohort question to the user.

**Recommended run order:** 2, 3, 4, then 1, with 5 run inside 1.

1. **Budget step to 552,960 updates (suggested as E0059, run last).** Question: does doubling E0055's budget again raise F1? Factor: budget, plus Q under the pre-registered rule. Control: E0055 EMA. Looks every 192 updates (2,881 looks); looks 0–1,440 must equal E0055's bitwise, and the truncation arm must reproduce E0055's selection exactly. Expected +0.003 to +0.008. Cost about 6.2 h. A 4× step (about 11.8 h) does not fit the cap; only a continuation from a saved end state could reach it.
2. **Global message passing in the third residual pass (the proposal's E0057; condition met; suggested as E0056).** The third pass's messages become `cat(P̄@z, F̄@z)` instead of `cat(incoming@z, outgoing@z)`, from the closure the global block already computes, with the same zero-initialized 16×32 parameter, so the start is bitwise E0055's. Control E0055 EMA. Expected 0 to +0.006. Cost about 3.0–3.3 h.
3. **Branch-removal corner (suggested as E0057).** E0051's recipe at 276,480 updates against E0055 EMA; completes a branch × budget 2×2 on shared streams. Looks 0–720 equal E0051's even looks bitwise; the truncation arm cannot reproduce E0051's odd-look selections, which must be declared in advance. Expected −0.004 to +0.001. Cost about 2.0 h. Alternative: a parallel descriptive arm inside follow-up 1.
4. **Constant rate 0.002 on E0055's recipe (suggested as E0058).** Expected −0.002 to +0.004. Cost about 3.0 h. Equal-cost alternative: clip ablation (the clip is active on 100% of updates), expected −0.005 to +0.003 and riskier.
5. **EMA horizon 0.999 (suggested as E0060, taken from follow-up 1's fit).** A second tracker at its earliest 0.999-EMA NLL minimum over looks 0–1,440. Must be registered as its own record before that fit launches. Expected 0 to +0.002. Cost about 15 extra minutes.

**Not recommended now:**
- **Data scale** (the proposal's E0058). Condition not met (−0.001545, both seeds negative). Reopen only if the training-subset NLL gap opens in follow-up 1.
- **Exposure-bias training** (the proposal's E0059). Condition not met: E0055's gap is +0.007487 with an upper bound of 0.008979, and the gap has shrunk across incumbents: 0.0102 (E0048), 0.0081 (E0051), 0.0075 (E0055).
- **A standalone selection-optimism cross-fit.** The cutoff cross-fits already show 0.0005–0.0012 of optimism, and checkpoints are selected on NLL.
