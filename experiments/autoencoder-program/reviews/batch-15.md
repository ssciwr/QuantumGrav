# Batch 15 review: E0071–E0075, H0001 and amendments 1 and 2

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0071–E0075, the host bridge H0001 (outside the count) and batch 15's amendments 1 (host change) and 2 (72-hour cap) at `cca0cb5`, which equalled `origin/autoencoder-audit-fixes` when the review was dispatched. HEAD and origin have since moved to `5f9af02`, which changes only `STATE.md`. The working tree was unchanged apart from the untracked `QuantumGrav.jl/src/test.ipynb` and E0073's attempt-01 sources in `experiments/E0073/*.py`, which were read and hashed but not touched; `analysis/` is absent on this host. The reviewer wrote nothing except this draft (and its folder), ran no state-changing Git command, and kept its numpy-only scripts in its session scratchpad. It loaded no checkpoint and ran no training or inference. It read no pilot test payloads, test metrics, A0001 files or confirmation data; A0001 appears below only through the ledger's summary sentence. Every number below was recomputed with `QuantumGravPy/.venv-intel/bin/python -B` from the sealed archives after every manifest had been re-verified file by file.

The coordinator spot-checked the review's new claims before publishing: reverting the three named edits in the committed E0071 `resume_pipeline.py` (`8381efb9…`) reproduces the sealed `5d52b388109138c6727059f402964b73c4970df30ca6770359c9abf5d99321c6`; E0073's per-graph deltas against E0066 EMA from the sealed `per_graph.json` give the mean +0.005440 (seeds +0.005874 / +0.005005), the per-graph median +0.004758 and +0.004802 after removing the two most favourable graphs; E0074's EMA NLL minima lie 2.352 and 1.488 nats above E0073's (per-look means 2.225 and 1.300); and E0073's end-state digests (`0c2138d1…`, `fef16ae3…`), look-4,320 EMA and raw NLLs (seed 7 26.37264060974121 / 28.15408706665039, seed 17 26.108692169189453 / 27.965150833129883) and raw hashes (`6cff5157c8bbaf53…`, `64c2007fe79afcdf…`) named for E0076 match E0073's sealed manifest and curves. All 27 text corrections below were applied as exact-once replacements.

## Verdict per record

| Record | Verdict | Primary, recomputed | Count |
| --- | --- | --- | ---: |
| E0071 | **Cleared with text corrections.** A valid non-improvement. The open provenance item is closed: the sealed resume-script digest is reproduced exactly from the committed script (finding 3) | +0.004159 [0.002322, 0.006029], +0.005159 / +0.003159 | 5 |
| H0001 | **Cleared, outside the count.** The bridge is adequate for scoring and for every batch-15 decision. It does not bound host drift over 276,480-update segments (finding 2) | — (T − E0070 −0.000212 [−0.000524, 0.000019]) | 5 |
| E0072 | **Cleared with text corrections.** A valid non-improvement that correctly entered Q15 under both the proposal's and amendment 1's matched reference | +0.003541 [0.001658, 0.005391], +0.004547 / +0.002534 | 6 |
| E0073 | **Cleared with text corrections.** Promoted validly under the registered rule. Fragile in size: removing the two most favourable graphs, the per-graph median and the estimate conditional on clearing the margin all fall below 0.005 (finding 1) | +0.005440 [0.003384, 0.007465], +0.005874 / +0.005005 | 0 |
| E0074 | **Cleared with text corrections.** A valid non-improvement, resolved negative by a narrow edge (upper bound −0.000017); correctly left out of Q15 | −0.002142 [−0.004303, −0.000017], −0.002599 / −0.001685 | 1 |
| E0075 | **Cleared with text corrections.** A valid non-improvement. Batch 15's closing rule was applied as registered; the cool-down's start rate of 0.0005 is the only consistent reading (finding 4) | −0.000381 [−0.001387, 0.000590], −0.000170 / −0.000593 | 2 |

- **Incumbent.** E0073 EMA at 0.9620315 (exactly 0.96203152): seed 7 look 4,312, cutoff 0.62, `49ad3382…`; seed 17 look 4,288, cutoff 0.60, `1ff96745…`. The raw secondary comparator is E0073 raw at 0.9610461 (exactly 0.96104613; seed 7 look 4,208, cutoff 0.57, `46101785…`; seed 17 look 4,124, cutoff 0.54, `871f9133…`). Its native host grids hash to `393a7b11…`, `95872d69…` (EMA) and `21d979a0…`, `7cbe7a47…` (raw), as `STATE.md` says.
- **Count.** 2 (E0074, E0075), confirmed. E0071 raised it to 5, H0001 left it at 5, E0072 raised it to 6, E0073's promotion reset it to 0. No rerun is needed.
- **E0073's promotion stands.** The registered rule is a mean of at least 0.005, both seeds positive and a lower bound above zero. All three hold (0.005440, +0.005874 / +0.005005, 0.003384). The fragility findings are descriptive and do not overturn it.
- **Leakage: none found.**
  - Every runner in the batch reads the pilot through `baseline.read_pilot`, which reads the 384 training and 64 validation byte ranges only; the test IDs enter only the disjointness assertion. No runner, pipeline or sealer refers to `audit-01`, A0001, C0002 or confirmation data.
  - Development data enter only through the per-look development NLL that selects the look, the cutoff calibration and the scored contrasts. I rebuilt every spliced curve and found each earliest EMA and raw minimum unique. Training-subset NLLs never enter a selection.
  - Training pools are unchanged from batch 14: E0071–E0073 and E0075 train on the 12,288-row pool, E0074 on rows 0–6,143 only (maximum batch index 6,143 over all 276,480 batches, verified here). E0074 loads train-extra-03 rows only for its descriptive subset NLL.
  - Q15 used only the registered matched-reference contrasts.
- **Fairness of the comparisons.**
  - *Controls across the host change.* E0071 was judged against E0066's arm64 grids. E0072 and E0073 were judged against H0001's host grids, which equal the arm64 grids at the locked cutoffs 0.61 and 0.59. E0073's promotion contrast is therefore the same on either host's grids, and so are E0070 − E0066 and E0071 − E0066.
  - *The E0066 → E0073 switch.* E0074's plan was committed at 11:14:31Z on 12 December, after E0073's record (`36e0a7e`, 11:10:20Z), and re-based on E0073 EMA as batch 15's common basis requires. E0075 followed the same basis. E0074 and E0075 both report E0066 contrasts for continuity only.
  - *Cutoffs.* Every primary pairs the candidate's own calibrated cutoff with the control's locked cutoff, as registered. The common-cutoff primaries agree in sign and call: E0071 +0.003970, E0072 +0.002732, E0073 +0.005326, E0074 −0.002587, E0075 −0.000840.
  - *Matched references.* E0072 − T and E0075 − E0073 are same-host. E0073 − E0071 and E0074 − E0071 cross hosts, and E0074 − E0071 also redraws the stream (finding 2).
- **Registration and provenance.**
  - The batch-15 proposal was committed at `0b967a6` (14:08:35Z, 8 December), before E0071's plan (`474393a`, 15:10:26Z). Amendment 1 was committed with H0001's plan at `6f145d1` (07:13:23Z, 9 December), after E0071's record (`d7f16b0`, 07:07:57Z) and before any E0072 plan. Amendment 2 was committed at `b9d6b3f` (08:04:53Z, 10 December), before H0001 attempt-02's preflight (08:12:18Z) and fits (08:29:06Z).
  - Each plan's SHA-256 equals the sealed `plan_sha256` and the file at HEAD: E0071 `51fc8324…`, H0001 `1cbcb79e…`, E0072 `a9e10419…`, E0073 `d3adaddd…`, E0074 `26afa9b2…`, E0075 `b5dbec36…`. Base and launch commits coincide in every manifest.
  - Each attempt directory was created after its plan or attempt registration was committed, and each first smoke test followed it: E0071 15:23:36Z (plan 15:10:26Z), H0001 attempt-02 07:19:10Z (registration `324a719` 06:27:43Z), E0072 14:23:44Z (14:11:41Z), E0073 attempt-01 23:25:20Z (23:13:20Z), E0073 attempt-02 13:52:30Z (registration `53d129d` 13:50:49Z), E0074 11:29:15Z (11:14:31Z), E0075 11:24:47Z (11:13:44Z).
  - The records ran strictly one after another: every first smoke test followed the previous record's seal (H0001 13:04:09Z, E0072 20:27:31Z, E0073 09:14:00Z, E0074 09:47:07Z). E0073 attempt-01 fitted nothing.
  - The committed sources equal the sealed digest lists and every launch-record snapshot for all six records. E0073's attempt-01 untracked sources still equal `attempt01-source-sha256.txt`.
- **Q15 and the closing rule.** Confirmed as applied (finding 4). The cool-down entered Q15 under either definition of its matched reference: E0072 − T +0.001116 (+/+) and E0072 − E0070 +0.000919 (+/+). Rate 0.0005 was promoted and became base B. The 6,144 lineage stayed out under both cutoff conventions: E0074 − E0071 −0.000861 (−/+), and −0.001205 (−/−) at E0071's cutoffs.

## Recomputations

All six primaries, raw secondaries, EMA − own raw contrasts, seed deltas, graph counts, common-cutoff primaries and threshold diagnostics reproduce exactly. Every replayed control grid is byte-identical to its reference. E0071's E0066 replay equals E0066's arm64 archive. The E0066 replays of E0072 and E0073 equal H0001's host grids (`8c97a26e…`, `1db6966d…`, `f6da3515…`, `cdb02def…`). The E0073 replays of E0074 and E0075 equal E0073's attempt-02 grids, EMA and raw.

| Record | Selected EMA looks / cutoffs (7; 17) | Bootstrap SE | Graphs favouring (graph-paired; seed 7; seed 17) | Raw − control raw | EMA − own raw |
| --- | --- | ---: | --- | --- | --- |
| E0071 | 3,883 / 0.61; 4,243 / 0.61 | 0.000948 | 43; 43–17; 37–24 | +0.006081 [0.003350, 0.008736] | +0.001829 [0.000288, 0.003406] |
| H0001 T | 2,851 / 0.52; 2,864 / 0.67 | 0.000861 (T − E0066) | 38; 40–23; 29–29 | — | +0.002514 [0.001068, 0.004013] |
| E0072 | 2,851 / 0.51; 2,872 / 0.57 | 0.000951 | 48; 43–20; 36–25 | +0.006853 [0.004754, 0.008989] | +0.000437 [−0.000745, 0.001606] |
| E0073 | 4,312 / 0.62; 4,288 / 0.60 | 0.001057 | 46; 46–16; 40–21 | +0.008204 [0.005951, 0.010453] | +0.000985 [−0.000344, 0.002304] |
| E0074 | 4,223 / 0.58; 4,246 / 0.64 | 0.001083 | 27; 28–36; 27–35 | −0.004315 [−0.006380, −0.002204] | +0.003158 [0.001579, 0.004662] |
| E0075 | 4,240 / 0.56; 4,292 / 0.58 | 0.000501 | 34; 32–22; 21–23 | +0.000831 [−0.000439, 0.002073] | −0.000227 [−0.001045, 0.000581] |

- **Means.** E0071 EMA 0.96075070, raw 0.95892220. T EMA 0.95901611, T raw 0.95650230. E0072 EMA 0.96013243, raw 0.95969506. E0073 EMA 0.96203152, raw 0.96104613. E0074 EMA 0.95988940, raw 0.95673104. E0075 EMA 0.96165043, raw 0.96187723. Every ledger and result rounding is correct.
- **Selections over spliced curves**, rebuilt here from the sealed curve files with `np.argmin` (earliest minimum; no ties anywhere):
  - E0071: its 4,321-look file equals E0070's 2,881 looks plus its own segment, and E0070's looks 0–1,440 equal E0065's curves and raw hashes. Selections: EMA 3,883 / 4,243, raw 4,074 / 4,257. Truncated to looks 0–2,880: 2,851 / 2,864 and 2,848 / 2,792.
  - H0001 T: E0070's looks 0–2,520 plus T's segment give EMA 2,851 / 2,864 and raw 2,848 / 2,792.
  - E0072: the same splice gives EMA 2,851 / 2,872 and raw 2,861 / 2,872. Truncated to looks 0–2,520: 2,509 / 2,499 and 2,366 / 2,392, as registered.
  - E0073: E0070's 0–2,880 plus its own segment give EMA 4,312 / 4,288 and raw 4,208 / 4,124. All four lie in the segment: the EMA minima are 1.4–1.6 nats and the raw minima 2.2 nats below the pre-segment minima.
  - E0074: E0068's 0–2,880 plus its own segment give EMA 4,223 / 4,246 and raw **2,749** / 3,323. Seed 7's raw minimum is E0068's look 2,749 (30.0439); the segment's best is look 4,028 (30.0648), 0.021 nats higher. That margin is three orders of magnitude above the 10⁻⁵-nat host differences of fixed states, so the cross-host splice does not decide it.
  - E0075: E0070's 0–2,880, E0073's entries 0–1,079 (looks 2,881–3,960) and its own segment give EMA 4,240 / 4,292 and raw 4,307 / 4,280. Truncated to looks 0–3,960: 3,883 / 3,899 and 3,780 / 3,511, as registered.
- **Streams (integer, from the archived traces).**
  - T's and E0072's 69,120 batches equal E0070's trace entries 207,360–276,479 on both seeds.
  - E0073's 276,480 batches equal E0071's exactly, and E0075's equal E0073's entries 207,360–276,479.
  - Each of E0071's 720 passes covers all 12,288 rows once, and each of E0074's 1,440 passes covers rows 0–6,143 once.
  - The `randperm` regeneration itself needs torch and was not repeated here; the sealed gates record it.
- **Learning rates.** The per-update lr logs equal their registered formulas bitwise on all updates.
  - E0072 follows 0.001 × ((552,961 − u) / 69,120), from 0.001 down to 1.4467592592592593e-08.
  - E0075 follows 0.0005 × ((829,441 − u) / 69,120), down to 7.233796296296296e-09.
  - E0073 runs at constant 0.0005 and E0074 at constant 0.001.
  - E0071's optimizer log shows a single rate of 0.001 and 829,440 Adam steps on all 31 tensors.
- **Cross-fits (threshold only, `default_rng(20261204)`).** Recomputed for E0071, E0072, E0073, E0074 and E0075, both conventions. For E0073 the control-locked values are +0.004853 (split-half) and +0.004602 (leave-one-out) and the re-calibrated ones +0.006364 and +0.005935. E0075's control-locked leave-one-out is −0.001631 [−0.002676, −0.000618], resolved, as its result says.
- **E0073 fragility.**
  - Removing the 1, 2, 3 and 5 most favourable graphs leaves +0.005102, **+0.004802**, +0.004504 and +0.004059; removing the least favourable leaves +0.005708 to +0.006682. The jackknife range is [0.005102, 0.005708].
  - The **per-graph median delta is +0.004758**.
  - The estimate conditional on clearing the margin is +0.003979 (normal approximation, SE 0.001057, solved independently here).
  - If the true gain were +0.0040, a rerun would clear the margin with probability 0.17; at +0.0050, 0.50.
- **Descriptive contrasts** (EMA unless stated, graph-paired, `default_rng(20261202)`, own looks and cutoffs unless stated):

  | Contrast | Mean [95% interval] | Seeds 7 / 17 | Called |
  | --- | --- | --- | --- |
  | E0071 − E0070 | +0.001537 [−0.000028, 0.003067] | +0.001770 / +0.001304 | unresolved |
  | E0071 − E0065 | +0.006847 [0.004076, 0.009713] | +0.006341 / +0.007353 | resolved |
  | T − E0070 at E0070's cutoffs | −0.000212 [−0.000524, 0.000019] | −0.000051 / −0.000373 | unresolved |
  | T − E0070 | −0.000198 [−0.000552, 0.000151] | −0.000051 / −0.000344 | unresolved |
  | T − E0066 (host grids) | +0.002424 [0.000737, 0.004145] | +0.003338 / +0.001510 | resolved |
  | E0072 − T | +0.001116 [−0.000184, 0.002416] | +0.001209 / +0.001024 | unresolved |
  | E0072 − T at T's cutoffs | +0.000636 [−0.000515, 0.001827] | +0.001140 / +0.000133 | unresolved |
  | E0072 − E0070 | +0.000919 [−0.000376, 0.002213] | +0.001157 / +0.000680 | unresolved |
  | E0073 − E0071 (H0001 host grids) | +0.001281 [−0.000195, 0.002811] | +0.000715 / +0.001847 | unresolved |
  | E0073 − E0071 at E0071's cutoffs | +0.000918 [−0.000574, 0.002492] | +0.000514 / +0.001322 | unresolved |
  | E0073 − E0070 | +0.002818 [0.001414, 0.004220] | +0.002485 / +0.003151 | resolved |
  | E0074 − E0071 | −0.000861 [−0.002967, 0.001172] | −0.001884 / +0.000162 | unresolved |
  | E0074 − E0071 at E0071's cutoffs | −0.001205 [−0.003150, 0.000709] | −0.002038 / −0.000372 | unresolved |
  | E0074 − E0068 | +0.000751 [−0.000982, 0.002474] | +0.000448 / +0.001054 | unresolved |
  | E0074 − E0066 (host grids) | +0.003298 [0.001557, 0.005022] | +0.003275 / +0.003320 | resolved |
  | E0075 − E0071 | +0.000900 [−0.000763, 0.002542] | +0.000545 / +0.001254 | unresolved |
  | E0073 − E0072 (new; different budgets) | +0.001899 [0.000256, 0.003597] | +0.001327 / +0.002471 | resolved |
  | E0075 − E0072 (new) | +0.001518 [−0.000114, 0.003194] | +0.001158 / +0.001878 | unresolved |
  | E0075 − E0066, host grids (new) | +0.005059 [0.002993, 0.007064] | +0.005705 / +0.004413 | resolved |
  | (E0075 − E0073) − (E0072 − T) (new; the two cool-down effects) | −0.001497 [−0.002989, −0.000028] | −0.001378 / −0.001616 | resolved, barely |

- **H0001 S arm.** I re-compared all 16 host grids with their archives. 7 are bitwise equal. 9 differ in 12 cells in total (1–3 per grid, maximum 0.00401), at cutoffs 0.20, 0.34, 0.35, 0.41, 0.43, 0.63, 0.73, 0.82, 0.84, 0.91 and 0.96. None of these is a locked cutoff of its own state, and the largest change in any cutoff-mean is 6.3 × 10⁻⁵. Every calibrated cutoff (argmax) is unchanged, so E0070 − E0066 and E0071 − E0066 are identical on host and archived grids. E0066 EMA seed 17's differing cell sits at cutoff 0.63, a column no batch-15 control uses.
- **NLL claims.** Every per-look NLL difference quoted in E0072, E0073, E0074 and E0075 reproduces from the sealed curves, and so do the minima, the slopes over looks 4,080–4,320 and the looks before the end:
  - E0072 − T: EMA −0.446 / −0.386 on average, −0.917 / −0.915 at the largest; raw −1.864 / −1.756.
  - E0073 − E0071: EMA −0.585 / −0.248; raw −1.791 / −1.492.
  - E0074 − E0071: EMA +1.640 / +1.052. E0074 − E0073: EMA +2.225 / +1.300.
  - E0075 − E0073: EMA −0.125 / −0.108; raw −0.944 / −0.943.
  - One ledger phrase is wrong: E0074's EMA minima lie 2.35 and 1.49 nats above E0073's, not "1.3–2.2" (finding 5). Also, seed 17's E0075 EMA minimum (25.957) is 0.012 nats above E0073's (25.946), although the segment average is lower.
- **Manifests and read-back.** All six digests match the records: E0071 `73c0af6e…`, H0001 `1bfb0d3a…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, E0075 `27fc53d1…`. All 1,231 listed files (913,120,220 bytes) re-hash cleanly. Every `*-verify-stdout.txt` reports `readback: passed`. The unlisted files are the declared exclusions: `pipeline-status.json`, `pipeline.log`, the separately sealed `smoke-test/` trees, and the status and log files of H0001's `smoke-test-failed-02`.

## Findings (none blocking)

1. **Medium. E0073's promotion is valid but rests on a narrow margin, as E0058's and E0066's did.**
   - The registered rule holds on every component, and E0073 clears the margin under more conventions than E0066 did:
     - the common-cutoff primary is +0.005326;
     - the symmetric (re-calibrated) cross-fits are +0.006364 and +0.005935;
     - its sibling state E0075, which shares 760,320 updates, scores +0.005059 against E0066.
   - The size is overstated, though:
     - two graphs' removal drops it below the margin (+0.004802);
     - the per-graph median is +0.004758;
     - the conditional estimate is +0.003979;
     - the control-locked cross-fits are +0.004853 and +0.004602.
   - The control-locked convention is conservative for the candidate: the candidate is cross-fitted while the control keeps its in-sample cutoff.
   - The rule allows chained sub-margin steps, and E0073 is one: E0070's +0.0026 over E0066 plus +0.0028 over E0070. It was also the third of three batch-15 states judged against E0066 (E0071 +0.0042, E0072 +0.0035, E0073 +0.0054), so selection among correlated attempts adds to the upward bias that the conditional estimate addresses.
   - The ledger reports that A0001 found development optimism of about 0.005 for two earlier promoted states.
   - Remedy: C0002 is the honest test of E0073's size, with E0066 EMA frozen as a comparator (item 2 for the user). Add the two-graph value and the median to the record and the README row (corrections 11, 14 and 20).
2. **Medium. Cross-host training contrasts are not bounded by H0001, and the results read them as if they were.**
   - What H0001 does show:
     - scoring of frozen states is host-independent at every locked cutoff;
     - a 69,120-update constant-rate tail drifts by −0.0002 (SE 0.00014), with EMA NLL within 0.039 nats and the same selected looks.
   - What it does not show:
     - drift over 276,480-update segments, which E0073 − E0071 and E0074 − E0071 contain (four times longer, and the trajectories diverge from the first look);
     - drift under a changed rate.
   - Two results also phrase a contrast as a multiple of the host-noise mean ("about four times", "about six times"), which is not a test. The noise mean is negative, so the ratio is not even of like signs.
   - The E0073 reading "Halving the rate … helped, at the top of the planned range" is unsupported for the same reason: E0073 − E0071 is +0.0013, unresolved, confounded and in the upper middle of the planned −0.001 to +0.002. The resolved statement is E0073 − E0070, +0.0028.
   - **No batch-15 decision depends on these contrasts.**
     - Rate 0.0005's Q15 status is moot because it was promoted against a host-independent control.
     - The 6,144 lineage stays out of Q15 under both cutoff conventions. It is also below the same-host incumbent, though that contrast is confounded with rate.
   - Remedy: corrections 7, 9 and 12. From batch 16 on, all matched references are same-host; arm64 records serve only as frozen states scored on this host.
3. **Medium, now closed. E0071's resume-script provenance.**
   - The committed `resume_pipeline.py` (`8381efb9…`) differs from the sealed digest (`5d52b388…`). Reverting exactly three edits in the committed file reproduces `5d52b388109138c6727059f402964b73c4970df30ca6770359c9abf5d99321c6` byte for byte:
     - writing the repair log as `json.dumps([repair], …)` → `json.dumps(repair, …)`;
     - the comment line `# seal.py reads repair-log.json as a list of entries with 'launch_dirs'`;
     - the `'launch_dirs': [],` entry.
   - This matches the sealed evidence. The first resume seal failed with `AttributeError: 'str' object has no attribute 'get'` (`seal-stdout-prior-02.txt`), as iterating a single dict would. The worker then rewrote the log by hand and edited the script to match.
   - The script that ran differed from the committed one only in the repair-log format. Its scoring path (`launch_score`, which imports `launch.py` and overrides `LIMIT_SECONDS`) is identical, and every scored source matches its sealed digest.
   - One inaccuracy remains. The sealed note says the log was rewritten "content otherwise unchanged", but the hand rewrite also added the `launch_dirs: []` and `note` keys.
   - Remedy: corrections 1–4 and 19. In future, a repair or resume script is copied into the attempt directory before it runs, and any later edit is saved under a new file name.
4. **Low. Item 5 and E0075, ruled on as the coordinator asked.**
   - *Rate 0.0005 is base B, not a Q15 factor.* Confirmed. Q15 is defined as factors "that were not promoted", and B becomes "the incumbent if any of E0071–E0074 was promoted". Q15 = {cool-down}.
   - The reading is moot in practice. Under the alternative, rate 0.0005 would be a Q15 segment factor with B = E0073. Item 5 would then rerun B's last segment from E0070's end state at 0.0005, with the cool-down over its last 69,120 updates. The first 207,360 updates of that rerun would repeat E0073's segment, which this host computes deterministically (every same-host resume-equality gate is bitwise), so the run is E0075 in substance. Corrections 13 and 26 record the confirmation.
   - *E0075's decay starts at 0.0005.* This is the only consistent reading, not a free choice. "Decay linearly to zero" from B's state at the start of its last 69,120 updates starts at B's rate; starting at 0.001 would first double the rate. The alternative reading gives the same start.
   - The decay does, however, remove half of E0072's step mass (17.28 against 34.56 rate × updates). "The cool-down did not carry over" therefore describes a smaller intervention. The new difference of the two cool-down effects, −0.001497 [−0.002989, −0.000028], is barely resolved. "E0073's constant 0.0005 has already taken it" is a mechanism the data do not establish (corrections 18 and 24).
   - *The look-3,960 NLL equality.* Registering it as descriptive was legitimate: it was declared before the fit, with a reason, and the feasibility clause prefers a descriptive check to a gate that might be infeasible. It held bitwise on both seeds. `ema_pending_false_at_look_boundary` is a gating key and was true, so the EMA-flush concern does not arise at a look boundary. From batch 16, the same-host loaded-state NLL equality at a look boundary should be a gate.
   - *E0074's seed-7 raw selection in E0068's looks (look 2,749).* Allowed. The plan's raw rule is the earliest raw-NLL minimum over all 4,321 looks. A minimum within looks 0–2,880 is necessarily E0068's own archived raw selection, so the rule can always be scored; here the host re-score of E0068's raw grid differs from the arm64 grid in one cell, away from 0.57. The raw secondary does not qualify a record.
5. **Low. E0074's readings and ledger row.**
   - E0074's EMA − own raw (+0.0032, resolved) and "the raw iterate stays noisier" compare, on seed 7, the look-4,223 EMA state with E0068's look-2,749 raw state, 1,474 looks earlier. On seed 17 the raw NLL rose at the end (slope +0.69). The contrast reflects where the raw selections fell as much as iterate noise (corrections 16 and 22).
   - The README gives E0074's EMA minima as "1.3–2.2 nats above E0073". Those figures are the per-look averages (2.22 and 1.30). The minima differences are 2.35 and 1.49 (correction 21).
   - "Gained almost nothing" should cite its interval (+0.0008 [−0.0010, +0.0025]), and "resolved" regression should note its upper bound of −0.000017 (corrections 15 and 17).
6. **Low. Inherited gates were changed by workers without a plan amendment.**
   - Each plan said "inherited same-host checks … and the optimizer gate" without listing keys. From E0072 on, workers replaced E0071's optimizer gate with a "reduced" one. E0071's gate built a probe on a fresh candidate and checked from-scratch initialisation (zero-init tensors, generator draws). The reduced gate checks the loaded Adam state instead: 31 tensors, step counts, lr, betas, eps and decay.
   - E0072 dropped E0071's cache-prefix gate, and E0075 dropped the inherited full-pool gate, an E0070-end-state replay. All three changes were disclosed and none weakens the evidence: a resumed state's parameters are hash-gated, and the reduced gate checks what matters for a resume. But they are worker-side edits to registered checks, the pattern batch 14's "gates are not relaxed" rule targets.
   - Several gate dictionaries also carry hard-coded `True` entries, for example `clip_applied_to_the_optimizer_parameter_list_structurally_in_fit_pool` and E0071's `candidate_start_exact`. These are notes, not checks.
   - Remedy: plans list the inherited gate set by name, and hard-coded constants are moved out of gate dictionaries (recommendations).
7. **Low. E0072 omitted a registered descriptive output.** The plan required training-subset NLLs "every 12th look and at the selected looks". Only the 12-look grid was sealed. The omission was disclosed, and E0073's plan restored the output. It does not affect any decision.
8. **Low. Overstated readings in E0071 and E0072.** "The continuation helped" (E0071 − E0070, unresolved) and "the cool-down helped slightly" (E0072 − T, unresolved) should say that the effect was positive on both seeds but unresolved (corrections 5 and 6). E0072 also attributes its first-look NLL differences to "H0001's small same-host noise". H0001 measured cross-host drift. E0072 and T share host, state and stream, so those differences are the schedule's first 192 updates (correction 8).
9. **Info. H0001 was run by the coordinator itself**, at the user's instruction ("run it yourself"; `pipeline-status.json` notes "worker part done by the coordinator session"). The same coordinator then recorded it, so no independent worker stood between plan and record. The recomputations above cover that gap: the S-arm grids, the T selections and all four T contrasts reproduce. No action is needed.
10. **Info. E0073 attempt-01 passed only the smoke-test preflight.** Its archive holds `smoke-test/preflight/` and `smoke-preflight.log` ("preflight passed True") but no real preflight and no launch records for fits. "After passing preflight" in the README and "after its preflight" in E0073's result should say "after its smoke-test preflight" (corrections 10 and 25). Nothing was fitted.
11. **Info. Amendment 2.** It was registered before H0001 attempt-02's preflight and launch, but after its smoke test had measured about 0.25 s per update. It was the user's instruction, so this is not a defect. It did not rescue H0001 itself: the T arm projected to 18,835 s, inside the old 42,600 s. It was needed for E0073 and E0074 (75,339 s projected). The wall-clock deadline is enforced in every pipeline (`DEADLINE = 258600`). The largest stage total used 30% of it (E0074, 78,112 s).
12. **Info. Tooling.** `tools/recompute_primary.py` hard-codes `attempt-01/`, the arm64 control path and the curve key `validation_nll_by_epoch`. The coordinator had to patch copies for H0001, E0072, E0073 and E0075. An `--attempt`, a `--control-grid` and a `--curve-key` option would remove that.

## Required text corrections

Each item gives the exact current text, which occurs exactly once in the named file, and its replacement.

**E0071 `result.md`**
1. Old: `**Open provenance item.**` New: `**Provenance item (resolved by the batch-15 review).**`
2. Old:
   ```text
   Which version ran is therefore not established; a plausible cause is an edit for the seal-only rerun after the repair log was written, but this is not verified.
   ```
   New:
   ```text
   The batch-15 review established which version ran: reverting three edits in the committed copy (`json.dumps([repair], …)` back to `json.dumps(repair, …)`, the comment line above it, and the `'launch_dirs': []` entry) reproduces `5d52b388…` byte for byte. The edits change only the repair-log format that the seal-only rerun needed; the hand-rewritten sealed log also gained the `launch_dirs` and `note` keys.
   ```
3. Old: `so the decision does not depend on the script. Referred to the batch-15 review.` New: `so the decision does not depend on the script.`
4. Old:
   ```text
   it was rewritten as a one-entry list with unchanged content and the seal rerun alone.
   ```
   New:
   ```text
   it was rewritten by hand as a one-entry list, with an empty `launch_dirs` key and a `note` added, and the seal rerun alone.
   ```
5. Old: `- **The continuation helped, but by about the planned amount.**` New: `- **The continuation moved F1 by about the planned amount; the step over E0070 is positive on both seeds but unresolved.**`

**E0072 `result.md`**

6. Old: `- **The cool-down helped slightly, in the planned range.**` New: `- **The cool-down's effect was positive on both seeds but unresolved, in the planned range.**`
7. Old: `E0072 − E0070 (+0.0009) is about four times the host noise on this tail.` New: `E0072 − E0070 (+0.0009, SE 0.00066, unresolved) is larger than, and opposite in sign to, H0001's host-noise estimate on this tail (−0.0002, SE 0.00014); the comparison is not a test.`
8. Old: `The first-look differences are 0.0006 and −0.0002 nats (EMA), consistent with H0001's small same-host noise.` New: `The first-look differences are 0.0006 and −0.0002 nats (EMA); E0072 and T share host, start state and stream, so these reflect the schedule's first 192 updates (H0001 measured cross-host, not same-host, drift).`

**E0073 `result.md`**

9. Old: `- **Halving the rate for the continuation helped, at the top of the planned range.**` New: `- **The continuation at half the rate gained over E0070 (+0.0028, resolved); its edge over E0071 is unresolved and confounded with host drift.**`
10. Old: `Attempt-01's worker died after its preflight and before launching the pipeline; nothing was fitted.` New: `Attempt-01's worker died after its smoke-test preflight and before the real preflight or any launch; nothing was fitted.`
11. Old: `+0.004504 and +0.004059;` New: `+0.004504 and +0.004059 (below the margin from k = 2; the per-graph median delta is +0.004758);`
12. Old:
    ```text
    E0073 − E0071 (+0.0013) is about six times H0001's host-noise estimate on a 69,120-update tail, but that estimate covers a quarter of this segment's length, so drift over 276,480 updates may be larger.
    ```
    New:
    ```text
    H0001's host-noise estimate (−0.0002, SE 0.00014) covers a 69,120-update constant-rate tail, a quarter of this segment; drift over 276,480 updates is unmeasured, so E0073 − E0071 (+0.0013, SE 0.00077) does not separate the rate effect from host drift.
    ```
13. Old: `The batch-15 review should confirm this reading.` New: `The batch-15 review confirmed this reading; under the alternative reading (rate 0.0005 as a Q15 segment factor) item 5 prescribes the same run.`
14. Old: `the re-calibrated ones give +0.0064 and +0.0059. All are descriptive.` New: `the re-calibrated ones, which cross-fit both arms symmetrically, give +0.0064 and +0.0059. All are descriptive.`

**E0074 `result.md`**

15. Old: `- **The 6,144 lineage gained almost nothing from a third segment.**` New: `- **The 6,144 lineage gained no resolved F1 from a third segment (E0074 − E0068 +0.0008 [−0.0010, +0.0025]).**`
16. Old: `at rate 0.001 on the smaller pool the raw iterate stays noisier.` New: `this is consistent with a noisier raw iterate at rate 0.001 on the smaller pool, but seed 7's raw comparator is E0068's look-2,749 state (1,474 looks before its EMA state) and seed 17's raw NLL rose at the end, so the contrast also reflects where the raw selections fell.`
17. Old: `negative and resolved, 6.6 SE below the margin.` New: `negative and resolved by a narrow edge (upper bound −0.000017), 6.6 SE below the margin.`

**E0075 `result.md`**

18. Old:
    ```text
    Together with E0072 this reads as: a cool-down's benefit shrinks with the rate it starts from, and E0073's constant 0.0005 has already taken it.
    ```
    New:
    ```text
    Together with E0072 this is consistent with a cool-down's benefit shrinking with the rate it starts from: the graph-paired difference of the two cool-down effects, (E0075 − E0073) − (E0072 − T), is −0.001497 [−0.002989, −0.000028], barely resolved (batch-15 review). The two decays also differ in start state and budget, and this one removes half of E0072's step mass, so the mechanism is not established.
    ```

**README.md**

19. Old:
    ```text
    the committed resume script's digest differs from the sealed one (open provenance item)
    ```
    New:
    ```text
    the sealed resume-script digest (`5d52b388…`) is the committed script (`8381efb9…`) with three later repair-log-format edits reverted (batch-15 review), so the script that ran is established
    ```
20. Old: `promoted, narrowly (0.42 SE above the margin; conditional estimate +0.0040; control-locked threshold conventions +0.0049 and +0.0046)` New: `promoted, narrowly (0.42 SE above the margin; conditional estimate +0.0040; removing the two most favourable graphs leaves +0.0048; control-locked threshold conventions +0.0049 and +0.0046, re-calibrated ones +0.0064 and +0.0059)`
21. Old: `EMA NLL minima 28.57 and 27.43, 1.3–2.2 nats above E0073` New: `EMA NLL minima 28.57 and 27.43, 2.35 and 1.49 nats above E0073's (per-look means 2.22 and 1.30 above)`
22. Old: `EMA − own raw +0.0032 (resolved); seed 7's raw selection fell in E0068's looks` New: `EMA − own raw +0.0032 (resolved, but seed 7's raw comparator is E0068's look-2,749 state, selected over the spliced curve as the plan allows)`
23. Old: `EMA development NLL 0.11–0.13 nats below E0073 and raw 0.94 below` New: `EMA development NLL 0.11–0.13 nats below E0073 on average over the segment (seed 17's minimum 0.01 above E0073's) and raw 0.94 below`
24. Old: `so the cool-down does not carry over to the incumbent's rate (E0072 at rate 0.001: +0.001116)` New: `so the cool-down does not carry over to the incumbent's rate (E0072 at rate 0.001: +0.001116; the difference of the two cool-down effects is −0.001497 [−0.002989, −0.000028], barely resolved)`
25. Old: `E0073's first worker died on 2026-12-10 after passing preflight and before launching its pipeline` New: `E0073's first worker died on 2026-12-10 after passing the smoke-test preflight and before the real preflight or any launch`
26. Old: `which the batch-15 review is asked to confirm.` New: `which the batch-15 review confirmed (under either reading item 5 prescribes the same run).`
27. Set the review column of E0071, H0001, E0072, E0073, E0074 and E0075 from `Pending (batch 15)` to `[Batch 15](reviews/batch-15.md)` (six table rows).

Correction 23 (E0075's NLL averages in the ledger) has no finding of its own; it records that seed 17's E0075 EMA minimum is not below E0073's.

## Recommendations (standing additions for batch 16)

- **Same-host references only.** Every matched reference is a same-host record. Arm64 records (E0071 and earlier) enter only as frozen states scored on this host. A contrast that crosses hosts is labelled as such and is never phrased as a multiple of H0001's noise estimate.
- **Same-host loaded-state equality is a gate.** When a resume starts at a look boundary on this host, the loaded state's EMA and raw development NLL must equal the predecessor's curve values bitwise, as a gating key. E0075 shows this is feasible: `ema_pending` is false at look boundaries.
- **Inherited gates are listed by name in the plan.** This covers the resumed form of the optimizer gate and the full-pool, cache-prefix and frozen-tensor gates, each stated as kept, adapted or dropped. A worker that finds an inherited gate inapplicable stops with `preflight_failed`. Hard-coded `True` entries are moved out of gate dictionaries into notes.
- **Repair scripts are archived before they run.** A repair or resume script's bytes are copied into the attempt directory before it runs. Any later edit gets a new file name and its own `repair-log.json` entry.
- **Archive states densely.** From E0076 on, archive the EMA and raw states every 12 looks of the segment (about 100 kB each, about 50 MB per record). Declared-in-advance cases such as E0072's and E0075's can then always be scored, and declared tail averages need no refit.
- **Report the fragility figures that decide narrowness.** The fragility block reports the per-graph median delta. A narrow promotion's ledger row names the smallest k whose removal drops it below the margin.
- **Raw-arm rule.** Plans state that a raw selection in a predecessor's looks is that predecessor's archived raw selection, and that it is a valid raw comparator.

## Batch 16: ranked follow-ups and closing rule

**Where the lineage stands.** Saturation of the incumbent lineage is not established, because E0075 and E0074 do not test its continuation. The lineage is slowing, though:
- E0073's EMA NLL still falls at −0.33 and −0.31 nats per 100,000 updates, with minima 8 and 32 looks before the end.
- Its fixed-cutoff F1 slopes are +0.00002 to +0.00007 per 10,000 updates, which extrapolates to +0.0006 to +0.0019 per 276,480 updates.
- The schedule lever is spent (E0072 +0.0011, E0075 −0.0004), and the 6,144 pool lost.
- The free versus true-prefix gap at E0073 is 0.0052, roughly the margin, so exposure-bias work cannot carry a promotion on its own.

Same-lineage contrasts against E0073 have SE 0.0005–0.0011. A chained candidate two segments ahead of E0073, with a true gain of +0.003, clears 0.005 with probability about 0.01–0.04; at +0.004, about 0.13–0.18. Batch 16 is therefore a low-yield batch of about four days on this host (0.235–0.28 s per update per process; a 276,480-update segment takes 18–22 h, about 93,000 s at ×1.2 against the 258,600 s deadline). The early-stop question goes to the user (item 1), with a registered trigger below.

Register these before E0076's plan.

1. **E0076: the incumbent lineage continued at 0.0005, E0073's end state resumed for updates 829,441–1,105,920.**
   - **Start.** `E0073/attempt-02/{7,17}/fit/resumable_end_state.pt` (`0c2138d1…`, `fef16ae3…`; full digests in E0073's manifest).
   - **Gates.**
     - Raw hash equals E0073's `raw_state_sha256_by_look[1439]` (seed 7 `6cff5157c8bbaf53…`, seed 17 `64c2007fe79afcdf…`).
     - **Gating:** the look-4,320 NLLs equal E0073's curve bitwise. Seed 7: EMA 26.37264060974121, raw 28.15408706665039. Seed 17: EMA 26.108692169189453, raw 27.965150833129883.
     - Adam has 829,440 steps, with lr 0.0005 asserted, not set.
     - The global RNG, stream generator, permutation, position and pass counter are restored, and the stream equals an independent regeneration. Stream passes 1,441–2,160 of `randperm(12288)` from `manual_seed(20261215 + seed)` correspond to global passes 2,881–3,600, with duals on even global passes.
     - Resume equality holds with the global RNG gated.
     - The truncation arm over looks 0–4,320 reproduces E0073's EMA and raw selections. Its re-scores of E0073's archived selected states equal E0073's sealed grids bitwise (same host).
     - The control replay equals E0073's grids.
   - **Run.** Looks 4,321–5,760. Select over 5,761 looks: E0070's 0–2,880, E0073's 2,881–4,320 and its own. Declared in advance: a minimum in looks 0–4,320 is E0073's own state, makes E0076 − E0073 identically zero and counts as a valid non-improvement.
   - **Archive.** EMA and raw states every 12 looks, and resumable states at 898,560, 967,680, 1,036,800 and 1,105,920.
   - **Exposure.** Original pool graphs reach 3,600 presentations and train-extra-03 graphs 2,160.
   - **Comparisons.** Promotion is judged against E0073 EMA. The matched reference is E0073, same host and the identical lineage through look 4,320. E0076 − E0073 is the budget step at 0.0005.
   - **Expectation.** +0.0005 to +0.002. The qualifying chance is below 0.02, since the record is mainly the saturation test. About 22 h.
   - **Saturation trigger (registered).** If E0076 − E0073 is not positive with both seeds positive, the coordinator sets `WAITING_FOR_USER` with the stop question (recommend C0002) before E0077.
2. **E0077: the same segment at 0.00025.**
   - **Start and run.** E0073's end state on the identical stream. Set the rate once after asserting the loaded 0.0005.
   - **Gates.** As E0076's, plus E0073's rate-ratio gate with 0.00025 against 0.0005: Adam moments bitwise, and |Δ₀.₀₀₀₂₅ − 0.5 Δ₀.₀₀₀₅| ≤ 10⁻⁵ |Δ₀.₀₀₀₅| + ulp₃₂(p₀) element-wise.
   - **Comparisons.** The matched reference is E0076: same host, state, stream and budget, so the only difference is the rate.
   - **Archive.** As E0076.
   - **Expectation.** −0.0005 to +0.001 over E0076. It continues the ladder: 0.002 → 0.001 gave +0.0025 (E0068); 0.001 → 0.0005 gave +0.0013, cross-host and unresolved. About 22 h.
3. **E0078: tail weight average (scoring only).**
   - **Candidate.** Declared in advance: the uniform float64 average, cast to float32, of the 30 EMA parameter states archived every 12 looks over the last 360 looks (69,120 updates) of B16. B16 is E0077's lineage if E0077 − E0076 is positive with both seeds positive, otherwise E0076's. The cutoff is calibrated on 0.01–0.99.
   - **Gates.** Every snapshot matches its manifest entry. Averaging a single state reproduces it bitwise. The frozen decoder is unchanged.
   - **Comparisons.** The matched reference is B16's selected EMA state; promotion is judged against the incumbent.
   - **Expectation.** 0 to +0.001. EMA 0.999 was null (E0060), but a 69,120-update average is a different regime from a decay-0.99 EMA, whose look-to-look development NLL fluctuates by about 0.15 nats at E0073's end. Minutes.
4. **E0079: conditional on E0077.**
   - **If E0077 − E0076 is positive with both seeds positive** (gradient noise still binding): batch 64 at 0.0005 for 138,240 updates from E0073's end state. Each batch is a merged consecutive pair of E0076's batches, so presentations and order are identical. The matched reference is E0076.
   - **Otherwise:** a 24,576-graph pool, adding train-extra-04 and train-extra-05 (12,288 new graphs at generator seeds 111,905–124,192). They are generated under the user's 2026-12-03 rules and checked for disjointness against the pilot, development and train-extra-01–03 fingerprints. The run is 276,480 updates at 0.0005 from E0073's end state, on a fresh stream from `manual_seed(20261216 + seed)`. The matched reference is E0076, and the contrast includes a stream redraw. The motivation is E0074's hint that data may bind at long budgets; pool contrasts have never resolved positive.
   - About 22 h, plus generation for the pool arm.
5. **E0080: the closing rule, registered now.**
   - **Q16.** The factors among E0077–E0079 that were not promoted and whose matched contrast had a positive mean with both seeds positive: rate 0.00025, the tail average, and batch 64 or the 24,576 pool.
   - **If the saturation trigger fired** and the user chose to continue anyway, E0077–E0080 run as written.
   - **Base B.** The incumbent if any of E0076–E0079 was promoted. Otherwise, among E0077 and E0079 whose factor is in Q16, the lineage with the larger matched contrast; if neither is, E0076's lineage. Any other segment factor in Q16 is applied from update 1,105,921.
   - **Run.** Resume B's end state for updates 1,105,921–1,382,400 on B's continued stream at B's rate, with the remaining Q16 factors. Batch 64 continues by pairing, and the 24,576 pool continues its own stream. If the tail average is in Q16, the declared candidate is the tail average of E0080's last 360 looks instead of the NLL-selected EMA state. Otherwise selection runs over 7,201 looks.
   - **Gates.** Start-state digests and bitwise loaded-state NLLs, stream identity, and a truncation arm reproducing B's selections up to the branch point. Promotion is judged against the incumbent.
   - **Expectation.** A chained candidate two segments past E0073: +0.001 to +0.004, qualifying chance about 0.05–0.15. About 22 h.
   - **After E0080.** The batch-16 review runs. If batch 16 promotes nothing, the count will be at least 7, and that review should recommend stopping and running C0002.

**Not recommended now:**
- **Exposure-bias training.** The free versus true-prefix gap at E0073 is 0.0052.
- **Further schedule variants and warm restarts.** E0072 gave +0.0011 unresolved and E0075 −0.0004. Restarting from E0075's cooled state is also out.
- **The 6,144 lineage.** E0074 was a regression.
- **EMA decay variants.** E0060 was null.
- **A third branch or global block.** E0066's interaction with Q was −0.0004.
- **Beam decoding.** E0049 was null.
- **A same-host rerun of E0071.** It would settle E0073 − E0071 but decides nothing now.
- **The latent-bottleneck track.** The user deferred it.

## Items for the user

None is blocking now. Item 1 becomes blocking if E0076 trips the saturation trigger.

1. **Early stop and C0002 now, or batch 16 (not blocking now; blocking at the saturation trigger).**
   - **Where things stand.** Batch 15 did not stall: E0073 was promoted. But the records after it gained nothing (E0074 −0.0021, E0075 −0.0004), and the incumbent lineage is slowing (above).
   - **Cost.**
     - Batch 16 costs about four days on this host, with a combined qualifying chance of about 0.1–0.2.
     - Reaching the 15-count stop needs at least 13 more records, about 10–12 days.
     - The 64 development graphs have now informed about 75 records.
   - **The two paths.**
     - **Stop now.** The coordinator freezes C0002 with E0073 EMA as the final candidate and B0000 as the initial reference (comparators under item 2). It then completes and audits the draft runner, as the withdrawal note describes, and runs C0002 once.
     - **Continue.** Batch 16 runs as ranked. If E0076 − E0073 is not positive on both seeds, the coordinator stops and asks you again before E0077.
   - **This review's recommendation.** Run E0076 as the single remaining test of the incumbent lineage, and stop if it trips the trigger. Stopping now is also well supported.
2. **C0002 comparators (not blocking).** Freeze any of these in the C0002 manifest before the draw. They are descriptive only.
   - **Recommended: E0066 EMA**, the previous incumbent. It tests E0073's narrow promotion (finding 1) on fresh graphs.
   - **Recommended: E0058 EMA.** It tests E0066's narrow promotion.
   - **Optional: E0071 EMA** (0.9607507), the rate-0.001 sibling at equal budget. It is arm64-trained, but its locked-cutoff grids score bitwise on this host. Optional too: E0055 EMA, which links to A0001.
   - **Not recommended: E0072, E0074 and E0075 EMA.** E0075 is E0073 with a cooled tail, 1.1–1.2% (relative L2) away.
   - **Data check.** C0002 must be checked against the pilot and train-extra-01, -02 and -03, and against -04 and -05 if batch 16 generates them.
   - **Host.** Freeze the host and environment (Intel i7-8700B, torch 2.2.2, `.venv-intel`) in the manifest. H0001 found locked-cutoff F1 host-independent on the development graphs, but 12 off-cutoff cells differed across hosts.
3. **The 0.005 margin (not blocking).** Keep it for this campaign. Three successive promotions cleared it narrowly: E0058 (conditional estimate about +0.0018), E0066 (+0.0054) and E0073 (+0.0040). A lower margin would add fragile promotions on a heavily reused development set. Any change would be registered prospectively at a batch boundary and would not re-adjudicate earlier records.
