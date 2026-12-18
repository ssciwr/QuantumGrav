# Batch 16 review: E0076–E0080

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0076–E0080 at `b3b2d56`, which equalled `origin/autoencoder-audit-fixes` when the review was dispatched. HEAD and origin have since moved to `bccee0a`, which changes only `STATE.md`. The working tree was unchanged apart from the untracked `QuantumGrav.jl/src/test.ipynb` and E0073's attempt-01 sources in `experiments/E0073/*.py`, which were not touched; `analysis/` is absent on this host. The reviewer wrote nothing except this draft (and its folder), ran no state-changing Git command, and kept its scripts in its session scratchpad. It ran no training or inference and loaded no checkpoint; its only use of torch was to regenerate the integer `randperm` batch streams and compare them with the archived update traces. It read no pilot test payloads, test metrics, A0001 files or confirmation data. The pilot training and development fingerprints used for the disjointness check came from `baseline/results/cohort.json`, which holds only those two folds. Every number below was recomputed with `QuantumGravPy/.venv-intel/bin/python -B` from the sealed archives after every manifest had been re-verified file by file.

## Verdict per record

| Record | Verdict | Primary, recomputed | Count |
| --- | --- | --- | ---: |
| E0076 | **Cleared with text corrections.** A valid non-improvement. The saturation trigger correctly did not trip: E0076 − E0073 is positive on both seeds, with both selections in the segment | +0.001087 [0.000030, 0.002142], +0.001328 / +0.000845 | 3 |
| E0077 | **Cleared with text corrections.** A valid non-improvement. B16 = E0076's lineage and E0079's pool arm follow the registered rule | +0.000563 [−0.000776, 0.001878], +0.000745 / +0.000381 | 4 |
| E0078 | **Cleared with text corrections.** A valid non-improvement. The declared average was built and scored as registered, and the tail average is correctly out of Q16 | +0.000968 [−0.000178, 0.002100], +0.001506 / +0.000430 | 5 |
| E0079 | **Cleared with text corrections.** A valid non-improvement. The new data reproduce and are disjoint from every earlier fold. The pool is correctly out of Q16, so Q16 is empty | +0.001059 [−0.000221, 0.002360], +0.001983 / +0.000135 | 6 |
| E0080 | **Cleared with text corrections.** A valid non-improvement. The closing rule was applied as registered (B = E0076's lineage, selection over 7,201 looks) | +0.001554 [0.000101, 0.002975], +0.001984 / +0.001125 | 7 |

- **Incumbent.** Unchanged: E0073 EMA at 0.9620315 (exactly 0.96203152; seed 7 0.9615831710398197 at look 4,312 and cutoff 0.62, seed 17 0.9624798679724336 at look 4,288 and cutoff 0.60), on its attempt-02 host grids (`393a7b11…`, `95872d69…`). The raw secondary is E0073 raw at 0.9610461 (exactly 0.96104613; grids `21d979a0…`, `7cbe7a47…`). Every record's replay of E0073's four grids is byte-identical to them.
- **Count.** 7 (E0074–E0080), confirmed. None of E0076–E0080 qualifies. The largest gain is E0080's +0.001554, 31% of the margin. E0076 and E0080 meet two of the three criteria (both seeds positive, lower bound above zero); E0077, E0078 and E0079 meet one (both seeds positive). No rerun or re-adjudication is needed.
- **Leakage: none found.**
  - Every runner reads the pilot through `baseline.read_pilot` (`441ad04b…`, unchanged since `a6b5480`). It preads the 384 training and 64 development payloads and skips the test byte ranges. No runner reads A0001, `audit-01` or confirmation data: E0079's data check compares seed ranges only, and E0080's summary names C0002 in a note. The 64 development IDs in every per-graph file of E0073 and E0076–E0080 equal `cohort.json`'s validation list, in order.
  - Development data enter only through the per-look development NLL that selects looks, the cutoff calibration and the scored contrasts. Training-subset NLLs and training losses never enter a selection. I rebuilt every spliced curve from its sources; each equals its sealed file bitwise, and every earliest EMA and raw minimum is unique.
  - **Streams, regenerated here.**
    - E0076, E0077 and E0080 train on the 12,288-row pool on the continued `manual_seed(20261215 + seed)` stream. Their traces equal `randperm(12288)` stream passes 1,441–2,160 (E0076, E0077) and 2,161–2,880 (E0080), cut into 384 batches of 32, on both seeds.
    - E0077's 276,480 batches equal E0076's exactly, as registered.
    - E0079 trains on 24,576 rows on a fresh `manual_seed(20261216 + seed)` stream: 360 passes of `randperm(24576)`, every row presented 360 times, maximum index 24,575.
    - In all four, every pass covers its pool once and the dual flags are set exactly on even global passes.
  - **train-extra-04 and -05.** Both manifests (`fcd3e730…`, `8bc58cec…`) and their `links.bin` files re-hash. Re-parsing them reproduces all 12,288 fingerprints, the headers (6144, 64, 111904 and 118048) and contiguous seeds 111,905–118,048 and 118,049–124,192. Independently of the sealed check, I found:
    - no duplicate and no self-dual among the new graphs, and no new graph equal to another's dual;
    - no new graph or its dual equal to any of the 384 pilot training graphs, the 64 development graphs, or train-extra-01, -02 and -03 (manifests `b4598dd4…`, `4a63f7e4…`, `0c1b6da9…`).

    The two sets were generated at 14:26:50Z and 14:26:56Z on 16 December, three minutes after E0079's plan commit (14:23:33Z), and sealed at 14:30:20Z, before the smoke test.
  - Q16 and B16 used only the registered own-cutoff matched contrasts.
- **Fairness of the comparisons.**
  - *Cutoffs.* Every primary pairs the candidate's in-sample cutoff with the control's locked (also in-sample) cutoff, as registered, so the primary is symmetric. The common-cutoff primaries are unresolved for all five records: E0076 +0.000572, E0077 −0.000361, E0078 +0.000701, E0079 +0.000541, E0080 +0.001099. Contrasts at a reference's own cutoffs favour that reference by construction (finding 1).
  - *Matched references.* All are same-host. E0077 − E0076 differs only in the rate (identical state, stream and budget, verified). E0079 − E0076 also redraws the stream and halves each original row's exposure in the segment (360 against 720 presentations), as the plan states. E0080 − E0076 is a pure budget step on the continued stream.
  - *E0078.* The tail average is a declared, selection-free candidate, scored with its own calibrated cutoff like every record. Its matched reference, E0076 EMA, has one extra development-informed choice, the look picked by development NLL. That choice favours E0076 slightly in NLL, not by construction in F1. It cost 250 s of scoring and counts under the registered rule (finding 10).
  - *E0080.* It is a chained candidate, two segments past the incumbent, judged against E0073 as registered. Its matched contrast against E0076 is the budget step at 0.0005.
- **Registration and provenance.**
  - The batch-16 proposal was committed at `e1ff983` (23:09:16Z, 13 December), before E0076's plan.
  - Plans were committed at `316bcc4` (E0076, 02:10:42Z, 14 December), `47d64b6` (E0077, 02:12:49Z, 15 December), `34ca614` (E0078, 05:11:58Z, 16 December), `fb5d14b` (E0079, 14:23:33Z, 16 December) and `463700c` (E0080, 11:12:19Z, 17 December). Each came after the previous record's result commit: `e7b61c1` 02:10:05Z, `380c45c` 05:09:44Z, `d33a9ec` 08:09:13Z and `5f4d8e9` 11:09:38Z.
  - Each plan's SHA-256 equals the sealed `plan_sha256` and the file at HEAD: `5761053c…`, `526d9604…`, `83cb918a…`, `8a9383a0…`, `8ef84ce2…`. Each plan has a single commit, and base and launch commits coincide in every manifest.
  - Each attempt directory was created within three minutes of its plan commit (02:11:23Z, 02:13:22Z, 05:14:43Z, 14:24:08Z, 11:12:52Z). Each record's first smoke test followed its predecessor's seal: E0076 sealed at 23:15:01Z on 14 December, E0077 at 02:27:46Z and E0078 at 05:55:52Z on 16 December, and E0079 at 11:04:13Z on 17 December. E0080 sealed at 07:00:09Z on 18 December.
  - The committed sources equal the final launch snapshot and every preflight, fit and score snapshot for all five records. Earlier snapshots were superseded before launch (finding 5).
- **Q16 and the closing rule.** All confirmed as applied.
  - The saturation trigger did not trip: E0076 − E0073 is +/+.
  - B16 = E0076's lineage, because E0077 − E0076 is −0.000524 (−/−). E0078 therefore averaged E0076's looks 5,412–5,760, and E0079 took the pool arm.
  - Q16 is empty: rate 0.00025 −0.000524 (−/−), the tail average −0.000119 (+/−) and the 24,576 pool −0.000028 (+/−).
  - So B = E0076's lineage. E0080 resumed E0076's end state on its continued stream at 0.0005 with no other factor and selected over 7,201 looks.
  - E0080's declared case (a minimum in looks 0–5,760) did not apply to the EMA arm. Its seed-7 raw minimum is E0076's look 5,480 (25.8683, against the segment's best of 25.9434 at look 6,969). Under batch 16's raw-arm rule that state is a valid raw comparator, and the record handles it so.

## Recomputations

All five primaries, raw secondaries, EMA − own raw contrasts, seed deltas, graph counts, per-graph medians, common-cutoff primaries, matched contrasts, threshold diagnostics and fragility figures reproduce exactly. Every replayed grid is byte-identical to its reference: E0073's four in every record, E0076's four in E0077, E0078 and E0080, and E0077's EMA grids in E0078. Every candidate arm's per-graph F1 vector equals its grid column at the selected cutoff, with valid covers on all 64 graphs, and the cover-validity gate passed for every scored arm.

| Record | Selected EMA looks / cutoffs (7; 17) | Bootstrap SE | Graphs favouring (graph-paired; seed 7; seed 17) | Raw − E0073 raw | EMA − own raw |
| --- | --- | ---: | --- | --- | --- |
| E0076 | 5,649 / 0.65; 5,724 / 0.56 | 0.000540 | 40–23–1; 30–26; 33–18 | +0.001817 [0.000431, 0.003244] | +0.000255 [−0.000993, 0.001539] |
| E0077 | 5,747 / 0.51; 5,711 / 0.55 | 0.000683 | 35–28–1; 35–23; 29–25 | +0.001214 [−0.000136, 0.002522] | +0.000335 [−0.000982, 0.001615] |
| E0078 | average of looks 5,412–5,760 / 0.63; / 0.51 | 0.000581 | 41–20–3; 28–14; 36–22 | (tail − E0073 raw +0.001954 [0.000537, 0.003320]) | — |
| E0079 | 5,751 / 0.62; 5,758 / 0.62 | 0.000661 | 37–26–1; 36–18; 28–24 | −0.000160 [−0.001747, 0.001411] | +0.002204 [0.000918, 0.003544] |
| E0080 | 6,929 / 0.59; 7,156 / 0.47 | 0.000739 | 40–23–1; 36–18; 42–20 | +0.001676 [0.000163, 0.003153] (seed 7 is E0076's look-5,480 state) | +0.000864 [−0.000459, 0.002200]; against the own-segment raw state +0.001366 [0.000054, 0.002700] |

- **Means.**
  - E0076: EMA 0.96311833, raw 0.96286289.
  - E0077: EMA 0.96259464, raw 0.96226001.
  - E0078: 0.96299969.
  - E0079: EMA 0.96309045, raw 0.96088641.
  - E0080: EMA 0.96358592. Its registered raw is 0.9627222; its own-segment raw is 0.96221972.

  Every ledger and result rounding is correct. The per-graph median deltas are +0.001374, +0.001296, +0.001431, +0.001350 and +0.002903. E0080's median exceeds its mean because 40 graphs gain (mean +0.0053) while 23 lose about as much (mean −0.0049).
- **Selections**, from my own splices of the sealed curve files (`np.argmin`, earliest minimum; no ties anywhere):
  - E0076: looks 0–2,880 from E0070 (`3d7c003d…`, `d9fcdaad…`), 2,881–4,320 from E0073 (`aa4d9f0e…`, `ae918c70…`), then its own segment. Selections: EMA 5,649 / 5,724 (25.5227 / 25.1416), raw 5,480 / 5,710 (25.8683 / 25.5155). Truncated to looks 0–4,320, they are E0073's 4,312 / 4,288 and 4,208 / 4,124.
  - E0077: EMA 5,747 / 5,711 (25.4731 / 25.2430), raw 5,440 / 5,738 (25.6427 / 25.5652).
  - E0079: EMA 5,751 / 5,758 (25.3949 / 25.3468), raw 5,606 / 5,311 (26.3116 / 26.1138).
  - E0080: the 7,201-look splice (E0070, E0073, E0076's segment, its own) equals the sealed `spliced_curves.json` bitwise. Selections: EMA 6,929 / 7,156 (25.3533 / 24.5033), raw 5,480 / 6,448 (25.8683 / 25.2388). Truncated to looks 0–5,760, they are E0076's selections.
  - Loaded states: the plans' loaded-state NLLs equal the curve files and the gating keys' recorded values, with zero difference. For E0073's look 4,320 these are 26.37264060974121 / 28.15408706665039 and 26.108692169189453 / 27.965150833129883; for E0076's look 5,760, 25.888389587402344 / 27.8009033203125 and 25.270450592041016 / 27.437660217285156.
  - Every selected checkpoint (`fit/segment_best_*.pt`), E0078 average and end state hashes to its record's table.
- **Learning rates and gradients.**
  - The per-update lr logs are constant at 0.0005 (E0076, E0079, E0080) and 0.00025 (E0077) on all 276,480 updates. E0077's rate-ratio gate passed with largest ratios 0.49999 (seed 7, `second_glob.weight`) and 0.809 (seed 17, `mlp.0.weight`) on the single-tensor CPU Adam path.
  - No pre-clip gradient norm exceeded 10⁴; the maxima ran from 2,829 to 6,189. The clip was active on 3.5% / 7.0% of updates in E0076, 2.3% / 4.8% in E0077, 3.7% / 6.9% in E0079 and 5.1% / 10.2% in E0080.
- **Threshold diagnostics (threshold only, `default_rng(20261204)`)**, primary against E0073 EMA. Each cell is unresolved unless an interval is shown.

  | Record | Split-half, re-calibrated | Leave-one-out, re-calibrated | Split-half, control locked | Leave-one-out, control locked |
  | --- | ---: | ---: | ---: | ---: |
  | E0076 | +0.000763 | +0.001682 [0.000630, 0.002776] | +0.000176 | +0.000844 |
  | E0077 | −0.000293 | +0.000796 | −0.000880 | −0.000042 |
  | E0078 | +0.001084 | +0.000475 | +0.000497 | −0.000363 |
  | E0079 | +0.001158 | +0.001716 [0.000450, 0.002995] | +0.000570 | +0.000878 |
  | E0080 | +0.001301 | +0.001156 | +0.000714 | +0.000318 |

  In-sample cutoff optimism per state (mean F1 at the in-sample argmax minus leave-one-out): E0073 0.00084, E0076 0.00024, E0077 0.00061, E0078 0.00133, E0079 0.00018, E0080 0.00124.
- **Fragility** (descriptive; no primary is within 1 SE of the margin):

  | Record | Jackknife range | Most favourable removed, k = 1, 2, 3, 5 |
  | --- | --- | --- |
  | E0076 | [0.000880, 0.001337] | 0.000880, 0.000743, 0.000613, 0.000381 |
  | E0077 | [0.000398, 0.000841] | 0.000398, 0.000250, 0.000106, −0.000194 |
  | E0078 | [0.000782, 0.001190] | 0.000782, 0.000631, 0.000519, 0.000286 |
  | E0079 | [0.000827, 0.001292] | 0.000827, 0.000629, 0.000465, 0.000191 |
  | E0080 | [0.001349, 0.001806] | 0.001349, 0.001183, 0.001033, 0.000738 |

- **Descriptive contrasts** (EMA unless stated, graph-paired, `default_rng(20261202)`, each at its own look and cutoff unless stated):

  | Contrast | Mean [95% interval] | Seeds 7 / 17 | Called |
  | --- | --- | --- | --- |
  | E0077 − E0076 (Q16 input) | −0.000524 [−0.001796, 0.000685] | −0.000583 / −0.000464 | unresolved |
  | E0077 − E0076 at E0076's cutoffs | −0.001033 [−0.002010, −0.000082] | −0.001433 / −0.000632 | resolved |
  | E0078 − E0076 (Q16 input) | −0.000119 [−0.000984, 0.000679] | +0.000178 / −0.000415 | unresolved |
  | E0078 − E0076 at E0076's cutoffs | −0.000738 [−0.001421, −0.000085] | −0.000752 / −0.000723 | resolved |
  | E0079 − E0076 (Q16 input) | −0.000028 [−0.001069, 0.001044] | +0.000655 / −0.000710 | unresolved |
  | E0079 − E0076 at E0076's cutoffs | −0.001519 [−0.002670, −0.000326] | −0.000391 / −0.002648 | resolved |
  | E0080 − E0076 (matched) | +0.000468 [−0.000687, 0.001596] | +0.000656 / +0.000280 | unresolved |
  | E0080 − E0076 at E0076's cutoffs | +0.000070 [−0.001016, 0.001183] | +0.000409 / −0.000268 | unresolved |
  | E0077 raw − E0076 raw | −0.000603 [−0.002075, 0.000800] | −0.000752 / −0.000454 | unresolved |
  | E0079 raw − E0076 raw | −0.001976 [−0.003371, −0.000528] | −0.002289 / −0.001664 | resolved |
  | E0080 raw − E0076 raw (registered raw) | −0.000141 [−0.001148, 0.000814] | 0 (same state) / −0.000281 | unresolved |
  | E0080 own-segment raw − E0076 raw | −0.000643 [−0.002249, 0.000944] | −0.001005 / −0.000281 | unresolved |
  | E0078 − E0076 raw | +0.000137 [−0.001160, 0.001458] | +0.000033 / +0.000241 | unresolved |
  | E0076 − E0075 | +0.001468 [0.000159, 0.002854] | +0.001498 / +0.001438 | resolved (graphs 30–33–1, median −0.000023) |
  | E0078 − E0077 | +0.000405 [−0.000680, 0.001541] | +0.000761 / +0.000049 | unresolved |
  | E0080 − E0079 (different budget, pool and stream) | +0.000495 [−0.000751, 0.001758] | +0.000001 / +0.000990 | unresolved |
  | E0073 − E0070 (as in batch 15; E0070 on H0001's host grids, cutoffs 0.52 / 0.65) | +0.002818 [0.001414, 0.004220] | +0.002485 / +0.003151 | resolved |
  | E0080 − E0077 (new) | +0.000991 [−0.000092, 0.002109] | +0.001239 / +0.000744 | unresolved |
  | E0080 − E0078 (new) | +0.000586 [−0.000435, 0.001630] | +0.000478 / +0.000695 | unresolved |
  | E0080 − E0070 (new, host grids) | +0.004372 [0.002669, 0.006048] | +0.004469 / +0.004276 | resolved |
  | E0080 − E0066 (new, host grids) | +0.006994 [0.005008, 0.008960] | +0.007858 / +0.006130 | resolved |

- **NLL and dynamics claims.** All reproduce from the sealed curves and free-F1 curves:

  | Record | EMA minimum looks (looks before end) | EMA minima (7 / 17) | Step against the pre-segment minimum | EMA-NLL slope, last 240 looks | Raw-NLL slope | Fixed-cutoff EMA F1 slopes per 10,000 updates |
  | --- | --- | --- | --- | --- | --- | --- |
  | E0073 (reference) | 4,312 / 4,288 (8 / 32) | 26.217 / 25.946 | — | −0.33 / −0.31 | −0.53 / −0.63 | +0.00003, +0.00007 / +0.00002, +0.00005 |
  | E0076 | 5,649 / 5,724 (111 / 36) | 25.523 / 25.142 | −0.69 / −0.80 | −0.16 / −0.38 | −0.01 / −0.57 | +0.00004, +0.00003 / +0.000003, +0.00002 |
  | E0077 | 5,747 / 5,711 (13 / 49) | 25.473 / 25.243 | −0.74 / −0.70 | −0.20 / −0.25 | −0.06 / −0.55 | +0.000002, +0.00005 / +0.00009, +0.00001 |
  | E0079 | 5,751 / 5,758 (9 / 2) | 25.395 / 25.347 | −0.82 / −0.60 | −0.06 / −0.27 | +0.36 / −0.43 | −0.00008, −0.00010 / −0.00002, −0.00003 |
  | E0080 | 6,929 / 7,156 (271 / 44) | 25.353 / 24.503 | −0.17 / −0.64 (against E0076) | +0.03 / −0.21 | +0.20 / +0.08 | +0.00007, +0.00005 / −0.00004, −0.00007 |

  Slopes are in nats per 100,000 updates. The F1 pairs are at cutoffs 0.52 / 0.58 then 0.54 / 0.64.
  - The E0077 − E0076 NLL differences (−0.050 / +0.101 EMA minimum, −0.226 / +0.050 raw minimum, −0.72 / −0.17 raw at look 5,760) reproduce.
  - So do E0078's averaged-state NLLs (25.671 / 25.283; −0.073 / −0.072 against the mean of the 30 inputs, +0.077 / +0.141 against their minimum, +0.148 / +0.141 against E0076's selected looks).
  - So do the distances: E0078's average lies 0.33% / 0.85% from E0076's selected state and 0.79% / 1.07% from its look-5,760 state, with inputs 0.45% / 0.59% from the average on average. The end states lie 7.1% / 8.7% (E0076), 4.3% / 5.4% (E0077), 6.8% / 9.9% (E0079) and 12.4% / 18.4% (E0080) from E0073's, and 3.5% / 4.3% (E0077), 3.0% / 4.8% (E0079) and 5.3% / 10.0% (E0080) from E0076's.
  - The training-subset NLLs, error-taxonomy counts, free versus true-prefix gaps and ablation ranges quoted in all five results reproduce from the sealed summaries.
- **Manifests and read-back.** All five digests match the records:

  | Record | Manifest | Files | Bytes |
  | --- | --- | ---: | ---: |
  | E0076 | `326747d5…` | 638 | 265,470,441 |
  | E0077 | `c07d6cf0…` | 644 | 268,027,696 |
  | E0078 | `a71d1a17…` | 111 | 7,818,922 |
  | E0079 | `6bc142b1…` | 660 | 277,134,875 |
  | E0080 | `5a28996f…` | 641 | 267,757,468 |

  - All 2,694 listed files (1,086,209,402 bytes) re-hash cleanly, and every `*-verify-stdout.txt` reports `readback: passed`.
  - The only unlisted files are the declared exclusions (`pipeline-status.json`, `pipeline.log`) and the separately sealed smoke trees. Their six manifests (E0077 has two) re-verify as well: `0e7638c9…`, `0baba5f7…`, `02069ef7…`, `1c4e9b23…`, `a65218cb…` and `18d027a2…`.
  - The dense archives hold 120 EMA and 120 raw states per seed in each training record (looks every 12 of the segment). All preflight, post-fit and truncation gate files record `passed: true`; the only `false` leaves are the descriptive Adam-path flags (`capturable`, `differentiable`) in E0077's rate-ratio record.

## Findings (none blocking)

1. **Medium. Contrasts at a reference's own cutoffs favour that reference, and three results read them as evidence of inferiority. The batch's two resolved gains also rest on in-sample cutoffs.**
   - A contrast "at E0076's cutoffs" scores the candidate at E0076's in-sample argmax. It equals the own-cutoff contrast minus the candidate's loss from a foreign cutoff, and that loss is non-negative by construction. Here it is 0.000509 (E0077), 0.000619 (E0078), 0.001491 (E0079) and 0.000397 (E0080). Those losses are the size of in-sample cutoff optimism on this set: 0.0002–0.0013 per state here by leave-one-out, and 0.001–0.0015 in E0030.
   - So the resolved deficits at E0076's cutoffs do not show that those states are worse than E0076: −0.0010 (E0077), −0.0007 (E0078) and −0.0015 (E0079). The informative contrasts are the symmetric own-cutoff ones (−0.0005, −0.0001, −0.00003), and none is resolved. The same applies to readings at E0073's cutoffs, as the batch-15 review noted for the control-locked convention.
   - Conversely, E0080 − E0073 is unresolved in all four threshold cross-fit conventions (+0.0013 and +0.0012 re-calibrated, +0.0007 and +0.0003 control-locked), and so is its common-cutoff primary (+0.0011). E0080's in-sample optimism (0.00124) exceeds E0073's (0.00084). E0076 − E0073 is resolved only under re-calibrated leave-one-out (+0.0017).
   - **No decision depends on this.** Q16 and B16 used the registered own-cutoff contrasts, none of which was positive on both seeds, and nothing was promoted.
   - Remedy: corrections 5, 8, 9 and 15.
2. **Medium. E0079's "not yet fitted" reading is contradicted by its own sealed training-loss split, and its distance reading is overstated.**
   - Over the last 12 looks the new rows' training loss is 29.06 / 29.50 (seed 7 / 17), 0.43 / 0.46 above the original rows' 28.63 / 29.04, as the result says.
   - But the train-extra-03 rows sit at 29.14 / 29.55 in the same window, 0.51 above the original rows, at 1,800 presentations each against the new rows' 360.
   - The new rows started 0.72 / 0.81 nats above train-extra-03 in the first 12 looks. They were within 0.03 / 0.10 of it by looks 5,021–5,032, and level with it at the end. In E0076 too, train-extra-03 sat 0.45 / 0.46 above the original rows at the end.
   - The gap to the original rows is therefore a row-group difference that train-extra-03 shares, not under-exposure of the new data. Within this segment the new data were fitted as far as train-extra-03.
   - "Move the lineage well away from E0076's" is overstated. E0079's end states are 3.0% / 4.8% (relative L2) from E0076's, the same scale as E0077's 3.5% / 4.3%, which differs from E0076 only in the rate.
   - Remedy: corrections 10, 11 and 19.
3. **Low. E0080's result misstates the counting rule and overstates two readings.**
   - "Three of the four counting criteria hold … and minimum not in looks 0–5,760." The rule has three criteria, and two hold. The minimum's location is the declared-case condition. The sealed `counting.criteria` carries it as a fourth key, which is probably where the phrase came from.
   - "Training loss keeps falling faster than development loss" holds on seed 7 only. From E0076's selected looks to E0080's:
     - the training-subset EMA NLL on pool rows 0–63 fell 0.77 (seed 7) and 0.45 (seed 17);
     - on train-extra-03 rows it fell 0.21 and 0.23;
     - the development EMA minimum fell 0.17 and 0.64.

     Over the last 240 looks the per-look training loss fell 0.36 / 0.40 against a development raw-NLL fall of 0.19 / 0.60. On seed 17 development fell faster on every measure.
   - "Near its development optimum at 1.38 M updates" overstates the NLL side. Seed 7's EMA NLL has flattened (slope +0.03, minimum 271 looks before the end), but seed 17's is still falling (−0.21, minimum 44 looks before the end). What is flat is F1 (fixed-cutoff slopes within ±0.00007 per 10,000 updates).
   - The contrast table labels "E0080 EMA − own raw" a registered secondary. The plan registers only raw − E0073 raw.
   - Remedy: corrections 12–17.
4. **Low. Smaller text issues in E0076, E0077, E0078 and the README.**
   - E0076's runner deviation and both E0076's and E0077's archive notes say the dense archive holds EMA states. It holds EMA and raw states, 120 looks each per seed, as the plan registered. E0079 and E0080 do the same.
   - E0076 − E0075 (+0.001468, resolved) is carried by a minority of graphs: 30 favour E0076 and 33 favour E0075, with a per-graph median of −0.000023. "Beat" holds for the mean but should say this.
   - E0076's reading quotes E0073 − E0070 as an unpaired difference of means. The graph-paired value, reproduced here on H0001's host grids, is +0.002818 [0.001414, 0.004220], resolved.
   - E0078's matched contrast (−0.0001) lies just below, not at the bottom of, its planned band of 0 to +0.001.
   - E0076's README row derives the trigger's not tripping from where the selections fell ("…, so the saturation trigger did not trip"). The trigger is the sign of E0076 − E0073 on both seeds; the selection location is only a precondition.
   - Remedy: corrections 1–4, 6, 7 and 18.
5. **Info. Superseded pre-launch source snapshots.**
   - E0076 (one), E0078 (two) and E0079 (one) archived earlier snapshots whose main module differs from the committed one. The diffs touch only the provenance stage: the source-scan review strings (E0076, E0079) and, in E0078's first snapshot, the expected count of locked inputs (15 against the plan's 14, which made that provenance run fail, as it should).
   - In every record the provenance run immediately before the real preflight and launch used the committed sources. Every preflight, fit and score snapshot equals the committed runner.
   - E0079's smoke test ran on the superseded snapshot; the difference is text only. No action.
6. **Info. E0076's worker deleted a scratch file.** It removed `pipeline-status.json.tmp`, which it had created seconds earlier, against the plan's "nothing is deleted" rule. It was disclosed in `repair-log.json` and the result, and no evidence file was affected. E0077's plan then required status writes in place or under a never-removed scratch name. No later record logs a deletion.
7. **Info. E0080's generated worker report contradicts its provenance.** Its deviation list says "HEAD at launch equals the launch commit". `provenance.json` and the worker's pre-launch notes record HEAD `9340900`, a STATE-only commit after `463700c`. The result states this correctly. The report is sealed, so no action.
8. **Info. The role instructions conflict.**
   - `CLAUDE.md` imports `AGENTS.md`. Since `dedc24f` (08:10Z, 14 December) that file specifies Claude Opus 5.5 at `high` for the coordinator and Claude Sonnet 5.5 at `high` for the coding agent.
   - `AGENTS_claude.md`, `guidelines_claude.md` and `CYCLE.md`'s user constraints specify `medium` and `low`. E0076–E0080 ran their workers at `low`, and each record says so.
   - Every number reproduces, so the evidence is unaffected. The user should say which file governs (item 5).
9. **Info. Tooling.** As in batch 15, `tools/recompute_primary.py` hard-codes `attempt-01/` for the control and the `validation_nll_by_epoch` key. It also cannot score a raw secondary whose selection falls in a predecessor's looks (E0080, seed 7). Scoring E0080's `raw/` grid gives +0.001174, not the registered +0.001676, which needs E0076's seed-7 raw grid. An option to take one seed's grid from a predecessor would fix this.
10. **Info. The count includes a zero-training record.** E0078 cost 250 s of scoring. The batch-16 proposal registered it as a counted record, and it meets the rule. The seven consecutive non-improvements are six training segments and one averaging diagnostic.

## Required text corrections

Each item gives the exact current text, which occurs exactly once in the named file (checked at `bccee0a`), and its replacement.

**E0076 `result.md`**

1. Old: `a dense-state hook added (EMA states archived every 12 looks)` New: `a dense-state hook added (EMA and raw states archived every 12 looks)`
2. Old: `and the dense EMA states are listed in the manifest.` New: `and the dense EMA and raw states (120 looks each per seed) are listed in the manifest.`
3. Old: `raised mean F1 by about 0.0028 (0.9620315 against 0.9592137, unpaired)` New: `raised mean F1 by +0.002818 [0.001414, 0.004220] (graph-paired on H0001's host grids, batch-16 review)`
4. Old:
   ```text
   continuing at 0.0005 for 276,480 more updates beat cooling E0073's last 69,120 updates to zero.
   ```
   New:
   ```text
   continuing at 0.0005 for 276,480 more updates beat cooling E0073's last 69,120 updates to zero on the mean, though more graphs favour E0075 (33 against 30; per-graph median −0.00002).
   ```

**E0077 `result.md`**

5. Old:
   ```text
   At E0076's cutoffs the deficit is −0.0010 and resolved, so at a common cutoff the 0.00025 states score below the 0.0005 states.
   ```
   New:
   ```text
   At E0076's cutoffs the deficit is −0.0010 and resolved, but those cutoffs are E0076's in-sample optimum, so that contrast favours E0076 by construction (E0077 gives up 0.0005 by not using its own cutoffs); it does not show that the 0.00025 states are worse.
   ```
6. Old: `and the dense EMA states are listed in the manifest.` New: `and the dense EMA and raw states (120 looks each per seed) are listed in the manifest.`

**E0078 `result.md`**

7. Old: `the result, −0.0001 (unresolved, seeds split), is at the bottom of that band.` New: `the result, −0.0001 (unresolved, seeds split), is just below that band.`
8. Old:
   ```text
   At E0076's own cutoffs the average is −0.0007 and resolved, so most of the matched contrast's recovery comes from re-calibrating the cutoff (seed 7 0.65 → 0.63, seed 17 0.56 → 0.51).
   ```
   New:
   ```text
   At E0076's own cutoffs the average is −0.0007 and resolved, but those cutoffs are E0076's in-sample optimum, so that contrast favours E0076 by construction: the average gives up 0.0006 by not using its own cutoffs (0.63 and 0.51 against E0076's 0.65 and 0.56).
   ```

**E0079 `result.md`**

9. Old:
   ```text
   At E0076's own cutoffs E0079 is −0.0015 and resolved (seed 17 −0.0026), so the matched tie depends on re-calibration (seed 17's cutoff moves 0.56 → 0.62).
   ```
   New:
   ```text
   At E0076's own cutoffs E0079 is −0.0015 and resolved (seed 17 −0.0026), but those cutoffs are E0076's in-sample optimum, so that contrast favours E0076 by construction: E0079 gives up 0.0015 by not using its own cutoffs (seed 17's is 0.62 against E0076's 0.56).
   ```
10. Old:
    ```text
    The larger pool is not yet fitted at this budget: each new graph was presented 360 times, and at the end its training loss is 0.43–0.46 nats above the original rows' (29.06 / 29.50 against 28.63 / 29.04).
    ```
    New:
    ```text
    Each new graph was presented 360 times. Over the last 12 looks its training loss is 0.43–0.46 nats above the original rows' (29.06 / 29.50 against 28.63 / 29.04) but level with the train-extra-03 rows' (29.14 / 29.55 at 1,800 presentations), after starting 0.7–0.8 nats above them. The gap to the original rows is a row-group difference that train-extra-03 shares, not evidence that the larger pool is under-fitted (batch-16 review).
    ```
11. Old:
    ```text
    the new data and the fresh stream move the lineage well away from E0076's without a better development optimum.
    ```
    New:
    ```text
    the new data and the fresh stream move the end state about as far from E0076's as halving the rate did (E0077: 3.5% and 4.3%), without a better development optimum.
    ```

**E0080 `result.md`**

12. Old:
    ```text
    - Three of the four counting criteria hold: both seeds positive, lower bound above zero, and minimum not in looks 0–5,760. The gain is about a third of the margin, so E0080 is not promoted.
    ```
    New:
    ```text
    - Two of the three counting criteria hold (both seeds positive, lower bound above zero), and neither seed's EMA minimum lies in looks 0–5,760. The gain is about a third of the margin, so E0080 is not promoted.
    ```
13. Old: `The extra budget added at most a little over E0076.` New: `The step over E0076 is unresolved (upper bound +0.0016).`
14. Old: `| E0080 EMA − own raw (registered secondary) |` New: `| E0080 EMA − own raw (descriptive) |`
15. Old: `But the step over E0076 is unresolved, and it vanishes at E0076's cutoffs (+0.00007, seeds split).` New: `But the step over E0076 is unresolved, and at E0076's cutoffs, which favour E0076 by construction, it is +0.00007 with the seeds split.`
16. Old: `The rate-0.0005 lineage is near its development optimum at 1.38 M updates.` New: `At 1.38 M updates the rate-0.0005 lineage's free F1 is flat; seed 7's EMA NLL has flattened, and seed 17's is still falling.`
17. Old: `Training loss keeps falling faster than development loss.` New: `Training-subset NLL fell more than development NLL on seed 7 (pool rows 0.77 against 0.17 nats) but less on seed 17 (0.45 against 0.64).`

**README.md**

18. Old: `Selections in its own segment (EMA looks 5,649 / 5,724), so the saturation trigger did not trip.` New: `Selections in its own segment (EMA looks 5,649 / 5,724); positive on both seeds, so the saturation trigger did not trip.`
19. Old: `each new graph presented 360 times, its end training loss 0.43–0.46 nats above the original rows'` New: `each new graph presented 360 times, its end training loss 0.43–0.46 nats above the original rows' but level with train-extra-03's (1,800 presentations), so not a sign of under-fitting`
20. Set the review column of E0076, E0077, E0078, E0079 and E0080 from `Pending (batch 16)` to `[Batch 16](reviews/batch-16.md)` (five table rows).

## Stopping versus a further batch

**Recommendation: stop now and run C0002**, with E0073 EMA as the final candidate and B0000 as the initial reference, as the batch-16 proposal anticipated. The evidence follows.

**The incumbent lineage's budget lever is spent.** Each 276,480-update step returns about 0.4 of the previous one:

| Step | Updates (rate) | EMA F1 step, graph-paired | Seeds 7 / 17 | EMA-NLL minimum step (7 / 17) |
| --- | --- | --- | --- | --- |
| E0070 → E0073 | 552,960 → 829,440 (0.001 → 0.0005) | +0.002818 [0.001414, 0.004220] | +0.002485 / +0.003151 | −1.55 / −1.38 |
| E0073 → E0076 | → 1,105,920 (0.0005) | +0.001087 [0.000030, 0.002142] | +0.001328 / +0.000845 | −0.69 / −0.80 |
| E0076 → E0080 | → 1,382,400 (0.0005) | +0.000468 [−0.000687, 0.001596] | +0.000656 / +0.000280 | −0.17 / −0.64 |

- The F1 step ratios are 0.39 and 0.43. Continuing geometrically, all further segments together would add about +0.0003–0.0004 beyond E0080. That puts the lineage's limit near +0.0019 over E0073, well under the 0.005 margin.
- The fixed-cutoff F1 slopes at E0080's end straddle zero (within ±0.00007 per 10,000 updates).
- Seed 7's EMA NLL has flattened. Seed 17's still falls, but falling development NLL has repeatedly come without an F1 gain in this program (first seen in E0041).
- The parameters keep drifting (E0080's end states are 12.4% and 18.4% from E0073's) with no F1 return.

**Every batch-16 factor was null.** In matched contrasts against E0076, rate 0.00025 gave −0.0005 (both seeds negative), the tail average −0.0001 (seeds split) and the 24,576 pool −0.00003 (seeds split). These close off the rate ladder below 0.0005 (and the schedule lever with E0072 and E0075), iterate averaging (with E0060's EMA decay) and pool size beyond 12,288 (with E0054, E0067 and E0070).

**Qualifying is practically out of reach.**
- The best batch-16 state is +0.0016 over E0073, and its resolution depends on in-sample cutoffs (finding 1).
- A further record needs +0.005 against E0073 with a paired SE of 0.0005–0.0007. Even at a true gain of +0.003 it would clear the margin with probability about 0.002; it needs a true gain above +0.004 for about a 10% chance.
- No ordinary-track lever left has shown anything near +0.0025 beyond E0080. The free versus true-prefix gap (0.0050–0.0055) is the one large known error left, and closing all of it would only just reach the margin.

**Continuing has a cost.**
- Reaching the registered 15-count stop needs eight more records, about 8–10 days on this host (19–23 h fits plus reviews), with an expected number of promotions near zero.
- The 64 development graphs have now informed about 80 records.
- C0002 is the only remaining evidence that can change the program's conclusions. In particular it can test E0073's narrow promotion: the batch-15 conditional estimate was +0.0040, and A0001 found development optimism of about 0.005 for earlier states.

**If the user nevertheless continues**, these are the least-bad ordinary-track experiments, ranked, with a closing rule. Each is registered against E0073 EMA, with E0080 as the matched reference (same start state, stream and budget):
1. **E0081, exposure-bias fine-tuning.** Resume E0076's end state for 276,480 updates at 0.0005 on the continued stream, with a declared generated-prefix mixture (scheduled sampling of the decoder's own prefix on a fixed fraction of batches). It targets the free versus true-prefix gap, about 0.005 at E0080. Closing half of it would leave a cumulative gain of about +0.004 over E0073. Qualifying chance about 0.02–0.05.
2. **E0082, a function-preserving capacity step at long budget.** Widen the first pair-scorer branch from 32 to 64 hidden units, with zero-initialised new output weights, at E0076's end state, then run the same segment and stream. The motivation is E0057's branch × budget interaction (+0.0077), the only lever whose effect grew with budget. Against it: E0050's width step and E0061's second branch were null or sub-margin. Qualifying chance about 0.01–0.03.
3. **Closing rule (register before E0081).** If neither is promoted, the batch-17 review runs and the program stops and runs C0002, whatever the count; it does not continue to 15. If exactly one of E0081 and E0082 has a matched contrast that is positive with both seeds positive, E0083 resumes that record's end state for one further segment on its stream, judged against E0073 and with that record as matched reference. If both qualify, E0083 combines them from E0076's end state with E0080 as the matched reference. The user's instruction to continue should include this closing rule, since it replaces the 15-count stop.

**Not recommended:**
- further budget on the rate-0.0005 lineage (its geometric limit is above);
- rates below 0.0005 (E0077) and schedule variants (E0072, E0075);
- weight or EMA averaging (E0078, E0060);
- pools beyond 12,288 graphs (E0079, E0054, E0067, E0070);
- the 6,144 lineage (E0074);
- beam decoding (E0049);
- a same-host rerun of E0071.

Unfreezing the decoder and the latent-bottleneck track lie outside the ordinary track. Each would change the research question and need a separately registered regime with its own scores. They are the user's decisions, and neither should precede C0002.

## Items for the user

Item 1 blocks the next coordinator action. Items 2 and 4 block the C0002 freeze but not publication of this review. Items 3 and 5 are not blocking.

1. **Stop now and freeze C0002, or continue (blocking).**
   - **This review's recommendation: stop.** The coordinator freezes C0002 with **E0073 EMA as the final candidate**. Nothing has been promoted since 12 December, so the incumbent stands: seed 7 at look 4,312 and cutoff 0.62 (`49ad3382…`), seed 17 at look 4,288 and cutoff 0.60 (`1ff96745…`), development F1 0.9620315. B0000 is the initial reference. The coordinator then completes and audits the draft runner, as the withdrawal note describes, and runs C0002 once. C0002 needs your go-ahead.
   - **Alternative.** Continue with the contingent batch 17 above and its closing rule (about 2–3 days). Or continue to the registered 15-count stop: eight more records, about 8–10 days, with expected promotions near zero.
2. **C0002 comparators (blocking for the freeze).** All are descriptive only and are frozen in the C0002 manifest before the draw.
   - **Recommended: E0066 EMA**, the previous incumbent. It tests E0073's narrow promotion (+0.005440; conditional estimate +0.0040) on fresh graphs.
   - **Recommended: E0058 EMA.** It tests E0066's narrow promotion.
   - **Optional: E0071 EMA** (0.9607507), the arm64-trained rate-0.001 sibling at equal budget, and **E0055 EMA**, which links to A0001.
   - **New, optional but recommended: E0080 EMA**, the closing state of the incumbent lineage (0.9635859; +0.001554 over E0073 on development, resolved but cutoff-dependent). At 256 graphs C0002's paired SE should be about half the development SE (roughly 0.0004), so C0002 can test whether the sub-margin continuation gains survive on fresh graphs. E0080 was the registered closing record, not picked after the fact, but its development value is the best of five correlated batch-16 states and carries the larger in-sample cutoff optimism (0.00124 against E0073's 0.00084). The manifest must state that no C0002 outcome can replace E0073 as the final candidate.
   - **Not recommended: E0076 EMA**, whose information E0080 subsumes (E0080 − E0076 is unresolved), nor E0077, E0078 or E0079 (null factors), nor E0072, E0074 or E0075 (as in batch 15).
3. **The 0.005 margin (not blocking).** Keep it. Three successive promotions cleared it narrowly (E0058, E0066, E0073). In-sample cutoff optimism on these 64 graphs is 0.0002–0.0013 per state, so a smaller margin would mostly promote calibration noise; batch 16's resolved gains (E0076, E0080) do not survive threshold cross-fitting in most conventions. If you continue, any change would be registered prospectively and would not re-adjudicate earlier records.
4. **C0002's overlap check (blocking for the freeze).** The C0002 cohort must be checked by ordered-cover fingerprint and by dual fingerprint against:
   - all 512 pilot graphs. Their fingerprints are recorded in the split file, so no payload needs reading.
   - train-extra-01 to -05: manifests `b4598dd4…`, `4a63f7e4…`, `0c1b6da9…`, `fcd3e730…` and `8bc58cec…`;
   - the 256 A0001 graphs, seeds 200,001–200,256.

   The seed ranges are disjoint by construction (the confirmation range starts at 1,000,000; training seeds end at 124,192). Freeze the host and environment in the manifest: Intel i7-8700B, torch 2.2.2, `.venv-intel`. H0001 found every locked-cutoff score host-independent, but 12 off-cutoff cells differed across hosts.
5. **Which role instructions govern (not blocking).** `AGENTS.md`, which `CLAUDE.md` loads, now says coordinator Opus 5.5 at `high` and coding agent Sonnet 5.5 at `high`. `AGENTS_claude.md`, `guidelines_claude.md` and `CYCLE.md` say `medium` and `low`, and every batch-16 worker ran at `low` (finding 8). Please say which applies to the C0002 worker and to any further records.

