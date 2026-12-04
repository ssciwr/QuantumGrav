# Batch 10 independent review

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0046–E0050 at `207b08ae3e9a968272cfa71af55420682cf2947d`.

**Verdict.** All five records are cleared, and none is withheld. E0048 is a valid promotion, so it stays the incumbent at 0.9198438 development F1.

- **Counts.** The counts of consecutive valid non-improvements are 2, 3, 0, 1 and 2, as recorded.
- **Reruns.** No refit or corrective rerun is required.
- **Corrections.** Text corrections are needed in all five result files and in the ledger. None changes a decision.

The main findings:

- **E0048's promotion.** It is valid under the registered rule against E0044.
  - Two factors changed together: hidden width and update budget.
  - The pre-launch amendment touched only the descriptive truncation arm. It was made before any E0048 output existed, so it was outcome-blind.
  - The prefix gate against E0047 is genuine.
  - The gain holds under cross-fitted cutoffs, on both split halves and under jackknife deletion.
- **E0047's input-width error.** The plan's `nn.Linear(45, 48)` contradicted its own definition of a 15-wide input. The worker followed the definition and recorded the deviation 3.7 s before preflight and 99 s before the fit began. Accepting the record without a rerun is sound. The inconsistency should have been escalated before launch, as was later done for E0048. The deleted smoke directory has no evidential impact.
- **E0049's beam.** It implements the registered rule. The width-1 gate is genuine: it checks against the historical `rollout`, an independent implementation. No target enters decoding. The record's "confidently wrong" interpretation is not supported by the evidence and is corrected below.
- **E0050's start identity.** It is verified. Two passages are corrected below:
  - the update-1 deviation text, which is factually wrong;
  - the claim that "width saturates at 96", which is overstated. The second block keeps lowering training loss while late development NLL worsens.
- **Scope.** The reviewer re-hashed every archive file and recomputed every contrast from the sealed grids. It read no pilot test payloads or scores and no confirmation data. It wrote nothing.

| Record | Result reviewed | Paired development F1 difference and 95% interval |
| --- | --- | ---: |
| [E0046](../experiments/E0046/result.md) | Valid non-improvement versus E0044 | +0.0020299 [−0.0015617, 0.0054761] |
| [E0047](../experiments/E0047/result.md) | Valid non-improvement versus E0044; plan-text deviation accepted | +0.0034411 [−0.0000656, 0.0069870] |
| [E0048](../experiments/E0048/result.md) | Valid promotion over E0044, with two factors | +0.0091353 [0.0049533, 0.0132694] |
| [E0049](../experiments/E0049/result.md) | Valid null versus E0048 raw greedy | −0.0000583 [−0.0007632, 0.0006435] |
| [E0050](../experiments/E0050/result.md) | Valid non-improvement versus E0048 | +0.0000723 [−0.0036183, 0.0038677] |

## Replays and recomputation

**Method.** All contrasts were recomputed from the sealed per-graph grids and rows with the registered procedure:
- Seed differences are averaged within each graph.
- The 64 graphs are resampled 10,000 times with `default_rng(20261202)`, taking the 2.5 and 97.5 percentiles.
- The cutoff is the lowest-tie argmax on 0.01–0.99.
- The split-half permutation uses `default_rng(20261204)`.
- Leave-one-out cross-fits recompute the cutoff without each graph.

Every one of these sealed contrasts agrees to seven decimals:
- primary;
- EMA − control and EMA − own raw;
- matched − shuffled;
- truncation;
- the 2×2 contrasts;
- split-half and leave-one-out.

| Record | Primary, split-half cutoffs | Primary, leave-one-out cutoffs | EMA − control | EMA − own raw |
| --- | --- | --- | --- | --- |
| E0046 | +0.0021722 [−0.0013428, 0.0057209] | +0.0007462 [−0.0028322, 0.0042610] | +0.0046137 [0.0015141, 0.0077224] | +0.0025839 [0.0007661, 0.0044810] |
| E0047 | +0.0031036 [−0.0002467, 0.0064629] | +0.0033932 [0.0000789, 0.0067217] | +0.0059553 [0.0025835, 0.0092993] | +0.0025142 [0.0003788, 0.0046989] |
| E0048 | +0.0095773 [0.0056015, 0.0135551] | +0.0096942 [0.0055842, 0.0137704] | +0.0118234 [0.0079079, 0.0155532] | +0.0026881 [0.0007086, 0.0046812] |
| E0049 | −0.0001621 [−0.0006546, 0.0003126] | +0.0001167 [−0.0005498, 0.0007821] | beam EMA − greedy EMA: −0.0000696 [−0.0006495, 0.0005016] | — |
| E0050 | −0.0010830 [−0.0050854, 0.0028956] | −0.0025209 [−0.0063703, 0.0013453] | +0.0029126 [−0.0003396, 0.0061675] | +0.0028403 [0.0002600, 0.0052676] |

Matched − shuffled was +0.7799 (E0046), +0.7829 (E0047), +0.7904 (E0048), +0.7899 (E0049 beam) and +0.7894 (E0050). Every shuffle used a cyclic donor offset of 1.

**Selection.** Each selected look is the unique earliest raw-NLL minimum on the sealed raw curve, and the checkpoint's `epoch` field agrees.

| Record | Raw looks (7 / 17) | EMA looks (7 / 17) | Raw cutoffs (7 / 17) |
| --- | --- | --- | --- |
| E0046 | 1371 / 1361 | 1436 / 1435 | 0.53 / 0.49 |
| E0047 | 1379 / 1431 | 1440 / 1435 | 0.51 / 0.54 |
| E0048 | 1370 / 1320 | 1427 / 1415 | 0.64 / 0.66 |
| E0050 | 1440 / 1259 | 1440 / 1440 | 0.62 / 0.63 |

- Every cutoff is a unique argmax, so no tie-breaking was needed.
- E0044's locked 0.55/0.55 is also its own grid argmax.
- Every matched per-graph row equals its grid's argmax row.

**Control grids.** Each copied control grid is bit-equal to its source archive:
- E0044 raw inside E0046, E0047 and E0048;
- E0046 and E0047 raw inside E0048;
- E0048 raw inside E0050.

E0049 reads E0048's raw and EMA grids directly, and its per-graph rows equal them.

**Shared trajectories.** The sealed batch traces and O/D logs are identical for both seeds in each of these pairs:

| Run | Identical to |
| --- | --- |
| E0046, first 69,120 updates | E0044 |
| E0047 | E0044 |
| E0048, all 138,240 updates | E0046 |
| E0050 | E0048 |

So all four corners of the width × budget 2×2, and E0050, share graphs, seeds, pool, batch sequence and orientation.

**Prefix gates.** Over looks 0–720, these all equal the control's looks 0, 2, …, 1,440:
- E0046's raw NLL, EMA NLL and raw state hashes against E0044;
- E0048's against E0047.

**Truncation arms.**
- **E0046.** It selected looks 671 and 703, which are E0044's looks 1,342 and 1,406, at cutoffs 0.55/0.55. The contrast is exactly 0.
- **E0048.** It selected looks 648 and 706, which are E0047's looks 1,296 and 1,412, with equal state hashes. These are the looks the amendment named. At cutoffs 0.60/0.60 the arm gave:
  - +0.0044775 [0.0013092, 0.0077056] over E0044;
  - +0.0010365 [−0.0016758, 0.0037106] over E0047's sealed odd-look selections.

  Neighbouring near-minimum checkpoints of one trajectory therefore differ by about 0.001 F1.

**Start identity.** All sub-checks are true for both seeds: 23 in E0047, 25 in E0048 and 32 in E0050. They include:
- the encoder output after three passes, bitwise;
- the look-0 raw and EMA NLL;
- the global RNG state after construction;
- the generator draws;
- the zero `second_wide`/`second_wide2`;
- the update-1 and update-2 gradient pattern.

`install_wide` is byte-identical in E0047 and E0048, with `WIDE_IN = 15`.

**Data flow.**
- The widening blocks sit inside the encoder, ahead of the unchanged 16-dimensional per-atom code.
- The decoder residual (`key(codes) @ query(codes)ᵀ` plus the pair MLP) reads codes only.
- No batch-10 change adds a path around the latent.

**E0049 beam.** `beam.py` matches the registered rule:
- the greedy proposal uses the existing `σ(ℓ + r) > q` comparison;
- shifted logits are in float64;
- there are K = 4 flips of the smallest |s|, ordered by |s| then index, or all t when t < 4;
- candidates go through accept-and-block;
- duplicates are merged within a hypothesis; cross-hypothesis duplicates cannot occur;
- a stable top-W prune is ordered by hypothesis rank, then expansion order;
- the top hypothesis is returned.

The gates were these:
- **Width 1.** The beam's output is compared with `evaluate_decoding.rollout`, a separate implementation (digest `c89c8346…`). It was bitwise equal at all 99 cutoffs, for raw and EMA and both seeds.
- **Score gate.** It agreed within 1.1e-7.
- **Determinism.** It held.
- **Targets.** They enter only the metrics and the cutoff calibration, the same as for greedy.

Two outputs were recomputed:
- **Departures.** Departures from greedy at the selected cutoffs were 0.372% and 0.074% of steps.
- **Surviving hypotheses.** They averaged 3.968, which is (2 + 62·4)/63.

Across the whole grid, the largest difference in mean F1 between beam and greedy is 0.0026 (seed 7, cutoff 0.99).

**E0049's resolved leave-one-out row.** The row "beam EMA − greedy EMA, leave-one-out" reads −0.0016226 [−0.0021563, −0.0011012]. It comes almost entirely from seed 7 (−0.003215; seed 17 −0.000030).
- Beam EMA's leave-one-out cutoffs move among 0.55, 0.58 and 0.62, while greedy EMA's stay at 0.58.
- Under split-half cutoffs the same contrast is +0.0002559 [−0.0001755, 0.0007196].

This is cutoff instability on a flat grid, not a cost of the beam. The bootstrap treats the per-graph leave-one-out values as independent, which understates their uncertainty.

**E0050 after update 1.** This sealed table contradicts the result text. Against E0048 rebuilt in memory, after update 1:

| Status | Tensors |
| --- | --- |
| Differ in both seeds | `first.weight`, `first.bias`, `second.weight`, the three residual passes, `key.weight`, `mlp.0.weight`, `second_wide.weight` |
| Bitwise equal in both seeds | `first_wide`, whose gradient is zero in both runs; `query.bias`, `key.bias`, `mlp.0.bias`, `mlp.2`, `mlp.birth_gap_weight` |
| Seed-dependent | `second.bias`, `query.weight` |

`second_wide2` is nonzero after update 1. So the function diverges from update 1, not update 2.

**Descriptive claims checked.** These all reproduce from the sealed curves:
- the F1-curve slopes and maxima, NLL medians and minima, norms and ablation ranges in all four training records;
- the link counts and the target-substituted F1 of about 0.13 in E0049.

The exceptions are the corrections below.

## Launches and repairs

**E0046.** The real attempt had no failures. The smoke test needed two harness repairs, both preserved and logged:
- the gate readers now drop the `non_evidential` key;
- `argparse` now receives `--opt=value`.

Six smoke `validation_sweep.json` files lack the marker, as the record says.

**E0047.**
- **Input width.** The plan specified `nn.Linear(45, 48)`, ±1/√45 and 4,512 new values. It also defined the input as the existing 15-wide `cat(features, incoming@features, outgoing@features)`, "parallel" to `first`.
  - The worker implemented 15 inputs with ±1/√15, which is PyTorch's default law at the true fan-in, and 3,072 new values.
  - It recorded the deviation in `protocol-deviations.json` at 23:04:09Z. The preflight launched at 23:04:13Z and the fits at 23:05:48Z, so no outcome could inform the choice.
  - A 45-wide input would have meant two-hop features, which would confound width with receptive field.
  - The coordinator's acceptance without a rerun is sound. The worker should have halted for a coordinator decision, as the E0048 worker did, rather than resolving the contradiction itself.
- **Deleted smoke directory.** The worker deleted the first failed smoke directory, against the preservation rule. The error text survives in the sealed logs. The smoke test is non-evidential, and no real launch was affected.

**E0048.**
- **Amendment.**
  - The plan was registered at `33fc46b` (23:35:34Z) and amended at `69d37fd` (23:37:06Z).
  - The archive directory appeared at about 23:40Z, and the real preflight launched at 23:45:05Z.
  - The first worker wrote nothing.
- **Why it was legitimate.**
  - The original check ("must reproduce E0047's selection") was impossible, because E0047's selected looks are odd and the 96-update grid reaches only its even looks.
  - The replacement names looks 648 and 706, computed from E0047's already-sealed NLL curve.
  - It changes no primary, promotion criterion or selection rule.
- **Smoke-file edit.** The worker added the `non_evidential` marker in place to six smoke files after they were written. It is non-evidential, but in-place edits of archived files run against the preservation rule; use a sidecar marker in future.

**E0049.**
- An API usage limit interrupted the worker before the attempt directory existed; the directory appeared at about 05:18Z.
- The ledger-only commit `42d0971` landed during the pause. The launch head is therefore one README-only commit after registration, and the plan is unchanged.
- The three smoke repairs (R1–R3) are preserved and logged.
- The four-graph smoke test printed beam F1 after the plan was frozen. No choice depended on it.

**E0050.**
- There were no failed launches or repairs.
- The unlisted E0019, E0023, E0032 and B0000 manifests are verified by digest in the runner.

**Timing.** The wall clocks are consistent with the stage sums in every record. Each plan was committed before its first smoke or real launch:

| Record | Plan committed | First launch activity | Real preflight |
| --- | --- | --- | --- |
| E0046 | 21:45:36Z | about 21:52Z (smoke) | 21:58:39Z |
| E0047 | 22:53:24Z | 23:00Z (smoke) | 23:04:11Z |
| E0048 | 23:37:06Z (amended) | about 23:40Z (archive directory) | 23:45:05Z |
| E0049 | 00:41:39Z | — | 05:20:32Z |
| E0050 | 05:24:01Z | — | 05:34:58Z |

## Archive

- **Manifests.** All five manifest digests match the recorded values: `33b4fd49…`, `7809b71c…`, `15500f54…`, `3c4ea10d…` and `dda9805a…`.
- **Files.** All 1,378 listed files, 491,885,968 bytes in total, re-hashed cleanly against their sizes and SHA-256:

  | Record | Files | Bytes |
  | --- | ---: | ---: |
  | E0046 | 307 | 132,294,412 |
  | E0047 | 245 | 73,717,848 |
  | E0048 | 305 | 143,891,063 |
  | E0049 | 276 | 5,927,631 |
  | E0050 | 245 | 136,055,014 |

  No unlisted or missing files were found. The only other entries are empty cache and temporary directories.
- **Plans.**
  - Each plan's SHA-256 at its registration commit equals the sealed `plan_sha256`, and the file is unchanged at HEAD.
  - E0048's original plan (`584b51a4…`) was superseded before launch, and its sealed plan is the amended one (`7b1a6b55…`).
- **Launch snapshots.** All 110 snapshot files are byte-identical to the committed sources and plans.
- **Digests in the result files.** The source and checkpoint digests, including E0048's promoted raw states `ba0b929b…` and `bf2633fc…`, match the manifests.
- **Commits.** Only scoped program files were staged. HEAD equals `origin/autoencoder-audit-fixes`.

## Comparison notes

**The 2×2.** E0044, E0046, E0047 and E0048 cross 48 or 96 hidden units with 69,120 or 138,240 updates, on identical graphs, seeds, pool and batch order. The effects are descriptive and unregistered.

| Effect | Estimate | 95% interval |
| --- | ---: | --- |
| Width at 69,120 updates (E0047 − E0044) | +0.0034411 | [−0.0000656, 0.0069870] |
| Width at 138,240 updates (E0048 − E0046) | +0.0071055 | [0.0035042, 0.0106688] |
| Budget at 48 units (E0046 − E0044) | +0.0020299 | [−0.0015617, 0.0054761] |
| Budget at 96 units (E0048 − E0047) | +0.0056943 | [0.0022260, 0.0090670] |
| Width main effect | +0.0052733 | [0.0025026, 0.0080104] |
| Budget main effect | +0.0038621 | [0.0012000, 0.0064553] |
| Interaction | +0.0036644 | [−0.0007544, 0.0081465] |

With checkpoints fixed, the interaction is:
- +0.0043014 [−0.0000936, 0.0087057] under split-half cutoffs;
- +0.0055548 [0.0011305, 0.0100296] under leave-one-out cutoffs.

It is close to batch 09's +0.0035542 for the third pass and budget. Both 2×2 designs contain E0044 and the same 64 graphs, so the two interaction estimates are not independent and should not be pooled.

**The widening blocks against training loss.** Training loss is the mean training NLL during the updates of each look. Development NLL is the median raw value. Figures are seed 7 / seed 17, in nats.

| Contrast | Looks | Training loss | Development NLL |
| --- | --- | --- | --- |
| First block, E0048 − E0046 | 600–720 | −4.64 / −4.77 | −3.85 / −3.07 |
| First block, E0048 − E0046 | 1,320–1,440 | −5.12 / −4.51 | −6.02 / −2.91 |
| Second block, E0050 − E0048 | 600–720 | −1.74 / −2.17 | −1.09 / −1.86 |
| Second block, E0050 − E0048 | 1,320–1,440 | −1.47 / −1.87 | +0.48 / +0.26 |

The first block improved training and development together. The second keeps improving the fit to the training pool while its development advantage turns into a deficit. So the second block's null reflects a growing gap between training and development, not exhausted capacity.

Three of E0050's four selections fell on the final look. Its raw-NLL slope over looks 1,200–1,440 was −0.26 and −0.14 nats per 100 looks, against E0048's −0.39 and −0.32. A longer run is therefore unlikely to reverse the raw comparison, but the null is specific to this budget.

**E0049.**
- The step score is the model's own q-shifted pseudo-likelihood. Each flip costs |s_i| at once, so a non-greedy path wins only if later decisions become more confident by more than that margin.
- The null shows that this rarely happens. It says nothing about the margins of the wrong decisions, which were not measured.
- The beam can leave the greedy path at every cutoff in the grid, so the null is not an artifact of a beam that cannot move.
- The exposure gap of about 0.012 was measured on E0038 and E0041, not on E0048.

**Descriptive curves.** The F1 curves are still measured at 0.55. The incumbent's cutoffs are now 0.64 and 0.66, where its F1 is 0.0017 and 0.0016 higher. Future curves should use the incumbent's locked cutoffs.

**The EMA arm.**
- **Sign.** Both seeds have favored EMA over own raw in every constant-rate training record since E0044. E0044 qualifies only narrowly, with seed deltas of +0.000155 and +0.000001.
- **Resolution.** The contrast is resolved in E0042, E0045–E0048 and E0050. The mean in E0045–E0050 is about +0.0026.
- **Cross-fits.** Under split-half cutoffs it is unresolved in E0046, E0047 and E0048, and resolved in E0050.
- **Link counts.** In E0049 the EMA states emit more links (173.0 and 174.6) than the raw states (171.8 and 169.8), against a target of 180.0.
- **Curve noise.** At a fixed cutoff, the step-to-step SD of the EMA F1 curves is 0.0005–0.0009, against 0.0017–0.0029 for raw.
- **Interval widths.** EMA-versus-EMA contrast intervals in this batch were 6–26% narrower than raw-versus-raw.

**Noise floor.** The per-contrast standard error is 0.0018–0.0021 for the training records and 0.00036 for E0049.

## Development-set reuse

**Extent.** 51 records (B0000 and E0001–E0050) have been scored on the same 64 development graphs, all with seeds 7 and 17. Seventeen were promoted, E0048 the latest. Each design was chosen from earlier development results.

**E0048's winner's curse.** E0048 was designed after E0046 and E0047. It repeats E0044's route: two unqualified single factors, combined and promoted. There are three separable risks.
1. **Threshold truncation.** The standard error is 0.00211, and the gain sits 1.95 standard errors above the 0.005 bar. Conditional on clearing the bar, the median-unbiased estimate is +0.009063 and the conditional MLE +0.008989. The adjustment is negligible.
2. **Design-level adaptivity.** E0048 − E0044 splits into (E0047 − E0044) + (E0048 − E0047).
   - The second term, +0.0056943 [0.0022260, 0.0090670], excludes E0047's own development luck.
   - Across graphs, the two terms correlate at −0.28, so E0047's graph-level luck did not carry forward.
   - Even if E0047's whole +0.0034 were luck, E0048's expected gain would be about +0.0057. The width main effect and E0048 − E0046 both say the width effect is real.
3. **Robustness.**
   - 48 of 64 graphs favor E0048.
   - The split halves give +0.0099 and +0.0083.
   - Leaving out any one graph keeps the gain within [0.0084, 0.0099].
   - Dropping the three most favorable graphs leaves +0.0075.
   - Both cutoff cross-fits exceed +0.0095.

The promotion and its direction are robust. The magnitude may be overstated by up to about 0.002; this is a judgment.

**Level.** The incumbent's 0.9198 is plausibly a few thousandths optimistic for fresh graphs. E0030 measured an in-sample cutoff optimism of 0.001–0.0015, and adaptive selection on these 64 graphs adds an unmeasured amount. This does not threaten C0002's primary contrast against B0000, which is about +0.16. It biases absolute levels and small attributions.

**Structural risk.** Combining near-misses is now the main promotion route (E0044, E0048). It is legitimate under the rule, but it routes each near-miss's development luck into the next candidate. Before seeing the single-factor results, pre-register in the plans whether a combination will follow. For example: "if both E0051 and E0052 favor the candidate in both seeds, E0053 is their combination".

**Selection rule.** A registered switch of the primary arm from raw to EMA is warranted on two grounds:
- the cross-record pattern above;
- the variance reduction, which does not depend on the mean gain.

To avoid outcome selection:
- **When.** Commit a protocol amendment to the ledger before E0051's plan.
- **Scope.** Apply it from E0051 onward only, with no retroactive re-adjudication. Under an EMA-versus-EMA rule, E0047 would have qualified: +0.0058770 [0.0025579, 0.0092002], both seeds positive. Re-adjudicating it would be outcome selection.
- **Symmetric control.** The control becomes the incumbent's EMA states, recorded as E0048 EMA:

  | Seed | Look | Cutoff |
  | --- | ---: | ---: |
  | 7 | 1427 | 0.58 |
  | 17 | 1415 | 0.55 |

  Its development F1 is 0.9225319. This raises the bar by +0.0026881.
- **Continuity.** Keep raw versus raw as a registered secondary. The counter continues at 2.
- **No best-of-two.** Do not adopt the better of raw and EMA per record, which would add a selection degree.
- **Confirmation.** Fix in the same amendment which states C0002 will lock.
- **User notice.** This changes the campaign's comparison mid-stream, so record the rationale and tell the user.
- **Minimal alternative.** Keep raw for development and decide now, rather than at freeze, which arm C0002 locks.

**User decisions, as context.**
- The user's 2026-12-03 decision to continue without an interim C0002 or a second development cohort stands. Any interim fresh check still needs the user's approval.
- The 2026-12-04 deferral of a separately labelled latent-size bottleneck track is noted only as context. Every batch-10 change sits ahead of the unchanged 16-dimensional per-atom code, so none bears on that question.

## Text corrections

The coordinator applied all of the following.

- **E0046.** The NLL-minimum drop is per seed: 3.5 and 3.0 nats.
- **E0047.** The NLL comparison with E0046 is per seed. The minimum is lower for seed 7 and slightly higher for seed 17.
- **E0048.**
  - The interaction passage now states that neither batch's interaction is resolved and that the two share E0044 and the graphs. It also gives the cross-fitted interaction values.
  - The EMA sentence now distinguishes resolution from sign.
- **E0049.**
  - The "confidently wrong" interpretation is replaced by a margin-based reading. That reading notes that the wrong decisions' margins were not measured, and that the exposure gap was measured on E0038 and E0041.
  - The resolved leave-one-out EMA row is explained as cutoff instability.
- **E0050.**
  - The last-look selections are stated in full, three of four, with the late NLL slopes.
  - "Saturates at 96" is narrowed to development returns on this pool and budget, with the training-loss evidence.
  - The ablation sentence no longer infers shared work.
  - The EMA sentence now says "since E0044".
  - The update-1 deviation now lists the tensors that stay equal and states that divergence begins at update 1.
- **Ledger.** The E0050 row and three program-state phrases are narrowed accordingly.

### Process notes (no text change)

- **Plan inconsistencies.** Escalate them before launch, as E0048 did, rather than resolving them in the worker.
- **Deleted launch directories.** Have the sealer check that every launch directory named in `repair-log.json` exists.
- **Archived files.** Never edit archived files in place, including smoke files. Write sidecar markers instead.
- **E0049's manifest.** It has `launch_commit` but no `base_commit` field. Keep the field set uniform.

## Follow-ups for batch 11, ranked

**Before E0051.** Decide on the EMA-primary amendment above and register it, or record that it was declined. Follow-up 3 depends on it. If combinations are planned, pre-register the combination rule for follow-ups 1 and 2 in the same commit.

1. **A doubled pool for the widened recipe at a fixed budget.**
   - **Control:** E0048, raw or EMA according to the registered rule.
   - **Single factor:** the training pool, at 12,288 graphs (pilot 384 plus train-extra-01, -02 and -03).
   - **Kept from E0048:** the recipe at 138,240 updates and 96-update looks over 1,441 looks, giving 180/180 presentations per graph.
   - **Gates:**
     - start identity with E0048: the look-0 encoder output and raw and EMA NLL, the widening draw and the global RNG;
     - train-extra-03 at its E0039-recorded manifest digest, with dev and test disjointness rechecked;
     - the first 48 updates' batches and orientation equal to E0039's, since the stream is a function of pool and seed;
     - each pass covers 12,288 rows once;
     - 138,240 Adam steps, with the decoder bitwise frozen.
   - **Descriptive outputs:**
     - training loss against development NLL per look block, relative to E0048;
     - F1 curves at E0048's locked cutoffs.
   - **Free margin diagnostic.** On E0048's frozen selected states, record each free-rollout decision's |s| for true and false links, and re-measure the true-prefix gap. It needs no extra record.
   - **Why:** E0050 shows extra capacity now fits the 6,144-graph pool without transferring to the development graphs. E0039's pool doubling on the narrow model gave +0.0013 unresolved.
   - **Expected gain:** 0 to +0.004.
   - **Cost:** about 60 minutes. C0002 must already be checked against train-extra-03.
2. **Extend E0048's trajectory to 276,480 updates.**
   - **Control:** E0048.
   - **Single factor:** the update budget.
   - **Cadence:** 192-update looks, 1,441 looks.
   - **Gates:**
     - looks 0–720 bit-equal to E0048's even looks, by raw state hash and raw and EMA NLL, with 138,240 Adam steps at look 720;
     - the truncation arm must reproduce E0048's selection exactly. Its looks 1,370 and 1,320 are even, so the arm uses looks 685 and 660 at cutoffs 0.64 and 0.66 with F1 0.9198438.
   - **Why:** E0048's raw NLL was still falling 0.32–0.39 nats per 100 looks, and capacity has twice raised the value of budget.
   - **Expected gain:** +0.001 to +0.003, since the F1 slopes are 0.0004–0.0008 per 10,000 updates.
   - **Cost:** about 1 h 45 min.
3. **A longer averaging horizon. Run this only if the EMA-primary amendment is registered.**
   - **What:** replay E0048 bit for bit with a second EMA tracker at decay 0.999.
   - **Control:** E0048 EMA at decay 0.99, at its locked looks and cutoffs.
   - **Single factor:** the averaging decay.
   - **Gates:**
     - raw state hashes and the 0.99-EMA NLL at every look equal E0048's;
     - the candidate is the 0.999-EMA state at its earliest EMA-NLL minimum, calibrated by the standard rule.
   - **Why not under the raw rule:** against E0048 raw it would mostly re-measure the EMA advantage the raw rule excludes, which would be a back-door rule change.
   - **Expected gain:** 0 to +0.002.
   - **Cost:** about 55 minutes.

**Not recommended now.**
- Generated-prefix training, which was null in E0008 against its equal-budget control.
- Further width, because of E0050.
- More residual passes, because of E0045.
- Weight decay or dropout, which failed in E0034 and E0020.
- Widening the 16-dimensional latent, which remains outside the ordinary track pending the user's deferred bottleneck decision.
