# Independent review of E0026–E0030

A fresh Claude Opus 5.5 reviewer at xhigh effort did this review under a read-only assignment. It read the published code, launch snapshots and external archives. It fitted, calibrated and rolled out nothing. Its only computation was read-only Python on saved JSON and CSV files, file digests, and tensor hashes of two archived checkpoints loaded read-only. The coordinator's dispositions are marked *Disposition*.

**All five records clear review, four of them with notes. Nothing blocks and no reruns are needed.**

- **E0029 stays the incumbent at 0.8727362.** Its promotion meets the standard rule. It is the weakest promotion in the program. Record it as a cumulative development gain that the rule accepts, not as an established improvement over E0027 (finding 1).
- **The consecutive valid non-improvement count is 1 after E0030, which is correct.**
- **All evidence is development evidence** from the reused 64-graph fold. C0001 is untouched and C0002 is still pending.

| Record | Publication (plan) | Verdict | Primary paired contrast and 95% interval |
| --- | --- | --- | --- |
| E0026 | `237884a` (`c243fd0`) | Cleared. Valid non-improvement | +0.0018486 [0.0000117, 0.0037172] vs E0023 |
| E0027 | `9b7308b` (`6675e5c`) | Cleared with notes. Valid promotion. The launch-copy breach is procedural and does not affect the evidence | +0.0084189 [0.0052699, 0.0116161] vs E0023 |
| E0028 | `88b172f` (`8eb0632`) | Cleared with notes. Valid non-improvement. EMA was rightly not promoted | +0.0028404 [0.0003278, 0.0052829] vs E0027 raw |
| E0029 | `c7cfccb` (`4f6e7a7`) | Cleared with notes. Valid promotion under the standard rule, but a fragile cumulative ratchet | +0.0054387 [0.0021181, 0.0087955] vs E0027 raw |
| E0030 | `f339aa9` (`9cb7132`) | Cleared with notes. Valid diagnostic, counted as a non-improvement as its plan registered | Not applicable. E0029 − E0027 cross-fitted: +0.0041420 [0.0009850, 0.0071715] |

## Verified

- **Archives.**
  - The manifest digests match the ledger: E0026 `1289a86f…7cd4`, E0027 `3cb6f338…bd85`, E0028 `7bdacd4b…0449`, E0029 `2097a923…b2f9` and E0030 `56edfcb2…3639`.
  - All 302 listed artifacts read back by size and SHA-256. No file is unlisted or missing.
- **Launch bytes.**
  - The launch copies of the plan, runner, launch script and sealer equal the committed files for E0026, E0028, E0029 and E0030. E0027 is covered by finding 3.
  - Each launch HEAD adds only its plan. The one exception, `c243fd0`, also re-annotates E0023's decision line, which is harmless.
- **Contrasts.** All 28 paired contrasts in the four fitted records reproduce bit-exactly from the archived `per_graph.json`, using `baseline.bootstrap`'s procedure.
- **Reference arms.** Matched and shuffled covers are byte-identical in every record that replays them.
- **Selection.** Every selected epoch is the earliest argmin of its archived curve. Every threshold is the unique lowest maximizer of its 99-point sweep.
- **Trajectory identity.**
  - E0029's per-epoch raw-state hashes equal E0028's for epochs 0–720, E0027's for 0–360 and E0025's for 0–180.
  - E0026's 2,160-entry trace equals E0025's, and so do E0029's first 2,160 entries. Every epoch is a permutation of the 384 training indices.
  - E0026's hash equals E0025's at epoch 0 and differs from epoch 1 on.
- **Learning rates.**
  - E0027–E0029 logged exactly 1e-3 on all 4,320, 8,640 and 17,280 updates.
  - E0026's rates equal the cosine formula exactly.
- **Checks.**
  - All 9 frozen tensors are equal on every scored state.
  - Altered-target rescoring changes F1 everywhere.
  - Every arm has 64/64 valid covers and zero exact matches.
- **E0030.**
  - All 14 grids equal their source records' calibration sweeps exactly.
  - The split, the cross-fits, the six contrasts and the 200-split sensitivity all reproduce bit-exactly.
- **Information boundary.**
  - No runner references a test fold, a confirmation cohort or `true_cover`.
  - `rollout` takes no target, and `read_pilot` skips the test payloads by offset.
  - `C0001/attempt-01/` is empty, and `C0001/preflight-01` has not changed since before batch 06.

## Findings

### 1. E0029's promotion is a cumulative ratchet. Severity: medium, not blocking

**The promotion is legitimate under the standard rule and should not be overturned.** All three conditions hold: a mean of +0.0054387, both seeds positive (+0.0035210 and +0.0073564), and a lower bound of 0.0021181. Overturning it would apply a stricter rule after the fact, one that E0016, E0019, E0023 and E0027 never faced.

**The evidence is thin:**

- **Margin.** The bootstrap probability that the gain reaches 0.005 is 0.60. Per graph, E0029 wins 41 and loses 23.
- **Held-out threshold calibration.**

  | Method | E0029 − E0027 | 95% interval |
  | --- | ---: | --- |
  | E0030 preregistered split | +0.0041420 | [0.0009850, 0.0071715] |
  | Mean over E0030's 200 splits | +0.00507 | — |
  | Leave-one-out | +0.0037669 | [0.0006, 0.0069] |

  - Of the 200 splits, 52% reach 0.005.
  - The leave-one-out loss sits entirely in E0029 raw seed 17. Its sweep peak at 0.64 beats the next threshold by only 5.9e-5.
- **Direction is robust.** E0029 beats E0027 in both seeds at every common threshold from 0.40 to 0.75. The minimum seed-mean gain over that range is +0.00498.
- **Neither budget step is supported on its own once cross-fitted:**
  - 360 → 720 epochs: +0.0019894 [−0.00056, 0.00445];
  - 720 → 1,440 epochs: +0.0021527 [−0.00049, 0.00478].
- **Checkpoint-selection optimism is unmeasured and lopsided.** E0029's 1,441-epoch selection set contains E0027's 361 epochs, so its development NLL minimum can only be equal or lower.
  - Raw development NLL is noisy: epoch-to-epoch differences have an SD of 1.4–1.8 nats.
  - In seed 7 the 720 → 1,440 step lowered the minimum by only 0.037 nats. The block medians rose from 93.45 to 93.63 to 94.60, while training NLL fell from 68.8 to 62.9. Seed 7 thus picks a lucky epoch on a worsening plateau.
  - Seed 17 improved genuinely, with block medians of 100.4, 97.7 and 97.4.

**Recommendations:**

- Keep the promotion and the counter.
- Reword E0029's result and ledger row.
- Run proposal 2 before freezing C0002.
- Consider preregistering E0027 raw as an extra locked comparator in C0002.

*Disposition:*

- The promotion and counter stand.
- E0029's result and ledger row now read "a cumulative development gain that the rule accepts; not robust to held-out threshold calibration; checkpoint-selection optimism unmeasured", with the held-out estimates.
- Proposal 2 will run before any C0002 freeze.
- The C0002 freeze will preregister E0027 raw as an extra locked comparator unless proposal 2 clears E0029's gain over it.

### 2. E0028's EMA secondary. Severity: low

**It was rightly not promoted, but it was reported against the wrong reference.**

- The +0.0050754 compares E0028 EMA with E0027 EMA, which was never the incumbent.
- Against the incumbent E0027 raw, E0028 EMA gained +0.0040778 [0.0017851, 0.0063260]. The bootstrap probability that this reaches 0.005 is 0.22.
- Cross-fitted, EMA − raw is +0.0001180 [−0.0014221, 0.0015623].

*Disposition:* E0028's result and ledger row now give the contrast against the incumbent.

### 3. E0027's launch copy. Severity: low; procedural, no effect on evidence

What the archive shows:

- `launch-run_experiment.py` and `failed-prefit-run_experiment.py` both hash to `d3d54e69…5ee2`, the pre-fix bytes. The committed runner is `c0a7098e…fdad`.
- The two differ in exactly two lines: the `register_optimizer_step_pre_hook` import and `LRLog.__enter__`.
- The first launch failed before `e0002.fit` and made zero updates.
- The second launch recorded `launch-runner.sha256` = c0a7098e at 10:56:10, before the fit began. The bytes became immutable in commit `9b7308b`.

The breach is that guidelines §2 requires the exact runner bytes to be saved before launch, and only the digest was saved. Integrity and reproducibility are intact.

Two lines in `commands.txt` belong to the first, failed launch:

- the start time 1796291578 (10:52:58);
- the pre-fix runner digest.

*Disposition:* E0027's result is annotated. E0028's plan already fixed the rule, and E0028–E0030 comply.

### 4. E0029's files under /private/tmp. Severity: low; no risk to evidence

- `/private/tmp/claude-501/e0029_start` and `e0029_fit.out` hold only the seal's start time and its stdout. Both duplicate what the archive records.
- The run's TMPDIR, cache and TORCH_HOME were inside the attempt.
- A second slip: E0029's storage probe is named `.e0028-probe`, though its content says E0029.

*Disposition:* annotated in E0029's result. From E0031, handoffs require worker bookkeeping files to stay inside the attempt directory. The two temp files are left untouched. They hold no evidence.

### 5. E0030's design and execution. Cleared with notes

The cross-fitting logic, tie-breaking, shared split, bootstrap and interpretation rule are all correct. Notes:

- **(a) Split-half calibration is pessimistic for a 64-graph rule.** Leave-one-out optimism is 0 for E0027 raw, E0028 EMA and E0029 EMA in both seeds. It is 0.0025 and 0.0004 for E0028 raw (seeds 7 and 17), and 0 and 0.0033 for E0029 raw. So the cancellation holds on average but not for E0029 − E0027.
- **(b) The intervals hold the cross-fitted thresholds fixed,** so they understate selection variance.
- **(c) Two statements are wrong.** `baseline.read_pilot` reads and fingerprints all 384 training payloads, but they were never prepared or used. Test payloads were skipped.
- **(d) Checkpoint-selection optimism remains unmeasured.** Proposal 2 measures it.
- **(e) Counting E0030 as a non-improvement is consistent,** because its plan registered that it counts. Future diagnostics must state their counting policy in the plan.
- **(f) `commands.txt` omits the analysis-module digests.** A runtime assertion still covers them.

*Disposition:* E0030's result is corrected for (c) and annotated for (a) and (b). Future diagnostic plans state their counting policy.

### 6. E0026. Cleared, with a note on scope

Cosine annealing from the start of an under-trained run loses. That result does not test annealing after the constant-rate plateau, which proposal 4 does. The hard-coded trace flag is backed by the manifest-verified digest and full equality, both re-checked.

*Disposition:* no action.

### 7. Mislabelled `fit/raw_fit/` artifacts in E0026–E0029. Severity: low

`e0002.fit` saves its internal checkpoint whenever the EMA-vector validation callback improves. So:

- `fit/raw_fit/checkpoint.pt` holds the raw weights at the EMA-selected epoch;
- `learning_curve.csv`'s `mean_validation_nll` column equals the EMA curve, not the raw curve.

Scoring never uses these files.

*Disposition:* annotated in the E0029 result for E0026–E0029. From E0031, runners document or rename these files.

### 8. Ledger and counter. Confirmed

- The counts are E0026 = 3, E0027 = 0, E0028 = 1, E0029 = 0 and E0030 = 1.
- The incumbent's 0.8727362 is the mean of 0.8765757 and 0.8688967.
- If E0029 were overturned, E0027 would become incumbent with count 3.

Cosmetic issues:

- The program-state paragraph repeats the batch-05 composition.
- E0028's matched − shuffled seed deltas are rounded slightly differently from `summary.json`.
- E0029's result says "As E0028's plan registered"; it was E0029's plan.
- E0026's result leaves the EMA − E0023 seed cells blank.

*Disposition:* the program-state paragraph is cleaned up. The remaining cosmetic items are noted here only.

## Process recommendation

Runners should save per-graph F1 at all 99 thresholds, so that cross-fitted and leave-one-out estimates come with every record.

*Disposition:* this is adopted from E0031.

## Proposals for batch 07, in the reviewer's priority order

All four keep the budget axis closed, use raw selection as primary, reuse E0029's runner and leave `e0002.fit` unchanged.

1. **Time-reversal (order-dual) augmentation at E0029's exact budget and order.**
   - In even epochs, batch index i presents the order dual of training graph i: edge (u, v) becomes (63 − v, 63 − u). The dual's inputs, caches and negatives are built from training covers only.
   - Checks:
     - the dual is a valid ordered reduction;
     - taking the dual twice returns the original;
     - no dual fingerprint equals a training or development fingerprint;
     - the full trace equals E0029's;
     - the epoch-1 hash equals E0029's and the epoch-2 hash differs.
   - Comparison: raw candidate − E0029 raw.
   - Rationale: the 1+1D diamond is invariant under t → −t, and overfitting is now the limit.
   - Cost: about 15 min.
2. **Cross-fitted checkpoint and threshold selection on the replayed E0029 trajectory.** This is a diagnostic.
   - Replay the trajectory, asserting all 1,441 per-epoch hashes and the full-set argmins at the 360, 720 and 1,440 horizons.
   - Record a 1,441 × 64 matrix of per-graph raw development NLL per seed.
   - Cross-fit both checkpoint and threshold on E0030's split and its 200 sensitivity splits.
   - Report fully cross-fitted 1,440 − 360, 1,440 − 720 and 720 − 360 contrasts, and the checkpoint optimism.
   - It changes no decision. If the fully cross-fitted 1,440 − 360 lower bound is at or below 0, annotate E0029 and preregister E0027 raw in C0002.
   - Cost: about 20 min.
3. **Decoupled weight decay.** Use AdamW at rate 1e-3 with weight decay 0.01 over E0029's exact trajectory, with equal order and budget. The comparison is raw candidate − E0029 raw. Cost: about 15 min.
4. **Linear learning-rate decay tail from the incumbent.**
   - Replay to the incumbent epoch, asserting state equality.
   - Run 120 epochs with lr decaying linearly to 0 and the same Adam moments.
   - Select over the tail, including its start.
   - The comparison is raw candidate − E0029 raw.
   - Cost: about 10 min.

Do not run any further budget extensions, and do not promote EMA as the primary selection.

*Disposition:* batch 07 runs proposal 2 first as E0031, so that E0029's standing is measured before any further comparison against it. It registers in advance that it counts as a valid non-improvement. Proposals 1, 3 and 4 follow as E0032–E0034. Before proposal 1 is registered, the coordinator confirms from `minkowski64-pilot/README.md` that atoms are labelled in time order.
