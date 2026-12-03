# Autoencoder research ledger

The campaign measures mean per-graph ordered cover-link F1 in free decoding on the original 64 development graphs. The original 384 training graphs are the fitting cohort. The pilot test results are historical. The final confirmation cohort has yet to be drawn.

| Record | Decision | Development F1 | Consecutive valid non-improvements | Review batch |
| --- | --- | ---: | ---: | --- |
| [B0000](baseline/README.md) | Reproduced and locked the initial nonlinear reference | 0.7568212 | 0 | Baseline outside the count |
| [E0001](experiments/E0001/result.md) | Score-ordered parent selection regressed | 0.7426716 | 1 | [Cleared](reviews/batch-01.md) |
| [E0002](experiments/E0002/result.md) | Promoted joint encoder and scorer refinement | 0.7784065 | 0 | [Cleared](reviews/batch-01.md) |
| [E0003](experiments/E0003/result.md) | Promoted additional refinement with the omitted-negative penalty. Penalty attribution remains uncertain | 0.7907691 | 0 | [Cleared](reviews/batch-01.md) |
| [E0004](experiments/E0004/result.md) | Promoted birth-gap candidate. The feature's contribution remains uncertain | 0.7973998 | 0 | [Cleared](reviews/batch-01.md) |
| [E0005](experiments/E0005/result.md) | Code-predicted count cap regressed | 0.7619467 | 1 | [Cleared](reviews/batch-01.md) |
| [E0006](experiments/E0006/result.md) | Promoted 60-epoch continuation of E0004 | 0.8043346 | 0 | [Cleared](reviews/batch-02.md) |
| [E0007](experiments/E0007/result.md) | Standard-loss path missed promotion at matched planned budget | 0.8014836 | 1 | [Cleared](reviews/batch-02.md) |
| [E0008](experiments/E0008/result.md) | Generated-prefix mixture missed promotion after checkpoint-selection repair | 0.8088606 | 2 | [Cleared](reviews/batch-02.md) |
| [E0009](experiments/E0009/result.md) | Promoted one additional encoder message pass | 0.8228561 | 0 | [Cleared](reviews/batch-02.md) |
| [E0010](experiments/E0010/result.md) | Birth-dependent cutoff regressed | 0.8208190 | 1 | [Cleared](reviews/batch-02.md) |
| [E0011](experiments/E0011/result.md) | Promoted 60-epoch continuation of E0009 | 0.8319997 | 0 | [Cleared](reviews/batch-03.md) |
| [E0012](experiments/E0012/result.md) | Parameter-matched node-local encoder trailed the neighbor path | 0.8142585 | 1 | [Cleared](reviews/batch-03.md) |
| [E0013](experiments/E0013/result.md) | Soft F1 penalty missed promotion and trailed continuation | 0.8346054 | 2 | [Cleared](reviews/batch-03.md) |
| [E0014](experiments/E0014/result.md) | Lower-rate continuation missed promotion and trailed standard rate | 0.8348804 | 3 | [Cleared](reviews/batch-03.md) |
| [E0015](experiments/E0015/result.md) | Learned neighbor weighting missed promotion | 0.8352235 | 4 | [Cleared](reviews/batch-03.md) |
| [E0016](experiments/E0016/result.md) | Promoted further standard-rate continuation from E0013 control | 0.8399596 | 0 | [Cleared](reviews/batch-04.md) |
| [E0017](experiments/E0017/result.md) | Promoted second residual-pass checkpoints. The pass's contribution remains uncertain | 0.8450905 | 0 | [Cleared](reviews/batch-04.md) |
| [E0018](experiments/E0018/result.md) | Reachability supervision missed promotion and trailed continuation | 0.8497639 | 1 | [Cleared](reviews/batch-04.md) |
| [E0019](experiments/E0019/result.md) | Promoted further standard continuation from E0018 control | 0.8525616 | 0 | [Cleared](reviews/batch-04.md) |
| [E0020](experiments/E0020/result.md) | Both dropout candidates selected epoch zero | 0.8525616 | 1 | [Cleared](reviews/batch-04.md) |
| [E0021](experiments/E0021/result.md) | Further standard continuation from E0020 control gained 0.0045677, below the 0.005 threshold | 0.8571293 | 2 | [Cleared](reviews/batch-05.md) |
| [E0022](experiments/E0022/result.md) | Further standard continuation from E0021 gained 0.0049031, below the 0.005 threshold. The block's own gain was null | 0.8574647 | 3 | [Cleared](reviews/batch-05.md) |
| [E0023](experiments/E0023/result.md) | Promoted cumulative continuation, EMA-selected. The averaging's contribution is not established | 0.8588785 | 0 | [Cleared](reviews/batch-05.md) |
| [E0024](experiments/E0024/result.md) | EMA continuation from E0023 gained a null 0.0009408 | 0.8598193 | 1 | [Cleared](reviews/batch-05.md) |
| [E0025](experiments/E0025/result.md) | A 180-epoch EMA extension gained 0.0040413, below the 0.005 threshold. The budget helped, but EMA did not beat raw selection | 0.8629198 | 2 | [Cleared](reviews/batch-05.md) |
| [E0026](experiments/E0026/result.md) | Cosine annealing over E0025's budget gained 0.0018486 and trailed the constant rate by 0.0022301 | 0.8607271 | 3 | [Cleared](reviews/batch-06.md) |
| [E0027](experiments/E0027/result.md) | Promoted the 360-epoch constant-rate extension. The budget step over its 180-epoch truncation gained 0.0043403 | 0.8672975 | 0 | [Cleared with notes](reviews/batch-06.md) |
| [E0028](experiments/E0028/result.md) | The 720-epoch extension gained 0.0028404 over E0027 raw, below the 0.005 threshold. The unregistered EMA secondary gained 0.0040778 over the incumbent E0027 raw, which would not qualify | 0.8701378 | 1 | [Cleared with notes](reviews/batch-06.md) |
| [E0029](experiments/E0029/result.md) | Promoted the 1,440-epoch extension at +0.0054387 over E0027. E0031's checkpoint-and-cutoff cross-fit supported the direction (+0.0048836), with a mean below 0.005 | 0.8727362 | 0 | [Cleared with notes](reviews/batch-06.md) |
| [E0030](experiments/E0030/result.md) | Split-half threshold-optimism diagnostic on frozen states, with no fitting. Optimism is 0.001–0.0015 per state, and every promotion since E0019 holds under cross-fitting. E0029 − E0027 shrinks to +0.0041420 [0.0009850, 0.0071715] cross-fitted | 0.8727362 | 1 | [Cleared with notes](reviews/batch-06.md) |
| [E0031](experiments/E0031/result.md) | Cross-fitted checkpoint and threshold selection on the replayed E0029 trajectory, a diagnostic with no new weights. The fully cross-fitted 1,440 − 360 gain is 0.0048836 [0.0021245, 0.0075468] with both seeds positive, so E0029 over E0027 is supported | 0.8727362 | 2 | [Cleared with notes](reviews/batch-07.md) |
| [E0032](experiments/E0032/result.md) | Promoted time-reversal (order-dual) augmentation in alternate epochs at E0029's budget and order: +0.0102675 [0.0060596, 0.0144760] over E0029 raw, with both seeds positive. The gain also holds under held-out threshold calibration | 0.8830036 | 0 | [Cleared with notes](reviews/batch-07.md) |
| [E0033](experiments/E0033/result.md) | Promoted the larger-pool recipe with 3,072 training graphs at E0032's update budget | 0.8948696 | 0 | [Cleared with notes](reviews/batch-07.md) |
| [E0034](experiments/E0034/result.md) | AdamW weight decay 0.01 at E0033's budget gave −0.0010769 [−0.0028298, 0.0006555] | 0.8948696 | 1 | [Cleared with notes](reviews/batch-07.md) |
| [E0035](experiments/E0035/result.md) | Linear decay over the last 1,440 updates gave +0.0015593 [−0.0001390, 0.0032457] | 0.8948696 | 2 | [Cleared with notes](reviews/batch-07.md) |
| [E0036](experiments/E0036/result.md) | Interleaving original and dual presentations within batches gave −0.0003940 [−0.0027300, 0.0018480] | 0.8948696 | 3 | Pending batch 08 |
| [E0037](experiments/E0037/result.md) | Doubling the pool to 6,144 graphs at E0033's update budget gave +0.0006099 [−0.0019302, 0.0030838]. Development NLL improved, F1 did not | 0.8948696 | 4 | Pending batch 08 |
| [E0038](experiments/E0038/result.md) | Promoted the 6,144-graph pool at 34,560 updates (90/90 per-graph exposure): +0.0080324 [0.0051831, 0.0108713] over E0033 raw, with both seeds positive. Pool and budget changed together | 0.9029020 | 0 | Pending batch 08 |
| [E0039](experiments/E0039/result.md) | A 12,288-graph pool at 69,120 updates (90/90 exposure) gave +0.0012802 [−0.0022711, 0.0047763] over E0038 raw. Development NLL fell further, F1 did not resolve | 0.9029020 | 1 | Pending batch 08 |
| [E0040](experiments/E0040/result.md) | Budget-only control: E0033's 3,072-graph pool at 34,560 updates gave −0.0011640 [−0.0038360, 0.0015730] versus E0038 raw. The budget effect over E0033 was +0.006868 [0.004392, 0.009241]; the pool effect at equal budget was +0.001164 [−0.001573, 0.003836] | 0.9029020 | 2 | Pending batch 08 |

The B0000 paired dot-product comparison averaged 0.6987679 F1. The nonlinear gain was 0.0580534 (paired 95% bootstrap interval [0.0528397, 0.0634930]). Two seeds, 7 and 17, share the same development recipients. Checkpoint and threshold selection used development scores. B0000 remains the initial reference. E0019 was the incumbent until E0023, with seed 7 at continuation epoch 60 and threshold 0.60, and seed 17 at continuation epoch 51 and threshold 0.57. Its external manifest and checkpoint digests are recorded in the E0019 report.

The verified external archive for B0000 is `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/B0000/attempt-01/`. The `artifact-manifest.json` digest is `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`. The [registered handoff](B0000-plan.md) records the protocol and reference targets. Use Git history for record publication commits.

From E0008 through E0020 and the C0001 freeze, GPT-6 Luna at high reasoning handled implementation, training, evaluation and reruns, the coordinator used GPT-6.2 Sol at high reasoning, and independent read-only batch review used GPT-6.2 Sol at xhigh. From the C0001 execution onward, at the user's instruction, Claude Opus 5.5 at medium effort coordinates, fresh Claude Sonnet 5.5 subagents at low effort implement and evaluate, and fresh read-only Claude Opus 5.5 subagents at xhigh review. The [execution notes](confirmation/execution-notes.md) record this and the other pre-draw deviations.

## Program state

On 2026-12-03 the user resumed the loop after E0020. The developmental stop and the C0001 freeze were a misunderstanding: [C0001 is withdrawn](confirmation/withdrawn.md) without execution and no seed was drawn. Claude resumed the loop under [AGENTS_claude.md](../../AGENTS_claude.md) and [guidelines_claude.md](../../guidelines_claude.md), one experiment at a time with its handoff committed before dispatch. The table above and this section record the current state.

- Incumbent E0038 (development F1 0.9029020): the raw-selected states in E0038/attempt-01, seed 7 at look 1428 and cutoff 0.60, and seed 17 at look 1383 and cutoff 0.55 (looks are 24 updates apart). Both start from E0023 and use the 6,144-graph pool (pilot 384, train-extra-01, train-extra-02) for 34,560 updates per seed, with order duals on even passes. Consecutive valid non-improvements: 2, after E0040.
- E0021 ran under [its plan](experiments/E0021/plan.md) and [amendment](experiments/E0021/amendment.md). [Batch 05](reviews/batch-05.md) cleared E0021 to E0025, [batch 06](reviews/batch-06.md) cleared E0026 to E0030, and [batch 07](reviews/batch-07.md) cleared E0031 to E0035. E0031 supported the direction of E0029's gain over E0027 under checkpoint-and-cutoff cross-fitting, so C0002 needs no extra E0027 comparator under the registered rule. E0032, batch-06 proposal 1, was promoted.
- On 2026-12-03 the user made three decisions:
  - **Extra training data.** It may be generated. Store it only on the external drive. Generate it with the user's local CausalSets.jl, using the `sparse_links_causets` worktree at `~/.codex/worktrees/sparse-links-causets/CausalSets.jl` (commit 67c21ae) and its own `SparseLinksCauset`, without CausalSetZoology. Use generator seeds starting at 100001, disjoint from the pilot seeds 64001–64512 and from the confirmation range starting at 1,000,000. The development and test folds stay unchanged.
  - **Time cap.** The per-experiment time cap rises from 30 minutes to 5 hours. The 500 MiB cap still applies to run artifacts, but not to generated training data.
  - **Parallelism.** Independent work may run in parallel processes: seeds, thresholds, states and graph generation.
- Claude ran E0033's fits and scoring. Codex verified and sealed the existing attempt from the ordinary local checkout on `autoencoder-audit-fixes`. For current roles, use [AGENTS.md](../../AGENTS.md) and [guidelines.md](../../guidelines.md).
- E0034 completed batch-06 proposal 3 (weight decay). E0035 completed proposal 4 (linear learning-rate decay tail) at a fixed update budget.
- Codex paused at the user's request after batch-07 review and handed off to Claude on the ordinary `autoencoder-audit-fixes` checkout. Claude ran E0036, the first batch-07 proposal (interleaving original and dual presentations), as a valid null, and E0037 (a doubled 6,144-graph pool using train-extra-02, seeds 102689–105760) as a valid null. C0002 remains unstarted and must be checked against train-extra-02 too. E0038 (the same pool at 34,560 updates) was promoted. E0039 (a 12,288-graph pool using train-extra-03, seeds 105761–111904, at 69,120 updates) was a valid non-improvement. C0002 must also be checked against train-extra-03. E0040 showed that most of E0038's gain comes from the doubled update budget, not the doubled pool, which corrects the earlier expectation that budget-only extensions of E0033's pool would add little. Batch 08 (E0036–E0040) is complete and awaits its independent review before E0041.
- Budget-only extensions are back on the table after E0040.
- At 15 consecutive valid non-improvements, close the partial review batch. If the user has left the run active, freeze C0002 for the incumbent at that time and complete and audit the draft runner as the withdrawal note describes. Run C0002 once, publish it and the closing report, and stop the loop. A user pause or stop takes priority. The current handoff pause leaves C0002 unstarted.
