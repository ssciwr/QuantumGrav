# Batch 08 independent review

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0036–E0040 at `06ca626f69e53f58c3e6ff542cde97c3aebf10a8`.

All five records cleared. E0038 remains the incumbent at 0.9029020 development F1. Its promotion is valid under the registered rule against E0033, but the gain is mainly a budget gain, not a pool gain.

The counts of consecutive valid non-improvements were 3, 4, 0, 1 and 2, as recorded. No replacement fit or corrective rerun is required.

The corrections are to text only, and the coordinator applied them:
- the rounded intervals and two candidate means;
- E0037's misread stage clock;
- the attribution wording in E0037–E0040 and the ledger.

The reviewer recomputed every contrast from the sealed grids and re-hashed every archive file. No pilot test payloads or scores and no confirmation data were read.

| Record | Result reviewed | Paired development F1 difference and 95% interval |
| --- | --- | ---: |
| [E0036](../experiments/E0036/result.md) | Valid non-improvement versus E0033 | −0.0003942 [−0.0027296, 0.0018478] |
| [E0037](../experiments/E0037/result.md) | Valid non-improvement versus E0033 | +0.0006099 [−0.0019302, 0.0030838] |
| [E0038](../experiments/E0038/result.md) | Valid promotion over E0033, mainly from the budget | +0.0080324 [0.0051831, 0.0108713] |
| [E0039](../experiments/E0039/result.md) | Valid non-improvement versus E0038 | +0.0012802 [−0.0022711, 0.0047763] |
| [E0040](../experiments/E0040/result.md) | Valid non-improvement versus E0038; the attribution control | −0.0011642 [−0.0038357, 0.0015726] |

## Provenance of train-extra-02 and train-extra-03

**Seeds and generator.**
- Both sets follow `Xoshiro(base + k)`, with contiguous seed ranges: 102689–105760 and 105761–111904.
- These ranges are disjoint from the pilot seeds, train-extra-01 and the confirmation range.
- Both sets were generated with the byte-copied E0033 generator `d7776277…` and the clean CausalSets.jl `67c21ae`.

**Recomputation.** The reviewer recomputed fingerprints, seeds, edge counts, thread invariance and KS p-values from `links.bin`, and all reproduced.

**Overlap.** The reviewer compared all 12,736 graphs across pilot training, development and train-extra-01 to train-extra-03, each with its order dual:
- no exact fingerprint collisions;
- no dual collisions;
- no self-duals;
- no shared directed degree multisets.

C0002 must still be checked against train-extra-01 to train-extra-03 and their duals.

## Replays and recomputation

**Per-graph rows.** Per-graph rows equal the sealed grids at the selected cutoffs. Every candidate cutoff is the lowest-cutoff grid argmax, and the control grids are bit-equal to their sources.

**Contrasts.** The reviewer recomputed every primary, secondary and threshold-diagnostic contrast, and all agree to seven decimals.

**Shared trajectories.** The state hashes show that:
- E0040 shares E0033's first 17,280 updates bit for bit;
- E0038 shares E0037's first 17,280 updates bit for bit.

So E0040 − E0033 and E0038 − E0037 are pure budget extensions.

**Schedules.** The reviewer recomputed every schedule from the traces. E0036's per-row orientation assignment matches its rule. E0037–E0040 present one orientation per whole pass, with 45, 90, 90 and 180 presentations per orientation per graph.

**No leakage.** Free rollout receives no target. Target substitution passed, and only the train and development folds were read.

## Archive

**Manifests and files.**
- All seven manifest digests match, as do the locked E0033 and train-extra-01 manifests.
- All 735 listed run files and 6 data files re-hashed cleanly.
- No attempt holds an unlisted file.
- Each plan was committed before its first launch.

**Source snapshots.** Launch snapshots match the published sources, with one documented exception. E0038's preflight, fits and first scoring ran runner `12edc8ec…`, which differs from the final `ecd4419c…` only by the added `mkdir`.

**Deviations missing from the sealed records.** Two deviations appear only in the result texts:
- E0038's sealed `deviations.json` lists no repairs;
- E0036's sealed `deviations.json` omits its gate interpretations.

**Stray cache.** A git-ignored `E0039/__pycache__` shows one import ran without `-B`. It was not staged.

## Comparison notes

**E0038's scope.** The four runs form a clean 2×2 design.

| Pool | 17,280 updates | 34,560 updates |
| --- | ---: | ---: |
| 3,072 graphs | E0033: 0.8948696 | E0040: 0.9017377 |
| 6,144 graphs | E0037: 0.8954795 | E0038: 0.9029020 |

| Effect | Estimate | 95% interval |
| --- | ---: | --- |
| Budget main effect | +0.0071453 | [0.0052561, 0.0090201] |
| Pool main effect | +0.0008871 | [−0.0012290, 0.0029987] |
| Interaction | +0.0005543 | [−0.0025107, 0.0036461] |

E0040's recipe would itself have qualified over E0033. The E0038 plan's premise was unsupported: it called E0033's budget series flat, but no budget series had been run on the 3,072-graph pool.

**Look cadence.** Every run used 1,441 NLL-selected looks. The comparisons are therefore fair at each registered budget. E0040's looks are a subset of E0033's, so the finer cadence, if anything, favored the control.

**Convergence and saturation.**
- Raw development NLL still falls over the last 240 looks of every run. Its slope is about −0.49, −0.22 and −0.09 nats per 1,000 updates at 17k, 35k and 69k updates, so it shrinks with each doubling.
- F1 gained per nat of selected NLL fell from 0.0014 to 0.0009 to 0.0004.
- F1 appears to be flattening near 0.90–0.91 under the frozen decoder and greedy decoding. This is inferred from the selected states only, because no per-look F1 curve exists.

**E0040's leave-one-out result.** It equals the primary contrast genuinely. Every held-out fit in all four grids selects the full-sample cutoff, with positive margins of 0.0032–0.0043. The same function changes other arms.

**Seed variation.** Null factors produced opposite-signed seed deltas, up to about 0.005 apart. Effects below about 0.003 should be called unresolved rather than absent.

**EMA.** EMA minus own raw was positive in all five runs, at +0.0009 to +0.0017, but each interval touches zero.

## Follow-ups for batch 09, ranked

1. **Extend E0038's own trajectory to 69,120 updates on the 6,144-graph pool.**
   - **Control:** E0038 raw.
   - **Single factor:** the update budget.
   - **Cadence:** validate every 48 updates.
   - **Gate:** the first 34,560 updates must be bit-equal to E0038.
   - **Descriptive additions:**
     - a free-F1 curve at the control cutoffs every 12th look, never used for selection;
     - true-prefix F1 for the selected states.
   - **Expected gain:** about +0.001 to +0.003.
   - **Cost:** about 30 minutes.
2. **A third zero-initialized neighbor-residual pass on E0038's recipe.**
   - **Control:** E0038 raw.
   - **Gates:** the starting function is exactly E0023's. The look-0 vector equals E0038's.
   - **Expected gain:** uncertain, but with more upside than a schedule change.
   - **Cost:** about 20 minutes.
3. **Linear learning-rate decay over the final half,** at the budget that item 1 settles.
   - **Gate:** the first half must be bit-equal to the control.
   - **Expected gain:** about +0.001 to +0.003.
   - **Cost:** 17–30 minutes.
