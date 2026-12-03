# Batch 09 independent review

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0041–E0045 at `6f25d66dafb7c24cef94a87d1ae39fa737443735`.

**Verdict.** All five records cleared, and no record is withheld. E0044 remains the incumbent at 0.9107084 development F1.

- **E0044's promotion.** It is valid under the registered rule against E0038. Two factors changed together: a third residual pass and a doubled budget. Both unregistered single-factor contrasts also hold, with every seed positive:
  - the third pass at 69,120 updates gained +0.0055402 [0.0021747, 0.0090073] over E0041;
  - the budget step with the third pass gained +0.0058204 [0.0031616, 0.0084316] over E0042.

  Whether the third pass makes extra budget more valuable is unresolved. The interaction is +0.0035542 [−0.0002328, 0.0072910].
- **Counts.** The counts of consecutive valid non-improvements were 3, 4, 5, 0 and 1, as recorded. No refit or corrective rerun is required.
- **Corrections.** These are text only, and the coordinator applied them:
  - E0043's description of the retry outcome exposure;
  - the curve-shape wording in E0041, E0043 and E0044;
  - the stated reason E0044's attribution was descriptive;
  - the E0042 stage time and NLL range;
  - rounding.
- **Scope of the audit.** The reviewer recomputed every contrast from the sealed grids and re-hashed every archive file. It read no pilot test payloads or scores and no confirmation data.

| Record | Result reviewed | Paired development F1 difference and 95% interval |
| --- | --- | ---: |
| [E0041](../experiments/E0041/result.md) | Valid non-improvement versus E0038 | +0.0022662 [−0.0011466, 0.0056555] |
| [E0042](../experiments/E0042/result.md) | Valid non-improvement versus E0038 | +0.0019860 [−0.0010632, 0.0051213] |
| [E0043](../experiments/E0043/result.md) | Valid non-improvement versus E0038; the retries were sound, the text corrected | −0.0001839 [−0.0023731, 0.0019251] |
| [E0044](../experiments/E0044/result.md) | Valid promotion over E0038, with two factors | +0.0078064 [0.0044129, 0.0112315] |
| [E0045](../experiments/E0045/result.md) | Valid non-improvement versus E0044 | −0.0013945 [−0.0045475, 0.0018000] |

## Replays and recomputation

**Contrasts.** Every primary, EMA, matched-minus-shuffled, truncation, split-half and leave-one-out contrast agrees with the sealed summaries to seven decimals.

**Selection.**
- The selected looks are the earliest raw-NLL minima.
- The cutoffs are the lowest-cutoff grid argmaxes.
- The control grids are bit-equal to their source archives.

**Shared trajectories.** State hashes and NLL confirm each of these:

| Run | Matches |
| --- | --- |
| E0041, looks 0–720 | E0038's even looks |
| E0044, looks 0–720 | E0042's even looks |
| E0043, looks 0–720 | E0038 (diverges at look 721) |
| E0042 and E0045, look 0 | Their controls |

**Training order.** All five runs use E0038's batch sequence. In each, the per-row dual flags equal the sealed O/D log.

**E0043's schedule.** Its pre-step rates match the registered schedule exactly.

**E0041's descriptive outputs.** The F1 curve and the true-prefix diagnostic were computed on a separate scorer and after selection. Neither leaks into selection. The exposure gap was 0.011989 [0.010108, 0.013931], unchanged from E0038.

**E0045's divergence at update 1.** It comes from the shared gradient clip, not from a bug.
- Rebuilt in memory, the shared-parameter gradients before clipping are bitwise equal to E0044's.
- The pre-clip norm is 526 for seed 7 and 361 for seed 17, against a clip of 10.
- With E0044's clip coefficient imposed, the shared parameters after update 1 equal E0044's bit for bit.

## Launches and repairs

**E0043.** Four runner versions were used. They changed only:
- a length constant;
- the split prefix gate, which now reads orientation from the actual flags;
- the removed constant-rate assertion;
- the order of writes and asserts;
- a smoke switch;
- the seal lookup.

The training, the schedule, selection and scoring are untouched. The prefix gate is genuine: it compares `C.flag_log`, the mask `train_batch` applies, with E0038's archived string.

Before retry-02's assertion fired, its log had printed EMA development NLL, and `fit_pool` had written `fit/ema_selected_internal/`. Retry-03 overwrote those files, against the preservation rule. No F1 was seen. Retry-03 reproduced all 13 printed values per seed exactly, so the deterministic retries could not select on outcomes. The sealed `deviations.json` statement that the failure was raised before any fit output was written is inaccurate. The seal stays unchanged, and the result text was corrected instead.

The smoke test is non-evidential, but its summaries carry no explicit marker. Future smoke outputs should be labelled.

**E0042.** It had two repairs:
- a one-token fix in the descriptive curve scorer, made after a launch that stopped at look 0;
- two `experiment_id` literals, followed by rescoring from the same checkpoints.

The superseded per-graph rows equal the final ones.

## Archive

- All five manifest digests match.
- All 974 listed files (285,351,952 bytes) re-hashed cleanly. No unlisted or missing files were found.
- Each plan was committed before its first launch and left unchanged.
- The launch snapshots equal the published sources. The promoted E0044 checkpoint digests match.
- A git-ignored `E0045/__pycache__` shows one import was made without `-B`. It was not staged.

## Comparison notes

**The 2×2 design.** E0038, E0041, E0042 and E0044 cross two passes against three with 34,560 updates against 69,120. All four share graphs, seeds, pool and batch sequence.

| Effect (descriptive, unregistered) | Estimate | 95% interval |
| --- | ---: | --- |
| Budget main effect | +0.0040433 | [0.0016094, 0.0064039] |
| Third-pass main effect | +0.0037631 | [0.0011683, 0.0064352] |
| Interaction | +0.0035542 | [−0.0002328, 0.0072910] |

The interaction comes out at +0.0036 under split-half cutoffs and +0.0049 under leave-one-out cutoffs. It is suggestive and unresolved.

**Curves.**
- **E0041.** Its fixed-cutoff curves are flat within about 0.002 from about 46,000 updates. The reported "peaks" are single-point maxima on curves with 0.002–0.004 point-to-point noise.
- **E0044.** All four of its curves are still rising over looks 960–1,440, so a three-pass plateau has not yet been observed.
- **E0043.** Its tail rose 0.006–0.009. The raw curve sat about 0.002 above constant-rate states at matched updates, consistent with decay acting as averaging.

**Noise floor.** The per-contrast standard error is 0.0011–0.0018. EMA minus own raw was positive in all five runs, but resolved only in E0042 and E0045.

## Development-set reuse

**Extent of reuse.** 46 records (B0000 and E0001–E0045) have been scored on the same 64 development graphs, all with seeds 7 and 17, and 16 were promoted. Each design was chosen from earlier development results.

**E0044's direction is robust.**
- It sits 4.4 standard errors above E0038 and beats both single-factor arms by at least 0.0055 in every seed.
- It survives cross-fitted cutoffs.
- Measured cutoff optimism is only 0.001–0.0015.

**The level is the risk.** Promotions near the 0.005 bar carry up to about one standard error of winner's-curse inflation, and the shared graph sample favors recipes that suit these 64 graphs. The incumbent's 0.9107 is plausibly a few thousandths optimistic. This is a judgment, not a measurement. It does not threaten C0002's primary contrast against B0000 (about +0.15), but it biases the absolute level and small-effect attributions.

**Structural risk.** Promotions reset the counter, so C0002 may stay deferred while reuse grows.

**Advice.** Do not freeze C0002 now, because it is single-use. Continue under the current rule, but put the stopping question to the user. Any interim fresh check, such as a second development cohort, changes a user decision and needs the user's approval.

## Follow-ups for batch 10, ranked

1. **Extend E0044's trajectory to 138,240 updates.**
   - **Control:** E0044 raw.
   - **Single factor:** the update budget.
   - **Cadence:** a look every 96 updates, 1,441 looks.
   - **Gate:** the first 69,120 updates must be bit-equal to E0044.
   - **Descriptive outputs:** the F1 curve at E0044's cutoffs and the third-pass norm.
   - **Why:** E0044's curves are still rising, so this tests the open plateau question directly.
   - **Expected gain:** +0.001 to +0.004.
   - **Cost:** about 55–60 minutes.
2. **Widen the encoder hidden layer from 48 to 96 without changing its starting function, on E0044's recipe.**
   - **Control:** E0044 raw.
   - **Construction:** 48 new tanh units feed a zero-initialized, bias-free (16 × 144) projection that is added to `second`'s output. The starting function is bitwise E0023's.
   - **Gates:** start identity and a nonzero first gradient. Divergence through the clip from update 1 is expected.
   - **Expected gain:** 0 to +0.005.
   - **Cost:** 35–40 minutes.
   - **Latent width:** do not widen the 16-dimensional latent as an ordinary candidate.
3. **Beam decoding within free rollout on E0044's frozen states.**
   - **Control:** E0044 raw greedy.
   - **Single factor:** search, with width 4 over parent sets and q calibrated on the standard grid.
   - **Gates:** beam width 1 must reproduce E0044's covers bit for bit. Cover validity and target substitution must pass, and cutoff cross-fits are reported.
   - **Expected gain:** low prior, 0 to +0.004. The exposure gap of about 0.012 is the largest visible headroom.
   - **Cost:** implementation plus about 15 minutes.
