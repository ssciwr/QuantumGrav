# E0027 result: 360-epoch constant-rate extension of E0025

**Decision: promoted, pending batch-06 review.** The raw-selected candidate gained +0.0084189 mean development F1 over E0023, with interval [0.0052699, 0.0116161]. Both seeds favored it and every check passed, which meets the standard rule. E0027 becomes the incumbent at 0.8672975 and the consecutive valid non-improvement count resets to 0.

This is a budget-only promotion, so batch-05 finding 7 applies. The incremental step over the identical trajectory's 180-epoch truncation (E0025 raw) is +0.0043403 [0.0018437, 0.0069026], with both seeds positive. The EMA selection again did not beat raw selection: −0.0009976 [−0.0028274, 0.0008461].

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `89e62ba9…fdde`) at launch HEAD `6675e5c`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:**
  - `run_experiment.py` `c0a7098efc5131a21947c3cdeee858f81a293831f80f4d446b9146c3e4ffdfad`, equal to the archived `launch-runner.sha256`.
  - `run_attempt.sh` `a694be2115f305084bbf9ca226d28679b4607033234a6454c9db9feec62a1731`.
  - `seal.py` `41b86634a4fd6afae108f4a9bde64036b5fc1cf375964ffb02484fae4520a4d7`.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0027/attempt-01/`.
  - `artifact-manifest.json` SHA-256 `3cb6f338314fa35b724cb60ccb1772d79162c987ce874cf50f46ecf85e96bd85`. It lists 72 artifacts (10,099,468 bytes), all read back.
  - Raw checkpoints, the new incumbent: `7/raw/checkpoint.pt` `f68cf61dfa92da3209342075aff56ec604bd83358029510fe5fe33c6418eab7c` and `17/raw/checkpoint.pt` `1005b6081f6106aa37c0b149e77fb8f2613002ac4715b53d942c296d219c5578`.
  - EMA checkpoints: `7/ema/checkpoint.pt` `17fb9e1f…2ebb` and `17/ema/checkpoint.pt` `7a688f61…84fb`.
  - The fits took 103.7 s and 100.2 s. Total runtime was 231.7 s.
- **Fit:**
  - The unmodified `torch.optim.Adam` was used at a constant 1e-3.
  - `e0002.EPOCHS` was asserted to be 60, then set to 360 in memory. Each seed ran 4,320 updates.
  - Learning rates were observed through torch's global optimizer step-pre-hook, which only observes. All 4,320 were exactly 1e-3, with a single param group.
- **Preflight:** passed.
  - Locked replays of E0019, E0023, E0025 raw and E0025 EMA, with absolute error 0.0.
  - Frozen tensors, the epoch-0 callback (error 0.0), the EMA swap, and the encoder perturbation and restore.
- **Nested identity with E0025:** computed, not hard-coded. All checks passed for both seeds.
  - The first 2,160 trace entries are equal, and E0025's trace digest matches its locked value.
  - The raw state at epochs 173 and 165, and the EMA state at epoch 180, are `torch.equal` to E0025's checkpoints.
  - The raw and EMA curves and the per-epoch raw-state hashes for epochs 0–180 are equal.
- **Review-fix assertions:**
  - Frozen-tensor equality on every loaded, selected and scored state.
  - Altered-target rescoring changes F1 for every arm and condition, while the generated covers are identical.
  - Selected-state vector and scalar diagnostics.

## Development results

Each cell gives selected epoch / threshold → F1.

| Seed | Raw candidate (primary) | EMA secondary | E0023 | E0025 raw | E0025 EMA |
| --- | --- | --- | --- | --- | --- |
| 7 | 340 / 0.54 → 0.8730547 | 357 / 0.58 → 0.8721536 | 60 / 0.56 → 0.8632742 | 173 / 0.53 → 0.8674640 | 180 / 0.61 → 0.8685897 |
| 17 | 356 / 0.62 → 0.8615403 | 360 / 0.59 → 0.8604461 | 59 / 0.56 → 0.8544829 | 165 / 0.51 → 0.8584504 | 180 / 0.57 → 0.8572499 |
| Mean | 0.8672975 | 0.8662999 | 0.8588785 | 0.8629572 | 0.8629198 |

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Raw − E0023 (primary) | +0.0084189 | +0.0097804 | +0.0070574 | [0.0052699, 0.0116161] |
| Raw − E0025 raw (budget step 180 → 360) | +0.0043403 | +0.0055907 | +0.0030899 | [0.0018437, 0.0069026] |
| EMA − E0025 EMA | +0.0033800 | +0.0035639 | +0.0031962 | [0.0014606, 0.0053252] |
| EMA − raw | −0.0009976 | −0.0009010 | −0.0010942 | [−0.0028274, 0.0008461] |
| Raw − E0025 EMA | +0.0043776 | +0.0044649 | +0.0042904 | [0.0022668, 0.0065472] |
| EMA − E0023 | +0.0074213 | +0.0088794 | +0.0059632 | [0.0042651, 0.0107166] |
| Raw matched − shuffled | +0.7369912 | +0.7415717 | +0.7324108 | [0.7279891, 0.7461564] |

- **Bootstrap:** 10,000 resamples of the 64 graphs with seed 20261202, after averaging the seed differences within each graph.
- **Validity:** every arm had 64/64 valid ordered covers under matched and shuffled codes, with zero exact matches.

**Development NLL curves over epochs 0–360:**

| Seed | Curve | Minimum (epoch) | Value at 360 |
| --- | --- | --- | ---: |
| 7 | Raw | 92.208 (340) | 93.811 |
| 7 | EMA | 91.761 (357) | 91.790 |
| 17 | Raw | 100.881 (356) | 101.130 |
| 17 | EMA | 100.397 (360) | 100.397 |

The raw curves are noisy near the end. The mean of the last 10 epochs is below the previous 10 for all four curves, so the budget axis is not yet exhausted.

## Deviations

- **Failed first launch.** It failed before any optimizer update. `torch.optim.optimizer` was not reachable as an attribute when the hook was registered.
  - The failed bytes (`failed-prefit-run_experiment.py`, `d3d54e69…5ee2`) and log (`run.failed-prefit-hook.log`) are preserved and sealed.
  - The fix changed only the import, to `from torch.optim.optimizer import register_optimizer_step_pre_hook`. The coordinator checked the diff.
  - As a result, the archived `launch-run_experiment.py` holds the pre-fix bytes. The executed runner's digest is in `launch-runner.sha256` and equals the committed file.
- `commands.txt` records the second launch's start time.

## Batch-06 review annotation

[Batch 06](../../reviews/batch-06.md) finding 3: the archived `launch-run_experiment.py` holds the pre-fix bytes `d3d54e69…5ee2`. Only the executed runner's digest, `c0a7098e…fdad`, was recorded before the second launch, and those bytes became immutable in commit `9b7308b`. The start time 1796291578 (10:52:58) and the runner digest in `commands.txt` belong to the first, failed launch, which made zero updates. Because the seal's 1,800 s cap was measured from that earlier start, the check was conservative. The evidence is unaffected.
