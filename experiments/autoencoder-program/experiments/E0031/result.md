# E0031 result: cross-fitted checkpoint and threshold selection on the replayed E0029 trajectory

**Decision: valid non-improvement. This diagnostic cannot qualify.** It changes no weights and no decision. E0029 remains the incumbent at 0.8727362. The consecutive valid non-improvement count becomes 2.

**Full cross-fitting supports a positive E0029 gain over E0027 on development data.** For each graph, both the checkpoint and the threshold were chosen on the other half of the development graphs. The 1,440 − 360 contrast is +0.0048836 [0.0021245, 0.0075468], and both seeds are positive (+0.0011670 and +0.0086001). This meets the registered directional rule for proceeding with the original C0002 comparator set, with a mean below the 0.005 promotion threshold. [Batch 07](../../reviews/batch-07.md) confirmed this interpretation. The later C0002 comparison addresses the final incumbent versus the original reference.

The supporting evidence is uneven:

- **Seed 7 carries little of it.** Its fully cross-fitted gain is only +0.0012.
- **The 720 → 360 step alone is not supported.** Its interval is [−0.0002823, 0.0039756].
- **The 1,440 → 720 step is.** It gains +0.0030468 [0.0007755, 0.0053174].

## Run

- **Handoff:** [plan.md](plan.md), SHA-256 `f5ec96254cb1fdc365d32be670bd915cb13fda3577a54b22efc53e6c622b2ccd`, at launch HEAD `199c950`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:** each is byte-identical to its archived `launch-*` copy.

  | File | SHA-256 |
  | --- | --- |
  | `run_experiment.py` | `171f4d2ef4c527afe3ed3fc773255480550432af5b2e6e6fc8987127ac59dd55` |
  | `run_attempt.sh` | `856b900f3a5994b8fac3a6be63d94e84022a9eb2617f7c4379f466618e50c6f1` |
  | `seal.py` | `956e0a4fdc95d00d70b773fa631630972d0a2997d20636d391bcbdbbbfa77a9d` |

- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0031/attempt-01/`.
  - `artifact-manifest.json` SHA-256 is `395f54fe5efff4e1de932a5626f38b6a82caa52db0333d129b4a1c8cfd381b6a`.
  - It lists 299 artifacts, 26,310,397 bytes. The coordinator re-verified them all: 298 match.
  - The exception is `launch-fit.log`. Its manifest entry does not match the file (see Deviations).
- **Timing:**
  - The replay fits took 375 s for seed 7 and 372 s for seed 17.
  - The total was 1,241.1 s, counted from the preflight start. The cap was 1,800 s.
  - 132 states were rolled out: 78 for seed 7 and 54 for seed 17.

## Checks

All computed flags are true. Identity with E0029 was checked for both seeds before any rollout:

- the full 17,280-entry batch trace;
- all 1,441 per-epoch raw-state hashes;
- the raw and EMA curves;
- the EMA-selected epoch;
- each epoch's mean per-graph NLL, which equals the raw curve value;
- a constant learning rate of 1e-3.

The full-set argmins over 0–360, 0–720 and 0–1,440 are epochs 340, 610 and 789 for seed 7, and 356, 709 and 1169 for seed 17. Each equals E0027's, E0028's or E0029's archived epoch, and the state at each epoch is `torch.equal` to its archived checkpoint.

Other checks:

- **Preflight replays.** E0019, E0023, E0027 raw, E0028 raw, E0028 EMA and E0029 raw each matched their locked F1 within 1e-6.
- **Agreement with E0030.** The threshold-only grids and the cross-fitted vectors equal E0030's exactly.
- **Altered-target rescoring changed F1.** On E0029 raw it fell from 0.8766 to 0.1323 for seed 7, and from 0.8689 to 0.1282 for seed 17.
- **Frozen tensors.** Every rolled-out state has frozen tensors equal to the cache model's.
- **Temporary files.** Temp and cache stayed inside the attempt, and nothing was written to `/tmp`.

## Selection and optimism on the preregistered split

The split is `default_rng(20261204).permutation(64)`. The column TO holds the threshold-only cross-fitted F1, which keeps the full-set checkpoint. FCF holds the fully cross-fitted F1. Checkpoint optimism is TO − FCF.

| Seed / H | e_A | e_B | t_A | t_B | Locked | TO | FCF | Checkpoint optimism |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 / 360 | 340 | 351 | 0.54 | 0.53 | 0.87306 | 0.87227 | 0.87126 | +0.00101 |
| 7 / 720 | 340 | 693 | 0.54 | 0.60 | 0.87466 | 0.87381 | 0.87213 | +0.00169 |
| 7 / 1440 | 340 | 789 | 0.54 | 0.54 | 0.87658 | 0.87487 | 0.87242 | +0.00245 |
| 17 / 360 | 356 | 317 | 0.61 | 0.62 | 0.86154 | 0.86088 | 0.85859 | +0.00229 |
| 17 / 720 | 710 | 705 | 0.59 | 0.68 | 0.86562 | 0.86331 | 0.86139 | +0.00192 |
| 17 / 1440 | 1277 | 1169 | 0.59 | 0.65 | 0.86890 | 0.86657 | 0.86719 | −0.00063 |

For seed 7, half A's selection stays at epoch 340 at every horizon. Only half B's selection moves with the horizon.

## Fully cross-fitted paired contrasts

The bootstrap uses 10,000 resamples over the 64 graphs, with seed 20261202.

| Contrast | Mean | 95% interval | Seeds positive | Locked in-sample | Threshold-only cross-fitted |
| --- | ---: | --- | ---: | ---: | ---: |
| 1,440 − 360 | +0.0048836 | [0.0021245, 0.0075468] | 2/2 | +0.0054387 | +0.0041420 |
| 1,440 − 720 | +0.0030468 | [0.0007755, 0.0053174] | 2/2 | +0.0025983 | +0.0021527 |
| 720 − 360 | +0.0018367 | [−0.0002823, 0.0039756] | 2/2 | +0.0028404 | +0.0019894 |

## NLL-only analogue

Each value is the seed-mean held-out NLL at the epoch selected on the other half. Optimism is held-out NLL minus in-sample NLL.

| Horizon | Preregistered held-out NLL | Preregistered optimism | Held-out NLL over 200 splits (mean, [2.5, 97.5]) | Mean optimism over 200 splits |
| --- | ---: | ---: | --- | ---: |
| 360 | 97.060 | 0.569 | 97.143 [96.69, 97.86] | 0.773 |
| 720 | 95.524 | 1.242 | 95.435 [94.97, 96.00] | 1.171 |
| 1440 | 94.369 | 1.099 | 94.774 [94.09, 95.78] | 1.569 |

The held-out NLL improves from 360 to 1,440 epochs by 2.691 nats on the preregistered split. Over the 200 splits the improvement is 2.369 nats [1.308, 3.150], and it holds in every split. Selection optimism grows with the horizon, as the batch-06 reviewer expected, but it is smaller than the held-out gain.

## F1 sensitivity over 200 splits

The 120-state cap bound, so the analysis covered 2,342 of the 2,400 half-selections (97.6%). For the 1,440 − 360 contrast, 154 of the 200 splits were fully covered.

Across those 154 splits, the fully cross-fitted mean is +0.00548, with 2.5 and 97.5 percentiles of [0.00299, 0.00758], and it is positive in every split. This is descriptive only. The covered splits may differ systematically from those left out, because states were added in order of selection frequency.

## Interpretation

Choosing the checkpoint on the scored graphs biases the longer trajectories more, up to about 0.0025 F1 for seed 7 at 1,440 epochs. The bias is still small compared with the gain the longer budget gives. Thus, the budget increase from 360 to 1,440 epochs improves held-out development performance under full cross-fitting, and E0029's promotion over E0027 is supported.

Seed 7 contributes little to the F1 gain, although its held-out NLL improves. All of this is still development evidence, and only C0002 can confirm it.

## Deviations

1. **`launch-fit.log` changed after sealing.** The launch script appended the sealer's two stdout lines (its "Verified 299 artifacts…" line and the manifest digest) after `seal.py` had hashed the log. The file now hashes to `80610bf5d932196cdc3a346b14a26da3fba251777d903c304cae06b3c936c735` and holds only those two lines. The sealed manifest was not rewritten. Every other artifact matches. From E0032, the sealer's output goes to a file outside the manifested set.
2. **The run had two launches.** As in E0029, there was a preflight launch and then a fit launch. The fit launch repeats the same preflight per seed, so the RNG path matches E0029's. The cap clock started at the preflight launch.
3. **Some outputs went to different places.**
   - `e0002.fit`'s internal outputs are in `fit/ema_selected_internal/`, with an explanatory README.
   - The per-update learning rates are recorded as a count with a pass flag, not as a 17,280-entry list.
4. **F1-sensitivity coverage is counted by half-selection.** A split counts as fully covered when all four of its 360- and 1,440-epoch selections, two halves for each seed, were rolled out.
