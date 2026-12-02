# Independent review of E0006–E0010

A fresh GPT-6.2 Sol reviewer at xhigh inspected the published code, run records and archives read-only. The review cleared the batch after the E0008 frozen replay. E0009 remains the incumbent at 0.8228561 development F1. The consecutive valid non-improvement count is one. B0000 remains the locked reference at 0.7568212. Fresh confirmation remains pending.

| Record | Publication | Verdict | Paired development comparison and 95% interval |
| --- | --- | --- | --- |
| E0006 | `e84131e` | Valid promotion after continuing the E0004 recipe | +0.0069347 [0.0045476, 0.0092848] vs E0004 |
| E0007 | `52a1de3` | Valid non-improvement. The comparison measures the combined recipe at matched planned budget | −0.0028509 [−0.0058540, 0.0001459] vs E0006 |
| E0008 | `e19d4f9` | Valid non-improvement from attempt 02, with candidate covers recovered in attempt 03. Attempt 01 is invalid | +0.0045260 [0.0019051, 0.0070881] vs E0006 |
| E0009 | `da65df1` | Valid promotion. Both seeds favored the added encoder pass | +0.0185215 [0.0150964, 0.0219324] vs E0006 |
| E0010 | `7ec9751` | Valid regression. Zero optimizer steps | −0.0020370 [−0.0038052, −0.0002601] vs E0009 |

## E0009 and comparison fairness

The added message pass gained 0.0135962 over equal-update continuation (95% interval [0.0106219, 0.0165441]). The advantage persisted at every common cutoff between the two selected cutoffs in each seed and on 58 of 64 recipients after averaging seed differences. Both fitted arms executed the same 720 updates per seed. Selected candidate/control checkpoints carried 720/720 updates in seed 7 and 708/672 in seed 17 under the common checkpoint rule. Capacity, joint retuning, and neighbor aggregation are bundled in the intervention. The E0008 and E0009 true-prefix controls match byte for byte in checkpoints, learning curves and sweeps, with identical cover tensors.

The reviewer recovered the seed-7 launch, first-resume and final E0009 runner bytes in memory and verified SHA-256 prefixes `07f0dc17`, `b77f5975`, and `fec33d7d` against archived commands and provenance. The source differences were resume handling, a post-fit assertion comparing a per-graph vector with a broadcast mean, and the scoring directory's reuse check. The training objective, fitter, checkpoint-selection callback and actual update tracing were unchanged. The two corrected selected-checkpoint comparisons recorded zero error. Each residual matrix received a nonzero gradient during fitting and its selected weights changed. The field `updates_with_gradients` counts optimizer steps. Seed-7 fit durations are absent.

## E0008 archive correction

Attempt 01 used stale source codes during checkpoint selection and stays invalid. Attempt 02 recomputed current-model codes. The reviewer independently checked all 2,880 saved mixing counts. The seed-7 mixing files predate the resume, its order JSON was reconstructed, and its fit durations are timestamp proxies. The repaired seed-7 fit source hash `affc92a9c0ba787591ffc528346bd0dc4e728eb4458547cb111aa047b08755e2` is recorded, but an exact source reconstruction could not be verified. Its curves, selected checkpoints, mixing records, and successful replay support the result. The gold-history float comparison used `rtol=atol=1e-6` despite its archive label.

The attempt-02 control saves overwrote both candidate cover tensors per seed. The worker replayed the two frozen candidate checkpoints at cutoffs 0.53 and 0.54 after the [supplemental plan](../experiments/E0008/review-replay.md) was pushed at `3e9ed9d`. The replay ran zero optimizer steps and zero threshold sweeps. The reviewer verified all 10 supplemental files and independently rescored the 256 recovered covers. All were valid ordered reductions. Precision, recall, F1, exact-match flags, birth-band F1 and NLL matched archived rows exactly. The attempt-02 seal is unchanged. The supplement at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0008/attempt-03/` has manifest SHA-256 `cfe30f4212ff3de75969e1b1f2a952b5874663a3a31d4e43f86c40b39185ac49`. The archived commands preserve the pre-evaluation source-check error and corrected replay.

## Cohort, evidence and next experiment

The reviewer verified seven manifests and 210 files, 22 threshold choices, 18 selected checkpoints, all reported paired intervals and 3,072 batch covers. Positioned reads confirmed the order, payload hashes, source groups, and distinct directed graph fingerprints of the 384 train and 64 development graphs. Free policies receive the fixed 64 × 16 float32 code through derived scores, known indices, and generated parent histories. E0010 adds a fixed cutoff schedule based on child index. Matched intervals condition on the two model seeds and reused development cohort. Shuffled intervals are descriptive because donor rotation couples recipients. E0010's runner has a redundant dependency on the local copy of the archived baseline manifest.

The next experiment is unchanged continuation from the locked E0009 checkpoints, whose selected epochs were 60 and 59. A parameter-matched node-local residual is a subsequent comparison to distinguish neighborhood information from increased capacity.
