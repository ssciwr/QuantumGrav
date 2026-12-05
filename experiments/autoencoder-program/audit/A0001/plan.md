# A0001 one-shot audit cohort for frozen B0000, E0048, E0051 and E0055

## Purpose and status

The [batch-11 review](../../reviews/batch-11.md) found that 64 development graphs have now been reused for about 55 records, so the absolute level of 0.9449 is likely a few thousandths optimistic and small attributions are fragile. It recommended an optional one-shot audit cohort. On 2026-12-05 the user approved it ("Yes one off go").

**A0001 is an audit, not an experiment record and not confirmation.**
- It changes no model, cutoff or checkpoint. It fits nothing and calibrates nothing.
- It is never used for selection: not for promotion, set Q, cutoffs, checkpoint choice, the non-improvement count, or the batch-12 run order, which stays as registered.
- It does not replace C0002. C0002 keeps its own reserved range starting at 1,000,000.
- It is drawn once and scored once. Never redraw it or rescore it without the user's approval.

## Cohort

- **Draw.** 256 graphs of 64 atoms, 1+1D, with base seed 200000. Sample k uses `Xoshiro(200000 + k)`, so the seeds are 200001–200256. The range is disjoint from the pilot seeds 64001–64512, train-extra-01 to 03 (100001–111904) and the confirmation range starting at 1,000,000. Reserve 200001–200256 for A0001 only.
- **Generator.** Exactly E0039's recipe (`experiments/E0039/generate.jl`), changing only the base seed, the count and the output path: the user's local CausalSets.jl at `~/.codex/worktrees/sparse-links-causets/CausalSets.jl`, clean at commit 67c21ae (record `rev-parse` and `status`), Julia 1.13.4 with `--startup-file=no` and at most 4 threads, depot, environment and TMPDIR under `/Users/fabianwagner/.cache/quantumgrav-a0001-julia/`. No symlinks, no `rm -rf`.
- **Output.** Write only to `data/audit-01/` on the external volume. Seal it separately and read it back.
- **Data checks** (E0039's, applied to the new cohort; stop on any failure):
  1. Thread invariance on the first 64 samples.
  2. Validity: 256 graphs of 64 atoms with valid ordered covers.
  3. Disjointness: no fingerprint collides with any graph or dual in train-extra-01 to 03, any pilot training graph, or any development graph. Report self-duals and any duplicate inside the cohort. Do not read the pilot test fold.
  4. KS tests against the 384 pilot training graphs on link count, maximum in-degree, maximum out-degree and longest chain. Stop if any p is below 0.001.

## Frozen models

All at their locked development checkpoints and cutoffs, seeds 7 and 17. Verify every checkpoint SHA-256 and the archive manifests below before loading.

| Model | Seed 7 checkpoint, cutoff | Seed 17 checkpoint, cutoff | Development mean F1 |
| --- | --- | --- | ---: |
| B0000 nonlinear | `a237244e…51fc5`, 0.44 | `336a1dd6…3a546`, 0.50 | 0.7568212 |
| E0048 EMA | `8eb85794…3f3454`, 0.58 | `856e2570…f382d2`, 0.55 | 0.9225319 |
| E0051 EMA | `decfb827…ca50533`, 0.66 | `725a1ae8…894714`, 0.59 | 0.9312840 |
| E0055 EMA | `c95cf65f…f0f0fb`, 0.54 | `5032c4dc…7e235d`, 0.64 | 0.9448721 |

Full digests are in [baseline/README.md](../../baseline/README.md), [E0051's plan](../../experiments/E0051/plan.md), [E0051's result](../../experiments/E0051/result.md) and [E0055's result](../../experiments/E0055/result.md).

| Manifest | SHA-256 |
| --- | --- |
| `B0000/attempt-01/artifact-manifest.json` | `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036` |
| `E0048/attempt-01/artifact-manifest.json` | `15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6` |
| `E0051/attempt-01/artifact-manifest.json` | `abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab` |
| `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |

**Inference code.** Build each model with its own sealed runner's model construction and free greedy rollout (E0048's, E0051's and E0055's `run_experiment.py`; B0000's `baseline/run.py`). The unreviewed C0001 draft `confirmation/run_confirmation.py` shows a working B0000 inference path and may be read as a guide. Load the audit graphs with the same reader and ordering the runners use for train-extra data. No training, no calibration.

## Ordered execution and gates

1. **Storage and provenance.** Check the mount (distinct device, at least 1 GiB free, write probe inside `A0001/attempt-01/`). Save source snapshots, hashes, environment, command lines and the launch commit. Preserve any failed launch; never edit archived files in place. If this plan is inconsistent or impossible as written, stop before drawing and report to the coordinator.
2. **Inference preflight, before the draw.** For each model and seed, replay the locked development F1 on the 64 development graphs at the locked cutoff with the audit harness. It must equal the archived per-graph values (within `1e-6` per graph). Halt on any mismatch: do not draw.
3. **Draw and data checks** as above. Seal `data/audit-01/`.
4. **Score once.** For each model and seed, free greedy rollout on the 256 audit graphs at the locked cutoff. Save per-graph rows (seed, graph index, generator seed, F1, precision, recall, predicted and true link counts). Check cover validity of every rollout. As a sanity control, score E0055 EMA with codes cyclically shuffled by one graph; matched minus shuffled must be large and positive.
5. **Analyse** (descriptive only; graph-paired seed means, 10,000 bootstrap resamples over the 256 audit graphs with `default_rng(20261202)` and `integers(0, 256, 256)`):
   - per model: audit mean F1 per seed and overall, with its 95% interval, beside the development mean; the difference audit minus development (development held fixed);
   - successive contrasts on the audit cohort, with intervals and seed deltas: E0048 − B0000, E0051 − E0048, E0055 − E0051, E0055 − E0048; beside the development values (+0.008752 for E0051 − E0048, +0.013588 for E0055 − E0051 and +0.022340 for E0055 − E0048, computed from archived per-graph rows);
   - per-graph F1 range and the error counts (missed and false links) per model.
6. **Seal and report.** Seal the attempt with `artifact-manifest.json` (including `launch_commit`), read it back, keep the sealer's stdout outside the manifest. Report commands, paths, digests, runtime, bytes, every gate, all numbers, deviations and the first unresolved failure. Send it once and leave no background watchers.

## Concurrency

E0058's fit runs at the same time on two threads. The user has allowed parallel work; A0001 writes only under `audit/A0001/` in the checkout and `A0001/` and `data/audit-01/` on the archive, never E0058's files. Use at most 4 threads in total. E0058's wall-clock timing may be affected; its results are not.

## Caps

Two hours, 1 GiB. Expected about one hour.
