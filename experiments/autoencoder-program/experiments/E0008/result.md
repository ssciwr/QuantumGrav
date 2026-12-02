# E0008 fitting with a fixed generated-prefix mixture

The corrected generated-prefix candidate reached 0.8088606 mean development F1. The paired gain over E0006 was 0.0045260 (95% interval [0.0019051, 0.0070881]). Both seeds improved and the mean gain fell below the registered 0.005 bar. E0006 remains incumbent. The consecutive valid non-improvement count advances to two, pending independent review.

| Seed | E0006 F1 | True-prefix continuation F1 | Candidate F1 | Candidate epoch / threshold |
| --- | ---: | ---: | ---: | --- |
| 7 | 0.8078082 | 0.8116549 | 0.8119273 | 47 / 0.53 |
| 17 | 0.8008609 | 0.8068649 | 0.8057939 | 49 / 0.54 |

The candidate was 0.0003993 below the equal-budget control (95% interval [−0.0025725, 0.0018072]), with opposite directions across seeds. The control gained 0.0049253 over E0006 (95% interval [0.0023132, 0.0075144]). The evidence leaves the contribution of the generated-prefix mixture unresolved. All 768 selected matched and donor-rotated covers were valid ordered reductions, with zero exact matches. Replacing scoring targets preserved predictions.

Attempt 01 used stale source codes in validation and yielded invalid checkpoint selections. Its remaining failed log and provenance were preserved and hashed. The first two pre-fit startup logs were overwritten and the attempt-01 runner digest is unavailable. The [repair authorization](repair.md) at `c3a69b2` retained the registered selection rule and allowed one replacement fit per seed-7 arm. Attempt 02 recomputed current-model codes and verified the callback against the original batched likelihood, including an encoder perturbation that separated current and stale codes. Both replacement seed-7 fits were completed once and reloaded after a diagnostic tolerance check stopped evaluation. Seed 17 was fitted once during the evaluation resume. The archive records the checkpoint, update-order evidence, diagnostic changes, and actual resume command. Seed-7 fit timings use curve-file timestamps as a proxy.

The gold-history test used exact forced histories and a floating-point tolerance of `rtol=1e-6, atol=1e-6` for cached logits. The sealed provenance key `gold_cache_logits_exact` overstates the numerical check. The underlying assertion and archive remain available for independent review.

The verified archive at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0008/attempt-02/` contains 37 listed artifacts. Its `artifact-manifest.json` digest is `3ce4519487f83cd73843e9804267e213aea4502477837fe4eb7af88e365c6236`. Total sealed elapsed time was 391 seconds. The candidate checkpoints' digests are `d0d88b15d3d24c94b3018522bc2170a2a7941f8fc0c5105ffc9d5bb422717ece` for seed 7 and `b224e5fe0b39b9a8adfa45a98f9cd487ce33e40f9a1b8d0ff34021c8629cc4cb` for seed 17. The [plan](plan.md) was pushed at `91589c2` before execution. Exact commands and input provenance are archived with the results.
