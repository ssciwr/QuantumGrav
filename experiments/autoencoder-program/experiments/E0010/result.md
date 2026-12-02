# E0010 birth-dependent link cutoff

The birth-dependent cutoff reduced mean development F1 from 0.8228561 to 0.8208190. The paired change was −0.0020371 (95% interval [−0.0038052, −0.0002601]). Both seeds favored the scalar cutoff. E0009 remains incumbent. The consecutive valid non-improvement count advances to one and the second batch is due for independent review.

| Seed | Control q / F1 | Scheduled q / F1 | Paired change | Scheduled precision / recall |
| --- | --- | --- | ---: | --- |
| 7 | 0.53 / 0.8258448 | 0.53 / 0.8240069 | −0.0018379 | 0.86350 / 0.78913 |
| 17 | 0.53 / 0.8198674 | 0.46 / 0.8176312 | −0.0022362 | 0.83794 / 0.79975 |

The frozen control matched E0009. A constant tensor cutoff reproduced the scalar path bit for bit. All 512 selected matched and donor-rotated covers were valid ordered reductions, with zero exact matches. The controls and candidate used the same scorer and generated-prefix recurrence. Median warm rollout took 45–46 ms for control and 45–54 ms for the scheduled policy. Zero optimizer updates were performed.

The runner preserved two pre-sweep failures and their corrected checks. The first used exact decimal equality on a float32 clipping endpoint. The second supplied a five-atom synthetic fixture to the 64-atom rollout. Both were corrected before any model scoring. The scheduled formula, data, and comparison followed the registered plan.

The [plan](plan.md) was pushed before execution at `57135f2`. The external archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0010/attempt-01/` contains 29 verified artifacts, including the exact commands, full sweeps, generated covers and per-graph rows. Its `artifact-manifest.json` digest is `f4bbd20ed2a40bba0e5ba43a068165c8d319595803699c946d1acc910b97bb49`.
