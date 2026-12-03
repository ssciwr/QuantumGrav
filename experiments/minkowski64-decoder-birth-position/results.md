# Candidate birth position results

Candidate birth position lowered teacher-forced link NLL in all three
latent conditions. Matched NLL fell by 6.609 nats per graph. Mean matched
free cover-link F1 fell from 0.10489 to 0.10357. It was essentially flat
at seed 7 and fell by 0.00263 at seed 17. The shuffled and shared F1
means also fell.

With birth position enabled, the matched latent improved free F1 by
0.00233 over the shuffled latent and trailed the shared-latent control
by 0.00119. Both comparisons had the same direction at both seeds.
The matched–shuffled gap was 0.00079 with birth position disabled.
No rollout exactly reproduced its target in the original ordering.

| Seed | Birth position | Matched F1 | Shuffled F1 | Shared F1 | Matched NLL | Shuffled NLL | Shared NLL | Exact matches (matched / shuffled / shared) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | Disabled | 0.10445 | 0.10380 | 0.10898 | 499.226 | 509.293 | 500.121 | 0 / 0 / 0 |
| 7 | Enabled | 0.10442 | 0.10097 | 0.10590 | 494.846 | 506.363 | 494.343 | 0 / 0 / 0 |
| 17 | Disabled | 0.10534 | 0.10441 | 0.10782 | 497.644 | 509.267 | 500.798 | 0 / 0 / 0 |
| 17 | Enabled | 0.10271 | 0.10150 | 0.10361 | 488.807 | 508.222 | 494.553 | 0 / 0 / 0 |
| Both | Disabled | 0.10489 | 0.10410 | 0.10840 | 498.435 | 509.280 | 500.460 | 0 / 0 / 0 |
| Both | Enabled | 0.10357 | 0.10123 | 0.10475 | 491.826 | 507.292 | 494.448 | 0 / 0 / 0 |

F1 is the mean over the 32 free cover-link rollouts per graph and the
eight graphs, with equal weight per graph and seed. NLL is the mean
teacher-forced link NLL in nats per graph. Each seed contributes 256
rollouts per position and latent condition. The pooled rows therefore
contain 512 rollouts per condition.

The largest initial candidate logit difference was 4.47 × 10⁻⁸ at seed 7
and 2.98 × 10⁻⁸ at seed 17. The first sampled cover for each of the
eight individual latent initializations matched exactly between position
settings at both seeds.

Per-graph results include all rollout F1 values and teacher-forced decision
counts. See [seed 7 disabled](runs/7/disabled/metrics.json),
[seed 7 enabled](runs/7/enabled/metrics.json),
[seed 17 disabled](runs/17/disabled/metrics.json), and
[seed 17 enabled](runs/17/enabled/metrics.json).
