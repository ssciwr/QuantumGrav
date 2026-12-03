# Decoder memorization results

The width-16 step-context decoder did not recover the eight training
graphs in free generation with freely optimized latents. Matched latents
lowered teacher-forced link NLL relative to shuffled latents for every
graph in both seeds, by an average of 10.845 nats per graph. They also
lowered mean NLL by 2.025 nats per graph relative to the shared-latent
control.

The teacher-forced advantage translated into a mean free cover-link F1
gain of only 0.00079 over the shuffle. Matched F1 averaged 0.10489,
below the shared control's 0.10840 in the mean and in each seed. None
of the 512 matched rollouts reproduced the target cover exactly in the
original topological indexing. All eight targets had 64 atoms and five
minimal atoms.

## Means by training seed

NLL is teacher-forced link NLL in nats per graph. Free F1 averages the
32 sampled covers per graph, then averages over the eight graphs.
Exact covers count rollouts with F1 equal to 1 in the original
topological indexing. There are 256 rollouts per condition and seed.

| Seed | Matched NLL | Shuffled NLL | Shared NLL | Matched F1 | Shuffled F1 | Shared F1 | Exact covers (matched / shuffled / shared) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | 499.226 | 509.293 | 500.121 | 0.10445 | 0.10380 | 0.10898 | 0 / 0 / 0 |
| 17 | 497.644 | 509.267 | 500.798 | 0.10534 | 0.10441 | 0.10782 | 0 / 0 / 0 |
| Mean | 498.435 | 509.280 | 500.460 | 0.10489 | 0.10410 | 0.10840 | — |

## Learning curves

The table gives the initial and final mean training NLL. The CSVs
record the loss after every completed update.

| Seed | Arm | Update 0 | Update 1,000 |
|---|---|---:|---:|
| 7 | individual | 832.430 | 499.226 |
| 7 | shared | 810.687 | 500.121 |
| 17 | individual | 750.486 | 497.644 |
| 17 | shared | 753.493 | 500.798 |

## Scores by graph

IDs are the original pilot Zarr sample indices. The graph manifests
contain the full IDs and the per-graph rollout seeds.

| Seed | Sample ID | Shuffled donor | Matched NLL | Shuffled NLL | Shared NLL | Matched F1 | Shuffled F1 | Shared F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 33 | 433 | 444.882 | 448.319 | 445.509 | 0.11986 | 0.11016 | 0.11640 |
| 7 | 501 | 3 | 537.375 | 539.178 | 533.677 | 0.09290 | 0.10199 | 0.10721 |
| 7 | 284 | 501 | 535.514 | 556.358 | 540.650 | 0.10547 | 0.09599 | 0.10242 |
| 7 | 3 | 440 | 492.770 | 515.806 | 495.444 | 0.09638 | 0.08670 | 0.10435 |
| 7 | 298 | 284 | 508.285 | 516.207 | 509.320 | 0.11498 | 0.10508 | 0.10393 |
| 7 | 440 | 428 | 498.741 | 507.921 | 501.727 | 0.10314 | 0.11207 | 0.11896 |
| 7 | 433 | 298 | 504.732 | 512.198 | 504.060 | 0.09665 | 0.11238 | 0.11141 |
| 7 | 428 | 33 | 471.506 | 478.355 | 470.583 | 0.10619 | 0.10603 | 0.10718 |
| 17 | 33 | 433 | 442.470 | 445.879 | 444.918 | 0.10861 | 0.11017 | 0.11929 |
| 17 | 501 | 3 | 535.769 | 538.899 | 535.842 | 0.10452 | 0.09882 | 0.09755 |
| 17 | 284 | 501 | 534.499 | 556.117 | 543.419 | 0.10674 | 0.09747 | 0.09602 |
| 17 | 3 | 440 | 492.277 | 513.527 | 495.615 | 0.09061 | 0.08708 | 0.10382 |
| 17 | 298 | 284 | 506.446 | 516.742 | 509.237 | 0.11666 | 0.11591 | 0.10329 |
| 17 | 440 | 428 | 496.707 | 509.280 | 501.371 | 0.10646 | 0.11090 | 0.12234 |
| 17 | 433 | 298 | 503.154 | 513.492 | 503.719 | 0.10538 | 0.10357 | 0.11321 |
| 17 | 428 | 33 | 469.833 | 480.202 | 472.263 | 0.10372 | 0.11132 | 0.10701 |
