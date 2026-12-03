# E0045 fourth zero-initialized neighbor-residual pass on E0044's recipe

**Decision: not promoted.** Adding a fourth neighbor-residual pass to E0044's recipe moved mean development free ordered cover-link F1 from 0.9107084 to 0.909314.

- The paired change was **−0.001394**, with 95% interval [−0.004547, 0.001800].
- Both seeds were negative: −0.001019 for seed 7 and −0.001770 for seed 17.
- E0044 remains the incumbent.
- This valid non-improvement raises the count of consecutive valid non-improvements from zero to one. It closes batch 09.

| Seed | E0044 raw F1 | E0045 raw F1 | Raw change | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9089860 | 0.907967 | −0.001019 | 1,398 / 0.58 | 0.909621 / 1,399 / 0.53 |
| 17 | 0.9124308 | 0.910661 | −0.001770 | 1,402 / 0.54 | 0.914067 / 1,434 / 0.54 |

The fourth pass lowered development NLL slightly. The raw minima were 62.506 and 61.452, against E0044's 63.003 and 61.932. Free F1 did not follow.

The EMA arm beat its own raw arm by +0.002530 [0.000443, 0.004639], but it did not resolve against E0044 raw: +0.001135 [−0.002135, 0.004409].

The descriptive F1 curves at E0044's cutoff plateau and become noisy from about look 600. Their peaks are 0.90834 and 0.91200 for raw, and 0.90981 and 0.91340 for EMA. Both residual norms are still growing at the end.

**Interpretation.** At 69,120 updates the three-pass model leads the two-pass model (E0044 − E0041: +0.005540 [0.002175, 0.009007]). A fourth pass added nothing further at this budget. This repeats the pattern in E0037, E0039 and E0042, where lower likelihood did not translate into free-rollout F1.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0044 raw | +0.001135 | [−0.002135, 0.004409] |
| EMA − own raw | +0.002530 | [0.000443, 0.004639] |
| Raw matched − shuffled | +0.77699 | [0.76896, 0.78513] |
| Raw − E0044 raw, split-half cutoff cross-fit | −0.001811 | [−0.005347, 0.001659] |
| Raw − E0044 raw, leave-one-out cutoffs | −0.001813 | [−0.005047, 0.001446] |

## Checks

All gates passed on the first launch, with no repairs.

- **Smoke test.** A non-evidential 384-update smoke test ran first.
- **Start identity.**
  - Look-0 raw and EMA NLL and the state hash equal E0044's.
  - The encoder output is bitwise equal to the three-pass encoder's.
  - A single Adam group holds E0044's parameters plus the zero fourth pass, whose first gradient is finite and nonzero.
- **Early state.** The state differs from E0044's from update 1 onward. That is expected: the new gradient enters the shared clip norm. The review confirmed this. The pre-clip gradient norm at update 1 is 526 (seed 7) and 361 (seed 17) against a clip of 10. With E0044's clip coefficient imposed, the shared parameters after update 1 equal E0044's bit for bit.
- **Batches and orientation.** The full 69,120-update batch trace and orientation equal E0044's. Every pass covers all 6,144 rows, with 180 presentations per orientation.
- **Optimizer and decoder.** Every parameter took 69,120 Adam steps, and the decoder stayed bitwise frozen.
- **Replays and scoring.**
  - E0044 raw replayed exactly.
  - Perturb-and-restore covered all parameters.
  - Callback equivalence, free target substitution and cover validity passed.
- **Test data.** The pilot test payloads stayed unused.

## Run and archive

The [plan](plan.md) was pushed at launch commit `c8be836`, SHA-256 `b210c4cb8cdc13ac1b61a6f9a9e60d0b08e790919a5978bff7dfaff0447c09ea`. A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 91 s |
| Fit (parallel) | 1,503 s |
| Scoring | 54 s |
| Wall clock | 1,647.9 s |

The coordinator re-verified `E0045/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `a92c7298a8f1e17fc76fb1afe134b5d919d7d97581b4f4638444a6e10579179e`, and it covers 208 artifacts totalling 69,544,909 bytes, all verified.

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `8c7ebe16d648c39becd44ed5bc33798bfe67cd86a124abd301cba1522bb29469` |
| `launch.py` | `5fe64be1e5cefaf9e59e8ffecec778bcb3b318aca37631120248fca609be5aeb` |
| `seal.py` | `b77bf4f8b1a11c9ed74f54aa25dd2f11d5c2cc16f6bd254c9bc4dc00df935b3a` |
| `verify_seal.py` | `37f11f7934302b8746deb3e568dc11971d151e8164d6ce7e26d03fe04ab9df7b` |
