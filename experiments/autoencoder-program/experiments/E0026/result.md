# E0026 result: cosine learning-rate annealing over the E0025 budget

**Decision: valid non-improvement, pending batch-06 review.** The cosine-annealed raw candidate gained +0.0018486 mean development F1 over E0023, with interval [0.0000117, 0.0037172], far below 0.005.

At equal budget on the identical batch order, annealing was **worse** than E0025's constant rate: raw − E0025 raw was −0.0022301 [−0.0038931, −0.0005425], with both seeds negative. The constant-rate descent at 180 epochs is not converted into a better endpoint by decaying the rate.

E0023 remains incumbent. The consecutive valid non-improvement count rises to 3.

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `c9e29a75…a75ff`) at launch HEAD `c243fd0`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:**
  - `run_experiment.py` `0e991c5bea74aa62cc693cafe3dbe100b9930b1b734594e22bc2db3c736594db`, byte-identical to its launch copy.
  - `run_attempt.sh` `9e588d16cffd8a81c5d871a6c1f41d84e2db20dd3cd02e4cdfa1a03419dd8dee`.
  - `seal.py` `51dcbba219db6c12e38def85095943172c3e64a65048d59ea2b53f35846c3426`.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0026/attempt-01/`.
  - `artifact-manifest.json` SHA-256 `1289a86fda99748dfd26f494b2d1513f983180d80ffcb8d925451924053b7cd4`. It lists 70 artifacts (8,499,243 bytes), all read back.
  - Raw checkpoints: `7/raw/checkpoint.pt` `ffecdbca…8ffd` and `17/raw/checkpoint.pt` `faef8d00…24f5`.
  - EMA checkpoints: `7/ema/checkpoint.pt` `243e356b…9770` and `17/ema/checkpoint.pt` `6dc9eeb1…7125`.
  - The fits took 45.6 s and 45.8 s. Total runtime was 117.4 s.

## Schedule injection

The runner temporarily swaps the module global `e0002.torch` for a forwarding proxy. The proxy's `.optim.Adam` is a subclass that sets each param group's learning rate from its own 0-based update count before every `step()`.

- The real `torch` and `torch.optim.Adam` are never modified. The global is restored in `finally`, with assertions.
- E0002's file is untouched.
- The 2,160 saved rates equal the formula exactly: from 1e-3 down to 5.3e-10, monotone non-increasing.

## Checks

- **Preflight:**
  - locked replays of E0019, E0023, E0025 raw and E0025 EMA (absolute error 0.0);
  - the epoch-0 callback against the start state (error 0.0);
  - the EMA swap and sensitivity checks, and the encoder perturbation and restore;
  - the first update at a constant 1e-3 is `torch.equal` to the scheduled first update.
- **Identity with E0025:** passed for both seeds.
  - All 2,160 batches equal E0025's locked trace.
  - The epoch-0 raw state equals the E0023 start state.
  - The in-fit first-update parameters equal the constant-rate first update.
- **Batch-05 review fixes:** all three are implemented.
  1. **Altered-target rescoring.** Each saved cover is regenerated identically and rescored against permuted development targets. The changed-F1 assertion passed in all 20 arm, condition and seed cases. The hard-coded flag is removed.
  2. **Frozen tensors.** All 9 non-trainable tensors are `torch.equal` to the E0019 cache model. This holds for the start state, both E0025 arms, both selected states and every scored arm.
  3. **IDs.** `summary.json` and the manifest both say E0026.
- **Selected-state diagnostics:** vector error 0.0, and each scalar equals its checkpoint value.

## Development results

Each cell gives selected epoch / threshold → F1.

| Seed | Raw candidate (primary) | EMA secondary | E0023 | E0025 raw | E0025 EMA |
| --- | --- | --- | --- | --- | --- |
| 7 | 159 / 0.61 → 0.8661315 | 178 / 0.62 → 0.8662247 | 60 / 0.56 → 0.8632742 | 173 / 0.53 → 0.8674640 | 180 / 0.61 → 0.8685897 |
| 17 | 140 / 0.55 → 0.8553227 | 180 / 0.57 → 0.8551059 | 59 / 0.56 → 0.8544829 | 165 / 0.51 → 0.8584504 | 180 / 0.57 → 0.8572499 |
| Mean | 0.8607271 | 0.8606653 | 0.8588785 | 0.8629572 | 0.8629198 |

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Raw − E0023 (primary) | +0.0018486 | +0.0028573 | +0.0008399 | [0.0000117, 0.0037172] |
| Raw − E0025 raw (schedule) | −0.0022301 | −0.0013324 | −0.0031277 | [−0.0038931, −0.0005425] |
| EMA − E0025 EMA | −0.0022546 | −0.0023651 | −0.0021441 | [−0.0038829, −0.0006320] |
| Raw − E0025 EMA | −0.0021927 | −0.0024582 | −0.0019272 | [−0.0036357, −0.0007447] |
| EMA − E0023 | +0.0017867 | | | [−0.0001792, 0.0037820] |
| EMA − raw | −0.0000619 | | | [−0.0012549, 0.0010961] |
| Raw matched − shuffled | +0.7306624 | +0.7374197 | +0.7239051 | [0.7217245, 0.7393059] |

- **Bootstrap:** 10,000 resamples of the 64 graphs with seed 20261202, after averaging the seed differences within each graph.
- **Validity:** every arm had 64/64 valid ordered covers under matched and shuffled codes, with zero exact matches.
- **Curve minima:** raw NLL reached its minimum at epochs 159 (94.347) and 140 (103.734), earlier than under the constant rate. EMA reached its minimum at epochs 178 and 180.

## Deviations

- The arm directories are `raw`, `ema`, `E0023`, `E0025_raw` and `E0025_ema`, and the fit evidence is under `<seed>/fit/`.
- The fit invocation reran preflight and overwrote `<seed>/preflight.json`. The standalone preflight is in `preflight/`.
- The identity flag `trace_sha256_matches_E0025_locked` is hard-coded true. The substantive checks are the manifest-hash verification of E0025's trace and the full 2,160-batch equality.
