# E0037 doubled training pool at a fixed update budget

**Decision: not promoted.** Doubling the pool from 3,072 to 6,144 graphs at the same 17,280 updates changed mean development free ordered cover-link F1 from 0.8948696 to 0.8954795.

- The paired gain was **+0.0006099**, 95% interval [−0.0019302, 0.0030838].
- The seeds disagree: −0.0017636 for seed 7 and +0.0029835 for seed 17.
- E0033 remains incumbent.
- This valid null raises the count of consecutive valid non-improvements from three to four.

| Seed | E0033 raw F1 | E0037 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.8941284 | 0.8923647 | −0.0017636 | 1,394 / 0.54 | 0.8948892 / 1,438 / 0.55 |
| 17 | 0.8956108 | 0.8985943 | +0.0029835 | 1,353 / 0.60 | 0.8992668 / 1,426 / 0.54 |

Development NLL improved in both seeds. Median raw development NLL went from 81.4432 to 80.7289 (seed 7) and from 83.0100 to 81.9460 (seed 17) over looks 600–720. Over looks 1,320–1,440 it went from 76.4441 to 75.9468 and from 75.1219 to 74.0193. Those NLL gains did not carry over into a reliable F1 gain. At this update budget, doubling the pool again gave far less than E0033's eightfold increase from 384 to 3,072 graphs (+0.0118660).

## Data

- **Draw and environment.**
  - 3,072 new 64-atom sprinklings, seeds 102689–105760.
  - Generated with the unchanged E0033 generator.
  - Julia 1.13.4 on 4 threads.
  - The clean local CausalSets.jl checkout at `67c21ae`.
- **Data checks.** Every check passed:
  - **Thread invariance.** The first 64 samples are byte-identical.
  - **Validity.** All 3,072 graphs are valid ordered covers.
  - **Disjointness.** No new graph matches another new graph, a graph in the E0033 pool, a development graph, or any of their duals. No new graph is self-dual.
  - **Distribution.** The table below gives KS p-values against the pilot training graphs.
- The pilot test fold was not read.

| Statistic | KS p-value |
| --- | ---: |
| Link count | 0.7822 |
| Maximum in-degree | 0.9249 |
| Maximum out-degree | 0.6837 |
| Longest chain | 1.0000 |

## Run and checks

The run made 90 passes over 6,144 rows in batches of 32. Duals were presented on even passes, giving 45 presentations per orientation per graph. Optimizer, rate, loss, EMA, selection cadence (1,441 looks) and scoring were E0033's. All gates passed:

- **Pool-size equivalence.** Restricted to E0033's 3,072 rows, the run path reproduced E0033 exactly over 24 updates per seed: batches, sources, state hashes, and raw/EMA NLL at looks 0–2.
- **Full-pool checks.**
  - Every pass was a permutation of 0–6143.
  - Every dual equals the flipped, transposed original.
  - Each graph got 45 presentations in each orientation.
- **Optimizer.**
  - 17,280 optimizer calls.
  - One Adam group with zero weight decay and a constant rate of 0.001.
  - Final step count 17,280 on every parameter.
- **Inherited and scoring checks.**
  - The decoder stayed bitwise frozen.
  - Cached and uncached validation vectors agreed exactly under perturbation.
  - The locked control replays matched exactly. The E0033 grids are bit-equal to the archive.
  - Callback equivalence, free target substitution and cover validity all passed.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0033 raw | +0.0022084 | [−0.0003665, 0.0048102] |
| EMA − own raw | +0.0015985 | [−0.0000514, 0.0032918] |
| Raw matched − shuffled | +0.7637233 | [0.7553071, 0.7722087] |
| Raw − E0033 raw, split-half cutoff cross-fit | +0.0011030 | [−0.0015176, 0.0036774] |
| Raw − E0033 raw, leave-one-out cutoffs | +0.0006629 | [−0.0020678, 0.0034006] |

## Provenance and notes

- **Plan and run.** The [plan](plan.md) was pushed at launch commit `fa21654`, SHA-256 `d44dde71d2ee4221de0a2ec09a7ad90df7077f2760084533ecd15adc12f886fb`. A fresh Claude Sonnet 5.5 worker at low effort ran it.
- **Runtime.** Generation took 0.4 s, plus about 58 s to build the Julia environment. The data checks took 6 s and preflight 85 s. The two fits ran in parallel and took 386 s each, inside launches of about 445 s. Scoring took 50 s.
- **Clock record.** The launch records reconcile the clock: scoring ended 688 s after the first launch. The 166 s and 688 s first reported as stage durations were cumulative clock readings.
- **Worker changes.** The worker made the following changes and additions:
  - It dropped E0033's descriptive comparison with the pilot generator, which this plan did not request.
  - It added a prefix-equality diagnostic, which came out equal.
  - It made one probe file at the program root and removed it.
- **Seal output.** The sealer and verifier stdout are in the repository folder, outside the manifested set.

The coordinator re-verified every size and digest in both manifests. Paths are relative to `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

| Archive or source | SHA-256 |
| --- | --- |
| `data/train-extra-02/artifact-manifest.json` (2 artifacts, `links.bin` 4,453,548 bytes) | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
| `E0037/attempt-01/artifact-manifest.json` (175 artifacts, 20,527,973 bytes) | `a3b96e7bce8ec974f5e39f4904d11f7d79994e883f7131b3c71ed307b980cbcd` |
| `generate.jl` (byte copy of E0033's) | `d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3` |
| `check_data.py` | `5a9d251a8a61dc873f4fb1db71daf21595b5fc5964d181ba0f2cbce89c135251` |
| `pipeline.sh` | `64890d6c32b675a2ee0c07b33c169ee3a116bc0d55b0b43c68b8b67c5746d14d` |
| `run_experiment.py` | `b0fcd43d55f3f7b2c98bdc96c98363d94d8ec428f0daa4a32405db0e62e4ab6a` |
| `launch.py` | `e3c8cfb8f30022fd8a7657d33cf6b11a2e1a8b523469d56c6b2fbd8c5f63dedd` |
| `seal.py` | `eb827d7977542c38fd9f70ede4d34fad9ff976b018d1f423f8d8f4de5ad6f0dd` |
| `verify_seal.py` | `0c5b4ea5333033d10ac19ccb61f7466f441f52f56a969bc6242da81e4e8c2e04` |

Any future C0002 cohort must be checked for overlap with train-extra-02 and its duals.
