# E0046 extend E0044's trajectory to 138,240 updates

## Question and control

The batch-09 review found that E0044's fixed-cutoff free-F1 curves are still rising over looks 960–1,440, by about 0.0007–0.0023 per 10,000 updates. So a plateau has not yet been observed for the three-pass model. Does doubling E0044's own trajectory again, from 69,120 to 138,240 updates, improve free ordered cover-link F1? This is batch-09 follow-up 1. The control is the sealed E0044 raw pair.

**The single factor is the update budget.** Everything else is E0044's:
- the three-pass model;
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- constant Adam at 0.001, no weight decay, clip 10;
- the loss, EMA 0.99, and the selection and scoring rules.

The schedule is 720 passes of 192 batches, which is 138,240 updates, validated every 96 updates for 1,441 looks (0–1,440). The first 69,120 updates must reproduce E0044 bit for bit.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`, base `5795d38`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0046/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - E0044's runner, `run_experiment.py` (SHA-256 `82301f2e81b47a4b51451a84e68a037927ba7dc2cb44cbdbd07abeb471d46d56`), is the direct reference, with its `launch.py`, `seal.py`, `verify_seal.py` and smoke-test pattern.
  - E0041's runner shows the prefix gates for a budget extension.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests**, on `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |
  | `E0042/attempt-01/artifact-manifest.json` | `d170d026aa7be0179da0da0da722723c759d6bdd9dc7a64a8434cee436fec169` |
  | `E0044/attempt-01/artifact-manifest.json` | `34a4902067a48ab6aa35805037032ec615f5b8b8dffda0ee338fed1c8e8548f0` |

- **Control.** E0044 raw, with locked `(look, cutoff, F1)`:

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `7ab11eceed6b0b07d826b562903988259d5603243d79375b03e80456903d730d` | 1342 | 0.55 | 0.9089860245585442 |
  | 17 | `8a9465e814f18489b3158fbaaec45c0dca7a3c5a853718ecfbc15d66642515bc` | 1406 | 0.55 | 0.9124308479949832 |

- **Run setup.**
  - Seeds 7 and 17 start at their exact E0023 weights plus the zero third pass, with fresh Adam moments.
  - Deterministic CPU, one thread per seed. The two seeds run as parallel processes.
  - Use the same 64 development recipients in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Run the probe only inside the new `E0046/attempt-01/`, and keep every file, log, scratch file and cache there.
   - Set every `experiment_id` label to E0046 before the first launch.
   - Save launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve any failed launch, and list it with its repair in the sealed `deviations.json` and `repair-log.json`.
   - Keep the wall clock consistent with the stage durations.
2. **Smoke test.** Run the complete path at a tiny budget before the real fit, as E0044 did. Put it in `smoke-test/`. Write `"non_evidential": true` into every smoke summary.
3. **Preflight.**
   - **First 24 updates.** Must equal E0044's batches and sources. The raw state hash at update 48 must equal E0044's look 1. Raw and EMA NLL at look 0 must equal E0044's.
   - **Inherited checks.**
     - frozen tensors;
     - perturb-and-restore on all parameters, comparing cached and uncached validation, both while perturbed and at look zero;
     - replay of E0044 raw at its locked cutoffs within `1e-6`, with grids equal to the archive.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously: one Adam, 138,240 calls.
   - Write every fit output to disk before any post-fit assertion. Never overwrite an output from an earlier launch: use launch-specific paths.
   - **Prefix gate at look 720 (update 69,120).** Log each sub-check separately, then assert it:
     - the batch trace equals E0044's;
     - the orientation, taken from the actual dual flags, equals E0044's;
     - the raw state hash and the raw and EMA NLL at candidate looks 0–720 equal E0044's at looks 0, 2, …, 1,440;
     - every parameter's Adam step count is 69,120.
   - **Post-fit checks.**
     - every pass covers all 6,144 rows once, with 360 presentations per orientation;
     - every parameter's Adam step count is 138,240, in one group with zero weight decay and constant rate 0.001;
     - the decoder is bitwise frozen.
   - **Descriptive outputs.** Never used for selection:
     - free F1 at E0044's locked cutoffs (0.55 and 0.55) every 12th look, 121 points, for the raw and EMA states;
     - the third-pass norm at every look.
   - Expect about 50 minutes in parallel.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Use the earliest raw-NLL minimum over all 1,441 looks, and track the EMA minimum separately.
   - Calibrate cutoffs on 0.01–0.99, breaking ties toward the lowest.
   - Score E0044 raw at its locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - Create every output directory before writing, and save all grids and per-graph rows.
   - **Truncation contrast (descriptive).** Take the candidate's earliest raw-NLL minimum within looks 0–720, calibrate it by the same rule, and subtract E0044 raw.
6. **Analyse and seal.**
   - **Primary.** Candidate raw minus E0044 raw: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries.**
     - EMA minus E0044 raw;
     - EMA minus own raw;
     - raw matched minus shuffled;
     - the truncation contrast.
   - **Threshold diagnostics.** Threshold-only split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed, for the primary and EMA contrasts.
   - **Curves and NLL.**
     - raw development NLL medians over looks 600–720 and 1,320–1,440, and the per-seed minima;
     - the F1-curve slope over looks 960–1,440, per 10,000 updates;
     - a summary of the norm trajectory.
   - **Caps.** Five-hour wall limit, run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.**
     - commands, paths, digests, runtime and bytes;
     - every gate;
     - all contrasts;
     - deviations;
     - the first unresolved failure, if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from one to two. E0046 opens batch 10 (E0046–E0050).
