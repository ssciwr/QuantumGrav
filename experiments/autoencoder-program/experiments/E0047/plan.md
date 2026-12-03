# E0047 function-preserving widening of the encoder hidden layer on E0044's recipe

## Question and control

The encoder's first layer has 48 tanh units, and its propagated hidden state (`cat(h, incoming@h, outgoing@h)`, width 144) feeds `second`, a linear map to the 16-dimensional latent. Does doubling the hidden width to 96, added so that the starting function is unchanged, improve free ordered cover-link F1? This is batch-09 follow-up 2. The control is the sealed E0044 raw pair.

**The single factor is encoder hidden width.** Everything else is E0044's:
- the three-pass model, E0023 starting weights and fresh Adam moments;
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- constant Adam at 0.001, no weight decay, clip 10;
- 360 passes of 192 batches, 69,120 updates, validated every 48 updates for 1,441 looks (0–1,440);
- the loss, EMA 0.99, and the selection and scoring rules.

The latent stays 16-dimensional, and the decoder stays frozen.

## Construction

Install the widening on the bare encoder, before the three neighbor-residual passes are installed, so that it changes the two-pass base output `z0` that all three passes then read.

- **`first_wide`**, a new `nn.Linear(45, 48)` with weight and bias, registered on the model. Initialize it as PyTorch's default `nn.Linear` does (uniform on ±1/√45 for weight and bias), but draw only from a dedicated `torch.Generator` seeded with `20261205 + seed`. Draw nothing from the global RNG, so E0023's weights, the permutation stream and every other random draw stay identical to E0044.
- **`second_wide`**, a new bias-free `(16, 144)` parameter, initialized to zero.
- **Forward.** With `x = cat(features, incoming@features, outgoing@features)` as the existing encoder builds it, let `h2 = tanh(first_wide(x))` and `H2 = cat(h2, incoming@h2, outgoing@h2)`. The base output becomes `z0 + F.linear(H2, second_wide)`, where `z0` is the unchanged existing `second(...)` output. Then the existing first, second and third residual passes run as in E0044.
- **Optimizer.** All of E0044's 16 trainable tensors plus `first_wide.weight`, `first_wide.bias` and `second_wide` (4,512 new values) go in the single Adam group.

**Expected behavior.**
- At update 1, `second_wide` receives a finite, nonzero gradient. `first_wide`'s gradient is exactly zero, because `second_wide` is zero. It becomes nonzero from update 2.
- The shared clip norm changes, so every parameter diverges from E0044 from update 1 onward (as in E0045). Log the pre-clip norm and clip coefficient at update 1 for both runs.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0047/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - E0046's runner, `run_experiment.py` (SHA-256 `85ab5f44a8640a8a9345d21811f02782fb0c856328d382df818c2cd5b1610fe5`), with its `launch.py`, `seal.py`, `verify_seal.py`, smoke-test pattern, launch-specific output paths and save-before-assert ordering.
  - E0044's runner (SHA-256 `82301f2e81b47a4b51451a84e68a037927ba7dc2cb44cbdbd07abeb471d46d56`) for the 69,120-update, 48-update-look schedule.
  - E0045's runner for a start-identity gate where divergence through the clip is expected.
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

- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Run the probe only inside the new `E0047/attempt-01/`, and keep every file, log, scratch file and cache there.
   - Set every `experiment_id` label to E0047 before the first launch, and scan the copied sources for stale E0044/E0046 labels and for assertions that assume E0046's 138,240-update schedule, 96-update looks or 16 parameters.
   - Save launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve any failed launch, and list it with its repair in the sealed `deviations.json` and `repair-log.json`.
2. **Smoke test.** Run the complete path at a tiny budget before the real fit. Put it in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON, and make the gate readers ignore that key from the start.
3. **Preflight.**
   - **Start identity.** With the widening installed, the development encoder output (after all three passes) and raw and EMA NLL at look 0 must equal E0044's bitwise. The global RNG state after model construction must equal E0044's.
   - **Optimizer.** One Adam group of exactly E0044's 16 trainable tensors plus the three new ones, at rate 0.001, zero weight decay. `second_wide` is all zero and `first_wide` matches its generator draw.
   - **Update 1.** `second_wide`'s gradient is finite and nonzero, and `first_wide`'s is exactly zero. Log the pre-clip norm and clip coefficient for the candidate and for E0044 rebuilt in memory.
   - **Batch trace.** The first 48 updates' batches and orientation (taken from the actual dual flags) equal E0044's.
   - **Inherited checks.** Frozen tensors; perturb-and-restore on all parameters including the three new ones, comparing cached and uncached validation both while perturbed and at look zero; replay of E0044 raw at its locked cutoffs within `1e-6`, with grids equal to the archive.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously: one Adam, 69,120 calls.
   - Write every fit output to disk before any post-fit assertion, under launch-specific paths.
   - **Post-fit checks.** The full batch trace and orientation equal E0044's. Every pass covers all 6,144 rows once, with 180 presentations per orientation. Every parameter's Adam step count is 69,120, in one group with zero weight decay and constant rate 0.001. The decoder is bitwise frozen.
   - **Descriptive outputs**, never used for selection: free F1 at E0044's locked cutoffs every 12th look (121 points) for the raw and EMA states, and the Frobenius norms of `second_wide` and the third-pass matrix at every look.
   - Expect about 30–40 minutes in parallel. Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Use the earliest raw-NLL minimum over all 1,441 looks, and track the EMA minimum separately.
   - Calibrate cutoffs on 0.01–0.99, breaking ties toward the lowest.
   - Score E0044 raw at its locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, zero `second_wide`, score at the selected cutoff, and restore exactly.
   - Create every output directory before writing, and save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary.** Candidate raw minus E0044 raw: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries.** EMA minus E0044 raw, EMA minus own raw, raw matched minus shuffled.
   - **Threshold diagnostics.** Threshold-only split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed, for the primary and EMA contrasts.
   - **Curves and NLL.** Raw development NLL medians over looks 600–720 and 1,320–1,440 against E0044's, the per-seed minima, the F1-curve slope over looks 960–1,440 per 10,000 updates, and the norm trajectories.
   - **Caps.** Five-hour wall limit, run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.** Commands, paths, digests, runtime and bytes; every gate; all contrasts; deviations; the first unresolved failure, if any. Send the final report once, and leave no background watchers.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from two to three. E0047 is the second record of batch 10 (E0046–E0050).
