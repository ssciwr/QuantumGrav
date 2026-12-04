# E0050 a second function-preserving widening block on E0048's recipe

## Question and control

At 138,240 updates, widening the encoder hidden layer from 48 to 96 units gained +0.007105 [0.003504, 0.010669] over the narrow model (E0048 − E0046). The `second_wide` norm was still rising at the end of E0048. E0049 showed that decoding search adds nothing on E0048's states, so the remaining headroom lies in the encoder and its training.

Does a second widening block, from 96 to 144 units, added so that the starting function is unchanged, improve free ordered cover-link F1 on E0048's full recipe? The control is the sealed E0048 raw pair.

**The single factor is encoder hidden width.** Everything else is E0048's:
- the three-pass model;
- the first widening block, with `first_wide` as `nn.Linear(15, 48)` drawn from a generator seeded `20261205 + seed` and a zero bias-free `second_wide` (16 × 144);
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- constant Adam at 0.001, no weight decay, clip 10;
- 720 passes of 192 batches, 138,240 updates, validated every 96 updates for 1,441 looks;
- the loss, EMA 0.99, and the selection and scoring rules.

## Construction

The new block is a second copy of E0048's widening block. It reads the same input `x = cat(features, incoming@features, outgoing@features)`, which is 15-wide.

- **`first_wide2`** is a new `nn.Linear(15, 48)` with weight and bias. Initialize it uniform on ±1/√15, weight then bias, drawn only from a dedicated `torch.Generator` seeded `20261206 + seed`, and built with `skip_init` so that it draws nothing from the global RNG.
- **`second_wide2`** is a new bias-free `(16, 144)` parameter, initialized to zero.
- **Forward.** Let `h3 = tanh(first_wide2(x))` and `H3 = cat(h3, incoming@h3, outgoing@h3)`. The base output becomes `z0 + F.linear(H2, second_wide) + F.linear(H3, second_wide2)`, where `z0` and `H2` are E0048's. The three residual passes then run as before.
- **Optimizer.** All 19 of E0048's trainable tensors plus `first_wide2.weight`, `first_wide2.bias` and `second_wide2.weight`, 22 tensors in all (3,072 new values), go in the single Adam group.
- **Expected start.** At update 1, `second_wide2` receives a finite, nonzero gradient and `first_wide2`'s gradient is exactly zero. Through the shared clip, every parameter diverges from E0048 from update 1 onward. Log the pre-clip norm and clip coefficient at update 1 for the candidate, and for E0048 rebuilt in memory.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0050/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - E0048's runner, `run_experiment.py` (SHA-256 `4fcb3d238e885729ac0cf0d3aef96bc7b933f328c0e2b8d9c3e03653e672d139`), with its `launch.py`, `seal.py` and `verify_seal.py`.
  - E0047's runner for the start-identity and update-1 gates of a fresh widening block.
  - Drop E0048's prefix gate and its truncation arm. E0050 diverges from update 1.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** These are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |
  | `E0042/attempt-01/artifact-manifest.json` | `d170d026aa7be0179da0da0da722723c759d6bdd9dc7a64a8434cee436fec169` |
  | `E0044/attempt-01/artifact-manifest.json` | `34a4902067a48ab6aa35805037032ec615f5b8b8dffda0ee338fed1c8e8548f0` |
  | `E0047/attempt-01/artifact-manifest.json` | `7809b71cbc88d35360687e98a9c8586e2157af3724ae73b5da9e708ffd1aab77` |
  | `E0048/attempt-01/artifact-manifest.json` | `15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6` |

- **Control.** E0048 raw, with these locked `(look, cutoff, F1)` values:

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `ba0b929bb3e4ddcce091023e0dcb9114c39bf554243b9ab1aa4abee69935c6dd` | 1370 | 0.64 | 0.9214946776628494 |
  | 17 | `bf2633fccdc20ecbbbc2aae5d54390914c5bb5cc42b139445985aab03cef6f1b` | 1320 | 0.66 | 0.9181928876787424 |

- **Run setup.**
  - Deterministic CPU, with one thread per seed and the two seeds as parallel processes.
  - The same 64 development recipients in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Keep every file, log and cache inside `E0050/attempt-01/`, and run the write probe there.
   - Set every `experiment_id` label to E0050 before the first launch.
   - Scan the copied sources for stale E0048 labels and for assertions that assume 19 tensors or the prefix gate.
   - Save launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve every failed launch directory, smoke ones included, and list each with its repair in the sealed `deviations.json` and `repair-log.json`. Delete nothing.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`, and write `"non_evidential": true` into every smoke JSON.
3. **Preflight.**
   - **Start identity.**
     - The development encoder output, after all three passes, must equal E0048's at look 0 bitwise.
     - The raw and EMA NLL at look 0 must equal E0048's bitwise.
     - The global RNG state after construction must equal E0048's.
     - `first_wide` must equal E0048's generator draw, and `first_wide2` its own generator draw.
   - **Optimizer.** There is one Adam group of exactly 22 tensors.
   - **Update 1.**
     - The gradients behave as described under Construction.
     - Log the clip details.
     - The first 48 updates' batches and orientation, taken from the actual dual flags, equal E0048's.
   - **Inherited checks.**
     - frozen tensors;
     - perturb-and-restore on all 22 parameters;
     - replay of E0048 raw at its locked cutoffs within `1e-6`, with grids equal to the archive.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously: one Adam, 138,240 calls.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - **Post-fit checks.**
     - the full batch trace and orientation equal E0048's;
     - every pass covers all 6,144 rows once, with 360 presentations per orientation;
     - every parameter's Adam step count is 138,240, in one group, at a constant rate of 0.001 with zero weight decay;
     - the decoder is bitwise frozen.
   - **Descriptive outputs.** These are never used for selection:
     - free F1 at cutoff 0.55 every 12th look, for the raw and EMA states;
     - the norms of `second_wide`, `second_wide2`, `first_wide`, `first_wide2` and the third pass at every look.
   - Expect about 60–70 minutes in parallel. Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the earliest raw-NLL minimum over all 1,441 looks, and track the EMA minimum separately.
   - Calibrate cutoffs on 0.01–0.99, breaking ties toward the lowest.
   - Score E0048 raw at its locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, zero `second_wide2` and, separately, `second_wide`, then restore each exactly.
   - Create every output directory before writing, and save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary.** Candidate raw minus E0048 raw: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries.**
     - EMA minus E0048 raw;
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold diagnostics.** Run threshold-only split-half cross-fits (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed, for the primary and EMA contrasts.
   - **Curves and NLL.**
     - raw development NLL medians over looks 600–720 and 1,320–1,440, against E0048's;
     - the per-seed minima;
     - the F1-curve slope over looks 960–1,440;
     - the norm trajectories.
   - **Caps.** A five-hour wall limit, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.**
     - commands, paths, digests, runtime and bytes;
     - every gate;
     - all contrasts;
     - deviations;
     - the first unresolved failure, if any.

     Send the final report once and leave no background watchers.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from one to two.

E0050 closes batch 10 (E0046–E0050). The batch-10 review follows before the next experiment.
