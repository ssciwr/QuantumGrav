# E0048 extend E0047's widened trajectory to 138,240 updates

## Question and control

Two levers each gave a positive but unqualified raw gain over E0044:
- E0046 doubled the budget to 138,240 updates: +0.002030 [−0.001562, 0.005476].
- E0047 widened the encoder hidden layer from 48 to 96 units: +0.003441 [−0.000066, 0.006987].

E0047's widened model reached lower development NLL at 69,120 updates than E0046 did at 138,240. Its seed-7 raw F1 curve was still rising, at +0.0025 per 10,000 updates over looks 960–1,440. In the analogous earlier pair, the third pass and the doubled budget together were promoted (E0044), although neither qualified alone.

Does continuing E0047's own trajectory from 69,120 to 138,240 updates improve free ordered cover-link F1 over E0044? The control is the sealed E0044 raw pair.

**Change against the control.** Two factors change together against E0044: the hidden width and the update budget. The contrasts against E0046 and E0047 are descriptive single-factor attributions.

**Kept from E0047:**
- the three-pass model with the widening: `first_wide` as `nn.Linear(15, 48)`, drawn from `torch.Generator` seeded `20261205 + seed`, and a zero bias-free `second_wide` (16 × 144) added to the bare encoder output before the three residual passes;
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- constant Adam at 0.001, no weight decay, clip 10, 19 tensors in one group;
- the loss, EMA 0.99, and the selection and scoring rules.

**Schedule.** 720 passes of 192 batches, 138,240 updates, validated every 96 updates for 1,441 looks (0–1,440). The first 69,120 updates must reproduce E0047 bit for bit.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0048/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - E0047's runner, `run_experiment.py` (SHA-256 `8559dcf8f2ef88f3e16c05bbb23dfcbec2237efd3a54f00315e30b149ed8c955`), for the widened model, with its `launch.py`, `seal.py` and `verify_seal.py`.
  - E0046's runner (SHA-256 `85ab5f44a8640a8a9345d21811f02782fb0c856328d382df818c2cd5b1610fe5`) for the 138,240-update schedule, the 96-update looks, the prefix gate at look 720 and the truncation arm.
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
  | `E0046/attempt-01/artifact-manifest.json` | `33b4fd4985b3bd6e8d1a9383efee81088fb18530bbc4b885bb01c29e3608dc82` |
  | `E0047/attempt-01/artifact-manifest.json` | `7809b71cbc88d35360687e98a9c8586e2157af3724ae73b5da9e708ffd1aab77` |

- **Control.** E0044 raw, with locked `(look, cutoff, F1)`:

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `7ab11eceed6b0b07d826b562903988259d5603243d79375b03e80456903d730d` | 1342 | 0.55 | 0.9089860245585442 |
  | 17 | `8a9465e814f18489b3158fbaaec45c0dca7a3c5a853718ecfbc15d66642515bc` | 1406 | 0.55 | 0.9124308479949832 |

- **Descriptive comparators**, at their sealed selections and cutoffs, never used for selection:

  | Run | Seed 7 raw (look, cutoff) | Seed 17 raw (look, cutoff) | Checkpoint SHA-256 (7 / 17) |
  | --- | --- | --- | --- |
  | E0046 | 1371, 0.53 | 1361, 0.49 | `2fecc3f5…` / `26bab025…` |
  | E0047 | 1379, 0.51 | 1431, 0.54 | `54362169…` / `99b1b65f…` |

  Verify the full digests against the sealed manifests.
- **Run setup.**
  - Deterministic CPU, one thread per seed, with the two seeds as parallel processes.
  - The same 64 development recipients in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Run the probe only inside the new `E0048/attempt-01/`, and keep every file, log, scratch file and cache there.
   - Set every `experiment_id` label to E0048 before the first launch. Scan the copied sources for stale E0046 and E0047 labels, and for assertions that assume 69,120 updates, 48-update looks or 180 presentations per orientation.
   - Save launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve every failed launch directory, including smoke launches, and list each with its repair in the sealed `deviations.json` and `repair-log.json`. Delete nothing.
2. **Smoke test.** Run the complete path at a tiny budget before the real fit. Put it in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON.
3. **Preflight.**
   - **Start identity.** The development encoder output and the raw and EMA NLL at look 0 equal E0047's. The widening's initial tensors equal E0047's generator draw.
   - **First updates.** The batches and orientation over the first 48 updates equal E0047's. The raw state hash at update 48 equals E0047's look 1.
   - **Inherited checks.**
     - frozen tensors;
     - perturb-and-restore on all 19 parameters;
     - replay of E0044 raw at its locked cutoffs within `1e-6`, with grids equal to the archive;
     - replay of the E0046 and E0047 raw comparators at their sealed cutoffs, with grids equal to their archives.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously: one Adam, 138,240 calls.
   - Write every fit output to disk before any post-fit assertion, under launch-specific paths.
   - **Prefix gate at look 720 (update 69,120).** Log each sub-check separately, then assert it:
     - the batch trace equals E0047's;
     - the orientation, taken from the actual dual flags, equals E0047's;
     - the raw state hash and the raw and EMA NLL at candidate looks 0–720 equal E0047's at looks 0, 2, …, 1,440;
     - all 19 Adam step counts are 69,120.
   - **Post-fit checks.**
     - every pass covers all 6,144 rows once, with 360 presentations per orientation;
     - every parameter's Adam step count is 138,240, in one group with zero weight decay and constant rate 0.001;
     - the decoder is bitwise frozen.
   - **Descriptive outputs**, never used for selection:
     - free F1 at E0044's locked cutoff of 0.55 every 12th look, for the raw and EMA states;
     - the norms of `second_wide`, `first_wide` and the third pass at every look.
   - Expect about 55–60 minutes in parallel. Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Use the earliest raw-NLL minimum over all 1,441 looks, and track the EMA minimum separately.
   - Calibrate cutoffs on 0.01–0.99, breaking ties toward the lowest.
   - Score E0044 raw at its locked cutoffs, and the E0046 and E0047 raw comparators at their sealed cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Truncation arm (descriptive).** Take the earliest raw-NLL minimum within looks 0–720 and calibrate it by the same rule. Those looks are E0047's even looks only, and E0047's sealed selections (looks 1,379 and 1,431) are odd, so the arm cannot reproduce them. Instead, check that the selected look is the earliest raw-NLL minimum over E0047's even looks (candidate looks 648 for seed 7 and 706 for seed 17), and that its raw NLL and state hash equal E0047's at that look.
   - **Ablation (descriptive).** Zero `second_wide` at each selected state and restore it exactly.
   - Create every output directory before writing. Save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary.** Candidate raw minus E0044 raw: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries.**
     - EMA minus E0044 raw;
     - EMA minus own raw;
     - raw matched minus shuffled;
     - candidate raw minus E0046 raw (the width effect at 138,240 updates);
     - candidate raw minus E0047 raw (the budget effect with the widening);
     - the 2×2 interaction (E0048 − E0047 − E0046 + E0044).
   - **Threshold diagnostics.** Threshold-only split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed, for the primary and EMA contrasts.
   - **Curves and NLL.**
     - raw development NLL medians over looks 600–720 and 1,320–1,440, and the per-seed minima;
     - the F1-curve slope over looks 960–1,440 per 10,000 updates;
     - the norm trajectories.
   - **Caps.** A five-hour wall limit, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.** Send the final report once, and leave no background watchers. Include:
     - commands, paths, digests, runtime and bytes;
     - every gate;
     - all contrasts;
     - deviations;
     - the first unresolved failure, if any.

## Amendment before launch

The first worker stopped before writing any source or launching anything: the original truncation-arm text required reproducing E0047's selection, which the 96-update look grid cannot reach. The coordinator replaced that requirement with the even-look check above before any launch.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from three to four. E0048 is the third record of batch 10 (E0046–E0050).
