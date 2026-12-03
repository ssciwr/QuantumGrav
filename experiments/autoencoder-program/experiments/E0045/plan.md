# E0045 fourth zero-initialized neighbor-residual pass on E0044's recipe

## Question and control

E0044 showed that extra encoder capacity raises the F1 plateau. With the third pass, doubling the budget to 69,120 updates gained +0.005820. Without it, the same doubling gained +0.002266 (E0041). Does a fourth pass, added the same way, improve free ordered cover-link F1 on E0044's recipe? The control is the sealed E0044 raw pair. This record closes batch 09.

**Single factor: a fourth neighbor-residual pass.** It is installed after the three existing passes, exactly as `install_second_neighbor_residual` in `experiments/E0019/run_experiment.py` and E0042's third pass are installed:

- The new parameter `model.second.neighbor_residual_fourth` is a zero (16, 32) tensor.
- `encode` returns `z + F.linear(cat(incoming @ z, outgoing @ z), neighbor_residual_fourth)`, where `z` is the three-pass encoder output.

Because the new pass starts at zero, the starting function is exactly E0023's. The new parameter joins the single Adam group. Everything else is E0044's:

- the 6,144-graph pool, its row order and the per-seed permutation stream;
- duals on even passes;
- 69,120 updates (360 passes of 192), validated every 48 updates for 1,441 looks;
- constant Adam 0.001 with no weight decay, clip 10, the loss, EMA 0.99, and the selection and scoring rules.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`, base `197d2c6`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0045/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference.** E0044's runner `run_experiment.py` (SHA-256 `82301f2e81b47a4b51451a84e68a037927ba7dc2cb44cbdbd07abeb471d46d56`) is the direct reference, with its `launch.py`, `seal.py` and `verify_seal.py` and its smoke-test pattern. Generate no data. Keep historical sources and archives read-only.
- **Locked manifests** on `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest.

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |
  | `E0042/attempt-01/artifact-manifest.json` | `d170d026aa7be0179da0da0da722723c759d6bdd9dc7a64a8434cee436fec169` |
  | `E0044/attempt-01/artifact-manifest.json` | `34a4902067a48ab6aa35805037032ec615f5b8b8dffda0ee338fed1c8e8548f0` |

- **Control: E0044 raw,** with locked `(look, cutoff, F1)`:

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `7ab11eceed6b0b07d826b562903988259d5603243d79375b03e80456903d730d` | 1342 | 0.55 | 0.9089860245585442 |
  | 17 | `8a9465e814f18489b3158fbaaec45c0dca7a3c5a853718ecfbc15d66642515bc` | 1406 | 0.55 | 0.9124308479949832 |

- **Run setup.**
  - Seeds 7 and 17 start at their exact E0023 weights, with zero third and fourth passes and fresh Adam moments.
  - Deterministic CPU, one thread per seed. The seeds run as parallel processes.
  - Use the same 64 development recipients in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free. Run the probe inside the new `E0045/attempt-01/` only.
   - Keep every file, log, scratch file and cache in the attempt.
   - Set every `experiment_id` label to E0045 before the first launch.
   - Save the launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve any failed launch, and list it and its repair in the sealed `deviations.json` and `repair-log.json`.
   - Keep a wall clock that is consistent with the stage durations.
2. **Smoke test.** Run the complete path at a tiny budget before the real fit, as in E0044. It goes in `smoke-test/` and is non-evidential.
3. **Preflight.**
   - **Start identity.** Look-0 raw and EMA NLL equal E0044's exactly. The encoder output is bitwise equal to the three-pass encoder's.
   - **Parameter set.** One Adam group holds every E0044 parameter plus the zero (16, 32) fourth pass. The fourth pass's first gradient is finite and nonzero.
   - **First 24 updates.** Batches and sources equal E0044's. The raw state hash differs from E0044's by update 24. Report the fourth-pass norm at update 24.
   - **Inherited checks.**
     - frozen tensors;
     - perturb-and-restore on all parameters, including the new one, comparing cached against uncached validation both while perturbed and at look zero;
     - replay of E0044 raw at its locked cutoffs within `1e-6`, with grids equal to the archive.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously: one Adam, 69,120 calls.
   - Write every fit output to disk before any post-fit assertion.
   - **Post-fit assertions.**
     - The full batch trace and the per-pass orientation (from the actual dual flags) equal E0044's.
     - Every pass covers all 6,144 rows once, with 180 presentations per orientation.
     - Every parameter's Adam step count is 69,120, including the new one. There is one group, zero weight decay and a constant rate of 0.001.
     - The decoder is bitwise frozen.
   - **Descriptive outputs, never used for selection.** Save the free-F1 curve at E0044's locked cutoffs every 12th look (121 points) for raw and EMA, and the third- and fourth-pass norms at every look.
   - Expect the fits to take about 30–35 minutes.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Use the earliest raw-NLL minimum over all 1,441 looks. Track the EMA minimum separately.
   - Calibrate on cutoffs 0.01–0.99, breaking ties toward the lowest.
   - Score E0044 raw at its locked cutoffs.
   - Run the callback-equivalence, free-target-substitution, cyclic-shuffle and cover-validity checks.
   - Create every output directory before writing. Save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary contrast.** Candidate raw minus E0044 raw. Use graph-paired seed means and 10,000 bootstrap resamples with `default_rng(20261202)`, and report the seed deltas.
   - **Secondaries.**
     - EMA minus E0044 raw;
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold diagnostics.** Threshold-only split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed, for the primary and EMA contrasts.
   - **NLL and curves.** Raw development NLL medians over looks 600–720 and 1,320–1,440, beside E0044's at the same looks, plus the per-seed minima. Summarize the F1 curve and the norm trajectories.
   - **Caps.** A wall limit of five hours, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.** Commands, paths, digests, runtime and bytes; every gate; all contrasts; deviations; and the first unresolved failure, if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from zero to one. E0045 closes batch 09 (E0041–E0045). The independent batch-09 review follows before E0046.
