# E0054 the 12,288-graph pool on E0051's recipe at a fixed budget

## Question and control

E0050's second local block lowered training loss while late development NLL did not improve, which looked like a widening gap between training and development. E0051 and E0052 then lowered training loss and development NLL together. On the narrow model, doubling the pool at a fixed budget was neutral to slightly negative: E0039 against E0041 was about −0.001.

Does doubling the training pool from 6,144 to 12,288 graphs, at a fixed budget of 138,240 updates, improve free ordered cover-link F1 for the current model? This is E0054 of [the batch-11 proposal](../../proposals/batch-11-12.md), the batch-10 review's follow-up 1, re-based on E0051.

**Control.** E0051's EMA states.

**The single factor.** The pool becomes pilot 384 plus train-extra-01, -02 and -03, which is 12,288 graphs, in the row order E0039 used. Everything else is E0051's recipe:
- the three-pass model, the first widening block and the global causal-order block;
- duals on even passes;
- constant Adam at 0.001, no weight decay, clip 10;
- 138,240 updates, validated every 96 updates for 1,441 looks;
- the loss, EMA 0.99, and the scoring rules.

**Batch stream.** This is E0039's stream for this pool, extended:
- each pass is a fresh per-seed `randperm(12288)` from the same per-seed order generator;
- a pass is 384 batches of 32, giving 360 passes and 138,240 updates;
- duals go on even passes, so each graph gets 180 presentations, 90 per orientation.

E0051 gave each graph 360 presentations, 180 per orientation. The design keeps total updates fixed and halves the presentations per graph.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks. Its cutoff is calibrated on 0.01–0.99, with ties going to the lowest.

**Control.** E0051 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `decfb8277b096028c3d624b6ac267181a38b3da255eb773cbbbb30147ca50533` | 1419 | 0.66 | 0.9325244 |
| 17 | `725a1ae8bc9b24fd0cd3a8d64fa4f300d1a8b602ff35978451021324bc894714` | 1417 | 0.59 | 0.9300437 |

The mean is 0.9312840.

**Registered secondary.** E0054 raw minus E0051 raw, at E0051's locked raw values:
- seed 7 at look 1426 and cutoff 0.64 (`27cad0df…`);
- seed 17 at look 1288 and cutoff 0.48 (`6fa4ea3d…`).

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.**
  - The worker owns new source under `experiments/autoencoder-program/experiments/E0054/`.
  - The coordinator owns Git and the ledger.
  - Never stage, move or delete `analysis/`.
- **Reference code.**
  - Build the runner from E0053's `run_experiment.py` (SHA-256 `14dac84648de1e6cb77e83fd15d32fd0dda397e2847aefbd78042295b2e2e8e4`), with its `launch.py`, `seal.py` and `verify_seal.py`. It already has E0051's architecture, the E0051 control, and the diagnostics. Set its rate back to 0.001, matching E0051.
  - Take the 12,288-row pool loading and its stream from E0039's `run_experiment.py` (SHA-256 `66f95a0b330955e66c39b87b05ac4b190d1f1c18c0dca18855eb752bff2699a0`).
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** Verify each of these against its recorded digest, together with every manifest E0053's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |
  | `E0039/attempt-01/artifact-manifest.json` | `15176a67cc3030c36963c101546ec2ee94a6b7330eedea32ee84063d1fa111db` |
  | `E0051/attempt-01/artifact-manifest.json` | `abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab` |

- **Run setup.**
  - Deterministic CPU, with one thread per seed and the two seeds run as parallel processes.
  - The same 64 development recipients, in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a device distinct from the checkout's, at least 500 MiB free, and the write probe inside `E0054/attempt-01/`.
   - Set every `experiment_id` label to E0054 before the first launch.
   - Scan the copied sources for:
     - stale E0053 labels;
     - the 0.002 rate;
     - 6,144-row pool constants in the training path;
     - stale controls.
   - Save launch snapshots, hashes, environment and command lines.
   - Preserve every failed launch directory, smoke ones included. Never edit archived files in place; use sidecar files.
   - If this plan is inconsistent or impossible as written, stop before launch and report to the coordinator. For example, stop if E0039's archived stream cannot be matched.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON when it is written, or as a sidecar.
3. **Preflight.**
   - **Data.**
     - Every train-extra-03 file matches its manifest.
     - The new rows load as their generated covers.
     - Every dual equals the original, flipped and transposed.
     - The closure and input gates hold on all 12,288 graphs and their duals.
   - **Pool-restriction equivalence with E0051.** Restrict the pool to E0051's 6,144 rows with E0051's stream, and run 48 updates per seed. The run must equal E0051 bitwise:
     - the batches and orientation;
     - the raw state after update 48;
     - look-0 raw and EMA NLL.
   - **Stream.** The batch and orientation stream of the full pool must equal E0039's archived trace for the same seed. Check this over the first 48 updates. If E0039 archived its whole trace, also check it over all of E0039's 69,120 updates, which are the first 180 passes.
   - **Start identity against E0051, all bitwise:**
     - the model state after construction;
     - the encoder output;
     - look-0 raw and EMA NLL;
     - the global RNG state.
   - **Optimizer.** One Adam group of exactly 22 tensors at 0.001, with zero weight decay.
   - **Inherited checks.**
     - The frozen tensors.
     - Perturb-and-restore on all 22 parameters.
     - Replay of E0051 raw and EMA at their locked cutoffs within `1e-6`, with grids equal to the archive.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 138,240 Adam calls.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - **Post-fit checks.**
     - The batch trace has 360 passes.
     - Every pass covers all 12,288 rows once.
     - Each graph got 90 presentations per orientation.
     - Every parameter took 138,240 Adam steps at a constant 0.001 with zero weight decay.
     - The decoder stayed bitwise frozen.
   - **Descriptive outputs**, never used for selection:
     - free F1 at E0051's EMA cutoffs (0.66 and 0.59) every 12th look, for the raw and EMA states;
     - mean training loss and development NLL per look;
     - the norms of `second_glob`, `first_glob`, `second_wide` and the third pass at every look.
   - Expect about 60–70 minutes.
   - Stay alive until the fit finishes and complete scoring and sealing yourself. Wait with a blocking foreground loop, not a short-lived monitor.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the EMA state at its earliest EMA-NLL minimum; this is the primary. Select the raw state at its earliest raw-NLL minimum; this is the secondary.
   - Calibrate both on 0.01–0.99, with ties going to the lowest.
   - Score E0051 EMA and raw at their locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Diagnostics** (descriptive, E0051's definitions). On the selected E0054 EMA states:
     - the true-prefix against free-rollout gap;
     - the error taxonomy with margins.
   - Create every output directory before writing.
   - Save all grids as graphs × cutoffs (64 × 99), and all per-graph rows.
6. **Analyse and seal.**
   - **Primary.** E0054 EMA minus E0051 EMA:
     - graph-paired seed means;
     - 10,000 bootstrap resamples with `default_rng(20261202)`;
     - the seed deltas.
   - **Secondaries.**
     - Raw minus E0051 raw (registered).
     - EMA minus own raw.
     - Raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out on the threshold only, with checkpoints fixed, for the primary and the raw secondary.
   - **Curves and NLL.**
     - Raw and EMA development NLL medians over looks 600–720 and 1,320–1,440, against E0051's.
     - Training-loss medians over the same blocks. These are the train–development gap that motivates this record.
     - Per-seed minima and their looks.
     - F1-curve slopes over looks 960–1,440.
     - Norm trajectories.
   - **Caps.** Five hours, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.**
     - Keep the sealer's stdout outside the manifested set.
     - Have the sealer check that every launch directory named in `repair-log.json` exists.
     - Include `base_commit` and `launch_commit` in the manifest.
     - List the checkpoint SHA-256s in the report.
     - Seal, then read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations, and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favor the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero. Any other valid completion raises it from two to three.

E0055's combination rule, registered in the batch-11 proposal, uses this record's primary contrast. Any future C0002 cohort must be checked for overlap with train-extra-03 and its duals.
