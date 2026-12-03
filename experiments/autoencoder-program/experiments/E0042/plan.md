# E0042 third zero-initialized neighbor-residual pass on E0038's recipe

## Question and control

Gains from budget and data are flattening. E0041's F1 curve peaks at about 50,000–60,000 updates. Does one more encoder message pass, the capacity step that gave earlier promotions, improve free ordered cover-link F1 on E0038's recipe? This is the batch-08 review's follow-up 2. The control is the sealed E0038 raw pair.

**The single factor.** A third neighbor-residual pass, installed after the two existing ones in exactly the way `install_second_neighbor_residual` is defined in `experiments/E0019/run_experiment.py`:
- It registers the new parameter `model.second.neighbor_residual_third`, a zero tensor of shape (16, 32) (512 parameters).
- It wraps `encode` so that the output is `z + F.linear(cat(incoming @ z, outgoing @ z), neighbor_residual_third)`, where `z` is the output of the two-pass encoder.

Because the new matrix starts at zero, the starting function is exactly E0023's.

The new parameter joins the single Adam group. Everything else is E0038's:
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- 34,560 updates, with validation every 24 updates (1,441 looks);
- constant Adam at 0.001, no weight decay, clip 10, the loss and EMA 0.99;
- the selection and scoring rules.

## Inputs and ownership

- **Checkout.** Use the ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Base `fb768ff`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0042/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **References.**
  - The direct reference is E0038's runner, `run_experiment.py` (SHA-256 `ecd4419c6ea8e98d00b53675db252dc514fe2dd0418babbbc33842103be50ae8`), with its `launch.py`, `seal.py` and `verify_seal.py`.
  - E0041's sources are a recent working variant.
  - The installer pattern is in `experiments/E0019/run_experiment.py`.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** On `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`, verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |

- **Control: E0038 raw, with locked `(look, cutoff, F1)`.**

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8` | 1428 | 0.60 | 0.9002167508006096 |
  | 17 | `7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481` | 1383 | 0.55 | 0.9055872308090329 |

- **Run conditions.**
  - Seeds 7 and 17 start at their exact E0023 weights, plus the zero third pass, with fresh Adam moments.
  - Deterministic CPU with one thread per seed. The two seeds run in parallel processes.
  - Use the same 64 development recipients in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Run the probe inside the new `E0042/attempt-01/` only. Keep every file, log, scratch file and cache in the attempt.
   - Save the launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve any failed launch and its repairs, and list them in the sealed `deviations.json`.
   - Keep a wall clock that is consistent with the stage durations.
2. **Preflight.**
   - **Function identity at start.** With the third pass installed at zero, the look-0 raw and EMA validation vectors and NLL must equal E0038's look 0 exactly. The encoder output on the development graphs must be bitwise equal to the two-pass encoder's.
   - **Parameter set.**
     - The optimizer holds exactly one group.
     - That group contains every E0038 trainable parameter plus `neighbor_residual_third`.
     - The new parameter's shape is (16, 32), and it is all zeros at start.
     - Its gradient on the first batch is finite and nonzero.
   - **First 24 updates.**
     - The batch trace and sources equal E0038's.
     - The raw state hash differs from E0038's by update 24.
     - Report the norm of `neighbor_residual_third` at update 24.
   - **Perturb-and-restore.** Run it on the new parameter as well as the existing ones, comparing cached and uncached validation while perturbed and at look zero.
   - **Frozen tensors.** Check them.
   - **Replay.** Replay the E0038 raw states at their locked cutoffs, within `1e-6` mean F1, with grids equal to the archive.
   - Halt on any unresolved gate.
3. **Fit.**
   - Run each seed once, continuously: one Adam, 34,560 calls.
   - **Trace.** Assert that the full batch trace and sources equal E0038's archived trace.
   - **Coverage.** Every pass covers all 6,144 rows once, with 90 presentations per orientation.
   - **Optimizer at the end.** Assert:
     - the Adam step count is 34,560 on every parameter, including the new one;
     - one group, zero weight decay, constant rate 0.001;
     - the decoder is bitwise frozen.
   - **Descriptive F1 curve.** As in E0041, compute free F1 at E0038's locked cutoffs every 12th look (121 points) for the raw and EMA states. Never use it for selection.
   - **Norm trajectory.** Save the norm of `neighbor_residual_third` at every look.
   - Save the trajectories, the selected states and the timings before scoring.
   - Expected duration: about 15 minutes in parallel.
   - Do not retry a failed fit without a coordinator decision.
4. **Select and score.**
   - Select the earliest raw-NLL minimum over all 1,441 looks, and track the EMA minimum separately.
   - Calibrate on 0.01–0.99, breaking ties toward the lowest cutoff.
   - Score E0038 raw at its locked cutoffs.
   - Run the callback-equivalence, free-target-substitution, cyclic-shuffle and cover-validity checks.
   - **Ablation at the selected states (descriptive).** Zero `neighbor_residual_third` and rescore at the selected cutoff. Report the F1 change, then restore the parameter and verify the restore.
   - Create every output directory before writing. Save all grids and per-graph rows.
5. **Analyse and seal.**
   - **Primary.** Candidate raw minus E0038 raw. Use graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries.**
     - EMA minus E0038 raw;
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold diagnostics.** Threshold-only split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed.
   - **NLL and F1 curve.** Raw development NLL medians over looks 600–720 and 1,320–1,440, beside E0038's at the same looks, plus the per-seed minima. Also summarize the F1 curve.
   - **Caps.** A wall limit of five hours, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.**
     - Commands, paths, digests, runtime and bytes.
     - Every gate.
     - All contrasts.
     - The ablation and the norm trajectory summary.
     - Any deviations, and the first unresolved failure if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from three to four.
