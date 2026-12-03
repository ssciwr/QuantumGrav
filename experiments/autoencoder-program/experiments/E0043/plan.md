# E0043 linear learning-rate decay over the second half of E0038's budget

## Question and control

EMA beat raw selection in every run from E0036 to E0042. In E0042 that gap was resolved. The final raw states also sit above their own NLL minima. Both suggest that late-training noise limits the raw state. Does a linear rate decay over the second half of E0038's 34,560 updates improve free ordered cover-link F1? This is the batch-08 review's follow-up 3, at the budget that E0041 settled: further budget is saturating. The control is the sealed E0038 raw pair, trained at a constant rate.

**Single factor: the learning-rate schedule.** For 1-based update `u`:
- the rate is `0.001` for `u <= 17280`;
- the rate is `0.001 * (34560 - u) / 17279` for `17281 <= u <= 34560`.

The first tail rate is 0.001, and the final optimizer call uses rate zero. This is E0035's schedule form with the boundary at the half.

Everything else is E0038's:
- the 6,144-graph pool and its row order;
- the per-seed permutation stream;
- duals on even passes;
- 34,560 updates, with validation every 24 updates (1,441 looks);
- one continuous Adam with no weight decay, clip 10, the loss and EMA 0.99;
- the selection and scoring rules.

## Inputs and ownership

- **Checkout.** Use the ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Base `c8a39c5`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0043/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **References.**
  - E0038's runner, `run_experiment.py`, SHA-256 `ecd4419c6ea8e98d00b53675db252dc514fe2dd0418babbbc33842103be50ae8`. Use it with E0041's working `launch.py`, `seal.py` and `verify_seal.py`, which already handle E0038, and with E0041's F1-curve code.
  - E0035's runner, SHA-256 `ed5ea96ea8f1e51cc4e1bce4bdd81568fbb5744d9e6dacf1f6754505fc751b1e`, is the reference for setting the rate at the actual optimizer step and for the scalar schedule probe.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests,** on `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |

- **Control.** E0038 raw checkpoints and their locked `(look, cutoff, F1)`:

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8` | 1428 | 0.60 | 0.9002167508006096 |
  | 17 | `7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481` | 1383 | 0.55 | 0.9055872308090329 |

- **Fit setup.**
  - Seeds 7 and 17 start at their exact E0023 weights with fresh Adam moments.
  - Deterministic CPU, one thread per seed. The two seeds may run in parallel processes.
  - Use the same 64 development recipients, in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Run the probe inside the new `E0043/attempt-01/` only. Keep every file, log, scratch file and cache in the attempt.
   - Save launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve any failed launch and its repairs, and list them in the sealed `deviations.json`.
   - Before the first launch, set the `experiment_id` label everywhere to E0043, and assert it in the summary.
   - Keep a wall clock that is consistent with the stage durations.
2. **Preflight.**
   - **First 24 updates.** They must reproduce E0038: batches, sources, the raw state hash at update 24 (E0038 look 1), and raw/EMA NLL at looks 0–1.
   - **Schedule probe.** Run the actual schedule callback on a scalar Adam parameter for all 34,560 steps. Assert:
     - one group and zero weight decay;
     - rate 0.001 at steps 17,280 and 17,281;
     - a monotonically non-increasing tail;
     - an exact rate of zero at step 34,560;
     - an Adam step count of 34,560.
   - **Inherited checks.**
     - frozen tensors;
     - perturb-and-restore, comparing cached and uncached validation both while perturbed and at look zero;
     - replay of the E0038 raw states at their locked cutoffs, within `1e-6`, with grids equal to the archive.
   - Halt on any unresolved gate.
3. **Fit.**
   - Run each seed once, continuously, with one Adam and 34,560 calls.
   - **Prefix gate.** Before the tail, require equality with E0038's archive at every look through 720 (update 17,280): raw state hashes and raw/EMA development NLL. At look 720, record each initialized parameter's live Adam step count.
   - **Fit checks.**
     - The full batch trace and sources equal E0038's.
     - Log the exact pre-step rate sequence.
     - At the end, every parameter's Adam step count is 34,560, with one group and zero weight decay.
     - The decoder stays bitwise frozen.
   - **Descriptive F1 curve.** As in E0041, compute free F1 at E0038's locked cutoffs every 12th look (121 points) for raw and EMA. Never use it for selection.
   - Save the trajectories, the selected states and the timings before scoring.
   - Expect about 15 minutes in parallel.
   - Do not retry a failed fit without a coordinator decision.
4. **Select and score.**
   - Select the earliest raw-NLL minimum over all 1,441 looks, and track the EMA minimum separately.
   - Calibrate on 0.01–0.99, breaking ties toward the lowest cutoff. Score E0038 raw at its locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - Create every output directory before writing. Save all grids and per-graph rows.
5. **Analyse and seal.**
   - **Primary contrast.** Candidate raw minus E0038 raw. Use graph-paired seed means and 10,000 bootstrap resamples with `default_rng(20261202)`, and report the seed deltas.
   - **Secondary contrasts:**
     - EMA minus E0038 raw;
     - EMA minus own raw;
     - raw matched minus shuffled.
   - **Threshold-only diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed.
   - **NLL and F1 curve.** Raw development NLL medians over looks 600–720 and 1,320–1,440, beside E0038's, with the per-seed minima and a summary of the F1 curve.
   - **Caps.** Five-hour wall limit, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.**
     - commands, paths, digests, runtime and bytes;
     - every gate;
     - all contrasts;
     - deviations;
     - the first unresolved failure, if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from four to five.
