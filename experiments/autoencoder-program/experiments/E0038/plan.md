# E0038 doubled pool with matched per-graph exposure

## Question and control

E0037 doubled the training pool to 6,144 graphs but kept 17,280 updates. That halved the per-graph exposure to 45 presentations in each orientation. Development NLL improved in both seeds, but F1 did not. The selected looks stayed late (1,353–1,438 of 1,440).

E0038 asks whether the doubled pool helps once each graph again gets E0033's 90 presentations per orientation.
- **Budget.** 180 passes of 192 batches, or 34,560 updates, which is twice E0033's.
- **Factors.** The update budget and the pool change together. E0033's 3,072-pool budget series was already flat beyond its horizon, and the ledger plans no further budget-only extensions on that pool. This record therefore tests the joint recipe "6,144 graphs at 90/90 exposure", not budget alone.
- **Control.** The primary control is the sealed E0033 raw pair. E0037 raw is a descriptive secondary comparator.

**Selection cadence.** Validate every 24 updates, giving 1,441 looks (0–1,440), the same number of selection looks as the control. Everything else is E0037's:
- pool rows and order;
- per-seed permutation stream;
- duals on even passes;
- optimizer (constant Adam 0.001, no weight decay), clip, loss, EMA 0.99;
- the selection and scoring rules.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Base `821cee9`. Record the launch commit and this plan's SHA-256. Do not create a worktree or switch branches.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0038/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference.** The E0037 runner `run_experiment.py`, SHA-256 `b0fcd43d55f3f7b2c98bdc96c98363d94d8ec428f0daa4a32405db0e62e4ab6a`, together with its `launch.py`, `seal.py` and `verify_seal.py`. Change only the number of passes, the validation interval and the comparator set. Generate no data.
- **Locked manifests** on `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0037/attempt-01/artifact-manifest.json` | `a3b96e7bce8ec974f5e39f4904d11f7d79994e883f7131b3c71ed307b980cbcd` |

- **Control values.**
  - E0033 raw checkpoints and their locked `(look, cutoff, F1)`:

    | Seed | SHA-256 | Look | Cutoff | F1 |
    | --- | --- | ---: | ---: | ---: |
    | 7 | `a5907a2f59541461b86f3252ca1383f9a81cd8f365f4cb17fb6164429b1c800b` | 1425 | 0.60 | 0.8941283617168665 |
    | 17 | `ad76361a56d6951d404f4d9cd24cd8e49149bb6aeceee130fbff6bb5f98ff2d0` | 1434 | 0.56 | 0.8956108475103974 |

  - E0037 raw values are taken from its sealed per-graph rows. Its selections were look 1394 at cutoff 0.54 (seed 7) and look 1353 at cutoff 0.60 (seed 17).
- **Fit setup.**
  - Seeds 7 and 17 start at their exact E0023 weights with fresh Adam moments.
  - Deterministic CPU, one thread per seed. The seeds run in parallel processes.
  - Use the same 64 development recipients in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free. Run a create/write/fsync/read-back/remove probe inside the new attempt directory only.
   - Use a new `E0038/attempt-01/` for every file, log, scratch file and cache. Run `.venv/bin/python -B` with TMPDIR inside the attempt.
   - Before each launch, save snapshots of the executed sources, dependency hashes, plan identifiers, environment and command lines. Preserve the bytes and logs of any failed launch.
   - Record a wall clock that starts at the first launch and is updated at every stage end. Its elapsed time must be consistent with the stage durations.
2. **Preflight.**
   - **Prefix equivalence with E0037.** The first 17,280 updates of E0038 must use exactly E0037's batches, because the permutation stream is the same. Assert that the first 24 updates reproduce E0037's archived trace, and that the raw/EMA NLL at looks 0–1 equals E0037's at its looks 0 and 2. Both runs validate at updates 0 and 24.
   - **Inherited checks.**
     - Frozen tensors.
     - Perturb-and-restore validation, with cached versus uncached vectors compared both while perturbed and at look zero.
     - Replay of the E0033 raw states at their locked cutoffs, within `1e-6`, with grids equal to the archive.
     - Replay of the E0037 raw per-graph rows.
   - Halt on any unresolved gate.
3. **Fit.**
   - Run each seed once, continuously: one Adam per seed, 34,560 calls.
   - Assert that the batch-index trace over updates 1–17,280 equals E0037's archived trace exactly.
   - Assert that every pass covers all 6,144 rows once, and that each graph gets exactly 90 presentations per orientation.
   - At the end, assert that the actual Adam step count is 34,560 on every initialized parameter. Assert one group, zero weight decay and a constant rate of 0.001.
   - Assert bitwise frozen decoder tensors. Save both trajectories, the selected states and timings before scoring.
   - The two parallel fits are expected to take about 13–20 minutes.
   - Do not retry a failed fit without a coordinator decision.
4. **Select and score.**
   - Select the earliest minimum raw development NLL over all 1,441 looks. Track the EMA minimum separately.
   - Calibrate on 0.01–0.99 and break ties toward the lowest cutoff.
   - Score E0033 at its locked cutoffs.
   - Run the callback equivalence, free target substitution, cyclic-shuffle and cover-validity checks. Save all grids and per-graph rows.
5. **Analyse and seal.**
   - **Primary.** Candidate raw minus E0033 raw. Graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries:**
     - EMA minus E0033 raw;
     - EMA minus own raw;
     - candidate raw minus E0037 raw (descriptive);
     - raw matched minus shuffled.
   - **Threshold-only diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed.
   - **NLL medians.** Raw development NLL medians over the last 120 looks (1,320–1,440) and over looks 600–720, beside E0033's and E0037's. Note that E0038's looks are 24 updates apart.
   - **Caps.** Five-hour wall limit, a 4 h 50 min run-stage deadline, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.** Commands, paths, digests, runtime and bytes, every gate, all contrasts, deviations, and the first unresolved failure if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from four to five.
