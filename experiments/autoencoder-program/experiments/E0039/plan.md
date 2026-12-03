# E0039 4× training pool at matched per-graph exposure

## Question and control

E0038 doubled the pool to 6,144 graphs and kept E0033's per-graph exposure: 90 presentations in each orientation. That gained +0.0080324 over E0033. Does doubling again to 12,288 graphs, at the same per-graph exposure, give a further gain?

**Control.** The sealed E0038 raw pair.

**Pool.** Rows 0–6143 are E0038's pool in exact row order. Rows 6144–12287 are 6,144 new graphs in sample order.

**Schedule.**
- Each pass is a fresh per-seed `randperm(12288)` drawn from the same per-seed order generator.
- A pass is 384 batches of 32, and there are 180 passes, so 69,120 updates.
- Duals go on even passes, giving each graph 90 presentations per orientation.
- Validate every 48 updates, for 1,441 looks (0–1,440): the same number of selection looks as the control.

Everything else is E0038's: optimizer (constant Adam 0.001, no weight decay), clip, loss, EMA 0.99, selection and scoring. As in E0038, pool size and update budget change together.

## Inputs and ownership

- **Checkout.** Use the ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Base `9d26f8c`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0039/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **References.**
  - E0037's data stage: `generate.jl` (SHA-256 `d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3`, to be copied byte-identically), `check_data.py` and `pipeline.sh`.
  - E0038's runner (`run_experiment.py`, SHA-256 `ecd4419c6ea8e98d00b53675db252dc514fe2dd0418babbbc33842103be50ae8`), with its `launch.py`, `seal.py` and `verify_seal.py`.
  - Keep historical sources and archives read-only.
- **Locked manifests** on `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest.

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |

- **Control.** E0038's raw checkpoint hashes, with their locked `(look, cutoff, F1)`:

  | Seed | SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8` | 1428 | 0.60 | 0.9002167508006096 |
  | 17 | `7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481` | 1383 | 0.55 | 0.9055872308090329 |

- **Fit setup.**
  - Seeds 7 and 17 start at their exact E0023 weights with fresh Adam moments.
  - Deterministic CPU, one thread per seed. The two seeds run in parallel processes.
  - Use the same 64 development recipients in exact order.
  - Keep the historical test payloads and metrics unread.

## New data

- **Draw.** 6,144 graphs of 64 atoms, base seed 105760. Sample k uses `Xoshiro(105760 + k)`, so the seeds are 105761–111904. They are disjoint from pilot, train-extra-01 (100001–102688), train-extra-02 (102689–105760), and the confirmation range starting at 1,000,000.
- **Generator.** Use the user's local CausalSets.jl at `~/.codex/worktrees/sparse-links-causets/CausalSets.jl`. It must be clean at commit 67c21ae; record `rev-parse` and `status`.
- **Julia.** Julia 1.13.4 with `--startup-file=no` and at most 6 threads. The depot, environment and TMPDIR go at `/Users/fabianwagner/.cache/quantumgrav-e0039-julia/`. Copy the provenance into `julia_env_record/` in the attempt. No symlinks, no `rm -rf`.
- **Output.** Write only to `data/train-extra-03/` on the external volume. Seal it separately and read it back.
- **Data checks.** E0037's checks 1–5, extended to the new pool. Stop on any failure.
  1. Thread invariance on the first 64 samples.
  2. Validity: 6,144 graphs of 64 atoms.
  3. Disjointness: no fingerprint collides with a new graph, any of the 6,144 E0038 pool graphs or their duals, any development graph, or any new dual. Report self-duals.
  4. KS tests against the pilot training graphs. Stop if any p is below 0.001.
  5. Seed range, descriptive.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a distinct device and at least 500 MiB free. Run the probe inside the new attempt only.
   - Use a new `E0039/attempt-01/` for every run file, log, scratch file and cache, except the Julia build cache.
   - Save the launch snapshots, dependency hashes, plan identifiers, environment and command lines. Preserve any failed launch.
   - Keep a wall clock that agrees with the stage durations.
2. **Generation and data checks.** Seal `data/train-extra-03/`.
3. **Preflight.**
   - **Pool-size equivalence with E0038.** Restrict the pool to E0038's 6,144 rows and run 24 updates per seed. The run must equal E0038's archived trace, raw state hashes, and raw/EMA NLL at looks 0 and 1. E0038 validates every 24 updates.
   - **Full pool, first 24 updates.** Each pass is a permutation of 0–12287. The new rows load as their generated covers. Every dual equals the flipped, transposed original.
   - **Inherited checks.**
     - Frozen tensors.
     - Perturb-and-restore, with cached and uncached validation compared both while perturbed and at look zero.
     - Replay of E0038's raw states at their locked cutoffs, within `1e-6` mean F1, with grids equal to the archive.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously: one Adam, 69,120 calls.
   - Assert that every pass covers all 12,288 rows once, and that each graph gets 90 presentations per orientation.
   - At the end, assert that the actual Adam step count is 69,120 for every parameter. Assert one group, zero weight decay, a constant rate of 0.001, and a bitwise frozen decoder.
   - Save the trajectories, selected states and timings before scoring.
   - The parallel fits are expected to take about 30–45 minutes.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Use the earliest raw-NLL minimum over all 1,441 looks. Track the EMA minimum separately.
   - Calibrate on 0.01–0.99 and break ties toward the lowest cutoff.
   - Score E0038 raw at its locked cutoffs.
   - Run the callback equivalence, free target substitution, cyclic-shuffle and cover-validity checks.
   - Create every output directory before writing. Save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary contrast.** Candidate raw minus E0038 raw. Average the seed differences within each graph, then bootstrap 10,000 times with `default_rng(20261202)`. Report the seed deltas.
   - **Secondaries.**
     - EMA minus E0038 raw.
     - EMA minus own raw.
     - Raw matched minus shuffled.
   - **Threshold-only diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed.
   - **NLL medians.** Raw development NLL medians over looks 600–720 and 1,320–1,440, beside E0038's.
   - **Caps.** Five hours wall time, generation included. A run-stage deadline of 4 h 50 min. 500 MiB for the attempt; the data does not count.
   - **Seal.** Write the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.**
     - Commands, paths and digests (data and attempt manifests), runtime and bytes.
     - Data-check statistics and every gate.
     - All contrasts.
     - Deviations, and the first unresolved failure if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from zero to one. Any future C0002 cohort must also be checked for overlap with train-extra-03 and its duals.
