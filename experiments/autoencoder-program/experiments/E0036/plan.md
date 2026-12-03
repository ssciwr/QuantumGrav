# E0036 interleaved original/dual presentation at a fixed update budget

## Question and control

E0033 presents the whole pool as originals on odd passes and as order duals on even passes. Each orientation block lasts 96 updates. Does mixing the two orientations inside every batch improve free ordered cover-link F1? This is batch-07 proposal 1. The control is the sealed E0033 raw pair.

**Assignment.** Fix a balanced assignment of the 3,072 pool rows: `A = sorted(numpy.random.default_rng(20261206).permutation(3072)[:1536])`. It is the same for both seeds.

**Schedule.** On passes where E0033 presents duals (even `pass_idx`, 1-based), rows in `A` are presented as duals and the complement as originals. On every other pass the roles reverse. Each graph therefore gets exactly 90 presentations in each orientation, the same as in E0033. Within a batch, take each row from the tensors (training targets, caches, negatives) of its assigned orientation. Keep the batch's index order, and compute the loss exactly as E0033 does for a single-orientation batch. The orientation assignment is the only factor. The batch-index trace, per-seed permutation stream, update budget, optimizer, rate, clip, loss, EMA and selection cadence are unchanged.

## Inputs and ownership

- **Checkout.** Run from the ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Base `c9e9ec13f536bed88736f9bdef1400c4bd87535a`. Do not create a worktree or switch branches.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0036/`. The coordinator owns Git and the ledger. Never stage, move or delete the untracked `analysis/` folder.
- **References.** Reuse E0035's E0033 input verification, validation, fitting and scoring semantics. The E0035 runner (SHA-256 `ed5ea96ea8f1e51cc4e1bce4bdd81568fbb5744d9e6dacf1f6754505fc751b1e`) is the direct reference, together with its `launch.py`, `seal.py` and `verify_seal.py`. Drop E0035's rate schedule: use constant Adam 0.001 throughout, as E0033 does. Keep historical sources and archives read-only.
- **Archive.** Use `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Lock these manifests and verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |

  Retain the transitive input locks in E0035.
- **Control.** The E0033 raw checkpoint hashes are `a5907a2f59541461b86f3252ca1383f9a81cd8f365f4cb17fb6164429b1c800b` (seed 7) and `ad76361a56d6951d404f4d9cd24cd8e49149bb6aeceee130fbff6bb5f98ff2d0` (seed 17). The locked `(look, cutoff, F1)` values are `(1425, 0.60, 0.8941283617168665)` and `(1434, 0.56, 0.8956108475103974)`.
- **Fit setup.**
  - Seeds 7 and 17 start at their exact E0023 weights with fresh Adam moments.
  - Unchanged from E0033: the 3,072 training graphs and their row order, the per-seed permutation stream, 180 passes, batch 32, clip 10, negative-pair coefficient 0.25, the frozen decoder and likelihood caches, and EMA decay 0.99.
  - Use the same 64 development recipients in exact order. Validate at look zero and every 12 updates through look 1,440.
  - Run deterministic CPU with one thread per seed. The two seeds may run in parallel processes.
  - Keep the historical test payloads and metrics unread. Generate no data.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify that the exact `/Volumes/Causal Set Silo` is mounted and that the external destination is on a device distinct from the checkout's. Free space must cover 500 MiB.
   - Run your own create, write, fsync, read-back and remove probe with the permissions the run uses. Pause if the archive is unavailable.
   - Use a new `E0036/attempt-01/` for every generated file, log, scratch file and run cache. Invoke the existing `.venv/bin/python` with `-B`, with TMPDIR and caches set inside the attempt.
   - Before each launch, save inside the attempt: exact snapshots of the executed sources, dependency hashes, plan identifiers, the environment and the command lines. Preserve the bytes and logs of any failed launch.
2. **Preflight.**
   - **Assignment.** Save `A` and assert:
     - it has 1,536 unique rows in 0–3071;
     - record how many of its rows are pilot rows (0–383), descriptively;
     - over the full 180-pass trace, each graph is presented exactly 90 times in each orientation.
   - **Null-assignment equivalence.** With an empty assignment, run 24 updates per seed through the candidate's mixed-batch code path, with the full pool. It must agree exactly with E0033: batches, sources, raw state hashes, and raw/EMA validation NLL at looks 0–2.
   - **Candidate start.** For both seeds, run the first 24 candidate updates with the real assignment. Assert:
     - the batch-index trace equals E0033's;
     - the per-row orientation flags match the rule;
     - every dual row equals the flipped and transposed original;
     - the raw state hash first differs from E0033's after the first batch that contains a row of `A`.
   - **Inherited checks.** Check frozen tensors. Run perturb-and-restore validation, and compare the cached and uncached per-graph validation vectors while the perturbation is active, as well as at look zero.
   - **Control replay.** Replay both E0033 raw states at their locked thresholds, within `1e-6` mean F1. Their per-graph grids must equal the archived grids exactly.
   - Halt on any unresolved gate before full fitting.
3. **Fit.**
   - Run each seed once, continuously from E0023, with one Adam per seed and 17,280 optimizer calls.
   - Save the complete batch-index trace and the per-row orientation flags. Assert that the trace equals E0033's.
   - At the end, record every initialized parameter's actual Adam step count, and assert that each equals 17,280. Assert one optimizer group, zero weight decay and a constant rate of 0.001.
   - Save both trajectories, the selected states and timings before scoring. Decoder tensors must stay bitwise frozen.
   - If scoring later needs repair, preserve the completed valid fit outputs. Do not retry a failed fit without a coordinator decision.
4. **Select and score.**
   - Select the earliest minimum raw development NLL over all looks 0–1,440. Track the earliest EMA minimum separately.
   - Calibrate each selected state on cutoffs 0.01–0.99 to maximize development F1, breaking ties toward the lowest cutoff. Score E0033 at its locked cutoffs.
   - Assert that the selected state's callback vector and checkpoint scalar agree with the reference (`rtol=1.3e-6`, `atol=1e-5`).
   - Run the free target substitution and cyclic-shuffled-code checks, and require valid ordered covers.
   - Save every per-graph grid, the exact recipient IDs, the per-graph rows, and precision, recall and exact matches.
5. **Analyse and seal.**
   - **Primary contrast.** Candidate raw minus E0033 raw. Average paired seed differences within each graph, then bootstrap the 64 graphs 10,000 times with `default_rng(20261202)`. Report the seed deltas and the 95% interval.
   - **Secondary contrasts.** Candidate EMA minus control raw; EMA minus candidate raw; raw matched minus shuffled.
   - **Threshold diagnostics.** With checkpoints fixed, report threshold-only split-half cross-fitting (`default_rng(20261204).permutation(64)`) and leave-one-out.
   - **NLL medians.** Candidate and control median raw development NLL over looks 600–720 and 1,320–1,440.
   - **Caps.** The wall limit is five hours including verification, and the run-stage deadline is four hours fifty minutes. The artifact limit is 500 MiB.
   - **Seal.** Write the sealer's own stdout outside the manifested set. Seal the attempt, then independently read back each listed size and SHA-256.
   - **Report.** Return the commands, paths and digests, runtime and bytes, all gates and statistics, any deviations, and the first unresolved failure if any.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from two to three. E0036 opens batch 08 (E0036–E0040).
