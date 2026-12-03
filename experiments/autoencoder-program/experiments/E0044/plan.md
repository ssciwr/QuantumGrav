# E0044 third residual pass at 69,120 updates

## Question and control

Two changes each gave a small, unresolved gain over E0038:
- **E0041** doubled the budget to 69,120 updates: +0.002266 raw.
- **E0042** added a third zero-initialized neighbor-residual pass: +0.001986 raw, and +0.004078 EMA.

E0041's F1 curve flattened at about 50,000–60,000 updates. Extra capacity may raise that ceiling. Does the third-pass model, trained for 69,120 updates, improve free ordered cover-link F1 over the incumbent?

**Control and comparator.**
- The promotion control is the sealed E0038 raw pair.
- E0042 raw is a descriptive comparator. Against it, the budget is the only factor.

**Candidate.** E0042's recipe, extended:
- the 6,144-graph pool, row order and per-seed permutation stream;
- duals on even passes;
- third pass `neighbor_residual_third`, zero-initialized, in the single Adam group;
- constant Adam 0.001, no weight decay, clip 10;
- the same loss, EMA 0.99, and selection and scoring rules.

The candidate runs 360 passes of 192 batches, which is 69,120 updates, and validates every 48 updates, for 1,441 looks. Its first 34,560 updates must reproduce E0042's trajectory bit for bit.

## Inputs and ownership

- **Checkout.** Use the ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`, base `43abea1`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0044/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - E0042's final runner (SHA-256 `f4f59f2d3a9ec220b9efe7e72a20bba3459856e077555f933cfe77489508313a`), with its `launch.py`, `seal.py` and `verify_seal.py`.
  - E0041's runner for the 69,120-update extension, the 48-update cadence and its prefix gates.
  - E0043's runner for the save-before-assert ordering of the fit.
- **Data and archives.** Generate no data. Keep historical sources and archives read-only.
- **Locked manifests,** on `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest.

  | Manifest | SHA-256 |
  | --- | --- |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
  | `E0038/attempt-01/artifact-manifest.json` | `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498` |
  | `E0042/attempt-01/artifact-manifest.json` | `d170d026aa7be0179da0da0da722723c759d6bdd9dc7a64a8434cee436fec169` |

- **Control: E0038 raw.** Locked `(look, cutoff, F1)` per seed:

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8` | 1428 | 0.60 | 0.9002167508006096 |
  | 17 | `7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481` | 1383 | 0.55 | 0.9055872308090329 |

  E0042 raw values come from its sealed per-graph rows:

  | Seed | Look | Cutoff |
  | --- | ---: | ---: |
  | 7 | 1280 | 0.59 |
  | 17 | 1409 | 0.58 |

- **Run setup.**
  - Seeds 7 and 17 start at their exact E0023 weights plus the zero third pass, with fresh Adam moments.
  - Deterministic CPU, one thread per seed. The seeds run in parallel processes.
  - Use the same 64 development recipients, in exact order.
  - Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free. Run the probe inside the new `E0044/attempt-01/` only.
   - Keep every file, log, scratch file and cache in the attempt.
   - Set every `experiment_id` label to E0044 before the first launch.
   - Save the launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve any failed launch, and list each one and its repair in the sealed `deviations.json` and `repair-log.json`.
   - Keep a wall clock consistent with the stage durations.
2. **Smoke test.**
   - Before the real fit, run the complete path at a tiny budget: fit, post-fit checks, score and summary. Use for example 192 updates, with the F1 curve and the third-pass norm active.
   - Put it in `smoke-test/` inside the attempt and record it as non-evidential. Use none of its numbers.
3. **Preflight.**
   - **Start identity.** The look-0 raw and EMA NLL must equal E0038's and E0042's exactly, and the encoder output must be bitwise equal to the two-pass encoder's.
   - **Parameter set.** One Adam group holding every E0038 parameter plus the zero (16, 32) third pass.
   - **First 24 updates.** The batches and sources must equal E0042's, and the raw state hash at update 24 must equal E0042's look 1.
   - **Inherited checks.** Frozen tensors. Perturb-and-restore, including the new parameter, comparing cached and uncached validation both while perturbed and at look zero.
   - **Replays.** E0038 raw and E0042 raw at their locked cutoffs, within `1e-6`, with grids equal to the archives.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously: one Adam, 69,120 calls. Write every fit output to disk before any post-fit assertion.
   - **Prefix gate at look 720 (update 34,560).** Log these as separate sub-checks, then assert them:
     - the batch trace equals E0042's;
     - the per-pass orientation, taken from the actual dual flags, equals E0042's;
     - the raw state hash and raw/EMA NLL at candidate looks 0–720 equal E0042's at looks 0, 2, …, 1,440;
     - every parameter's Adam step count is 34,560.
   - **Post-fit checks.**
     - every pass covers all 6,144 rows once, with 180 presentations per orientation;
     - the Adam step count is 69,120 on every parameter, with one group, zero weight decay and a constant rate of 0.001;
     - the decoder stays bitwise frozen.
   - **Descriptive outputs.** Neither is used for selection:
     - the free-F1 curve at E0038's locked cutoffs, every 12th look (121 points), for raw and EMA;
     - the third-pass norm at every look.
   - Expect the fit to take about 30 minutes. Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the earliest raw-NLL minimum over all 1,441 looks. Track the EMA minimum separately.
   - Calibrate on 0.01–0.99 with ties broken toward the lowest cutoff.
   - Score E0038 raw and E0042 raw at their locked cutoffs.
   - Run the callback-equivalence, free-target-substitution, cyclic-shuffle and cover-validity checks.
   - Create every output directory before writing. Save all grids and per-graph rows.
6. **Analyse and seal.**
   - **Primary contrast.** Candidate raw minus E0038 raw: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondary contrasts:**
     - EMA minus E0038 raw;
     - EMA minus own raw;
     - candidate raw minus E0042 raw (descriptive; the budget effect with the third pass);
     - raw matched minus shuffled.
   - **Threshold-only diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with checkpoints fixed, for the primary contrast and the EMA contrast.
   - **NLL and curves.** Raw development NLL medians over looks 600–720 and 1,320–1,440, and the per-seed minima. Summaries of the F1 curve and the norm trajectory.
   - **Caps.** Five-hour wall limit, a run-stage deadline of 4 h 50 min, and 500 MiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report:**
     - commands, paths, digests, runtime and bytes;
     - every gate;
     - all contrasts;
     - deviations;
     - the first unresolved failure, if any.

## Counting

Promote only if the valid primary gain over E0038 raw is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound. Promotion resets the count to zero. Any other valid completion raises it from five to six.
