# E0049 beam decoding within free rollout on E0048's frozen states

## Question and control

The free rollout decodes greedily. Every earlier check found a gap of about 0.011–0.013 between free-rollout F1 and true-prefix F1 (E0038, E0041). That exposure gap is the largest visible headroom.

Does a width-4 beam search over parent-set decisions, still entirely within free rollout, improve free ordered cover-link F1 on the incumbent's frozen states? This is batch-09 follow-up 3, moved onto the new incumbent.

**The single factor is the decoder's search.** The control is E0048 raw greedy, from the sealed incumbent states. Everything else stays fixed:
- the E0048 raw checkpoints and their selected looks;
- the 64 development graphs in exact order;
- the decoder weights;
- the cutoff grid and the lowest-tie rule.

No training takes place.

## Decoding rule

The greedy rollout is `rollout` in `analysis/atom_tables/autoencoder/evaluate_decoding.py`. At child step `t`, it computes parent logits `ℓ_i` for every earlier atom `i < t`, adds the encoder residual `r_i = residual[:, i, t]`, and proposes `i` when `q < σ(ℓ_i + r_i)`. It then accepts proposals from `i = t − 1` down to 0, skipping any `i` already implied through an accepted later parent's ancestors. The accepted set updates the state for later steps.

The beam uses the same quantities:

- **Shifted logit.** Define `s_i = ℓ_i + r_i − logit(q)`. Greedy proposes exactly the `i` with `s_i > 0`. Implement the greedy proposal by the existing comparison `q < σ(ℓ_i + r_i)`, not by the sign of `s_i`, so that the width-1 case matches bit for bit.
- **Step score.** For a proposal vector `x ∈ {0,1}^t`, the step score is `Σ_i log σ(s_i)` over the proposed `i` plus `Σ_i log σ(−s_i)` over the rest. The greedy proposal maximizes it for a given hypothesis.
- **Expansions.** Each hypothesis is expanded into the greedy proposal and the K = 4 single-flip variants of the four `i` with the smallest `|s_i|`, giving at most 5 candidates. Order them by `|s_i|`, ascending, then by `i`. If `t < 4`, flip all `t`. Each candidate is mapped to a parent set by the existing accept-and-block rule. It inherits the cumulative score plus its step score, computed in float64.
- **Pruning.**
  - Candidates whose generated matrix and states are identical to an earlier one are merged, keeping the higher score. On ties, keep the one earlier in the order "hypothesis rank, then expansion order".
  - Keep the top W = 4 by cumulative score, breaking ties by that same order.
- **Output.** After the last step, return the highest-scoring hypothesis's generated cover matrix.
- **Width 1.** With W = 1, only the greedy expansion survives each step, so the beam must reproduce the greedy cover matrices bit for bit.

The beam uses only the model's own predictions. No target, teacher forcing or true prefix enters it.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0049/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`. Import from it read-only.
- **Reference code.**
  - E0048's runner (`run_experiment.py`, SHA-256 `4fcb3d238e885729ac0cf0d3aef96bc7b933f328c0e2b8d9c3e03653e672d139`) for model construction, checkpoint loading, scoring, the shuffle and target-substitution checks, the bootstrap, the cross-fits and sealing.
  - The `rollout` function in `evaluate_decoding.py` for greedy decoding.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests**, on `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify each consumed file against its manifest:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0048/attempt-01/artifact-manifest.json` | `15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6` |

  Also verify every development-data or pool manifest that E0048's runner consumes for scoring, at the digests E0048 recorded.
- **Control and candidate states.** E0048 raw, with these locked values:

  | Seed | Checkpoint SHA-256 | Look | Greedy cutoff | Greedy F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `ba0b929bb3e4ddcce091023e0dcb9114c39bf554243b9ab1aa4abee69935c6dd` | 1370 | 0.64 | 0.9214946776628494 |
  | 17 | `bf2633fccdc20ecbbbc2aae5d54390914c5bb5cc42b139445985aab03cef6f1b` | 1320 | 0.66 | 0.9181928876787424 |

  The EMA states (seed 7 `8eb85794…`, seed 17 `856e2570…`) serve only as a descriptive arm.
- **Test data.** Keep the historical test payloads and metrics unread.

## Ordered execution and gates

1. **Storage and provenance.**
   - Verify the mount, a device distinct from the checkout's, and at least 500 MiB free.
   - Keep every file, log and cache in `E0049/attempt-01/`, and run the write probe there.
   - Set every `experiment_id` label to E0049 before the first launch, and scan for stale labels.
   - Save launch snapshots, dependency hashes, plan identifiers, environment and command lines.
   - Preserve every failed launch directory, smoke ones included, and list each with its repair in the sealed `deviations.json` and `repair-log.json`. Delete nothing.
2. **Smoke test.** Run the full path on 4 graphs and 3 cutoffs in `smoke-test/`, and write `"non_evidential": true` into every smoke JSON.
3. **Preflight.**
   - Load the E0048 raw checkpoints and verify their digests.
   - Replay E0048 raw greedy at its locked cutoffs within `1e-6`, with the 99-threshold grids equal to E0048's archived grids.
   - **Width-1 gate.** At every one of the 99 cutoffs and for both seeds, the beam with W = 1 must produce cover matrices bitwise equal to greedy on all 64 graphs.
   - **Determinism gate.** Two W = 4 runs at one cutoff must give identical outputs.
   - **Score gate.** On a few graphs, the beam's final score must equal the recomputed sum of step scores along the returned path.
   - Halt on any unresolved gate.
4. **Score.**
   - For each seed, decode all 64 graphs at W = 4 on the 0.01–0.99 grid. Calibrate the cutoff by maximum mean free F1, breaking ties toward the lowest, and save the full grid and the per-graph rows.
   - Run cover validity on every beam output. Every output must be a valid transitively reduced cover of a DAG on the atom order.
   - Run free target substitution and the callback equivalence of the greedy path.
   - **Cyclic shuffle.** Decode with donor residuals at the beam's selected cutoff. Report raw beam matched minus shuffled.
   - **Descriptive arms**, never used for selection:
     - EMA states under beam at W = 4;
     - raw states under beam at W = 2, each calibrated by the same rule;
     - the mean number of distinct surviving hypotheses per step.
   - Run the two seeds as parallel processes. If the full W = 4 grid would exceed 3 hours, stop and report before scoring.
5. **Analyse and seal.**
   - **Primary.** Beam W = 4 raw, at its own calibrated cutoff, minus E0048 raw greedy at its locked cutoff. Use graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and report the seed deltas.
   - **Secondaries.**
     - beam EMA minus E0048 raw greedy;
     - beam EMA minus greedy EMA at E0048's EMA cutoffs (0.58 and 0.55);
     - beam W = 2 raw minus greedy raw;
     - raw beam matched minus shuffled.
   - **Threshold diagnostics.** Threshold-only split-half (`default_rng(20261204)`) and leave-one-out, for the primary contrast, applied to both arms' cutoffs.
   - **Descriptive measures.** Per graph, the fraction of child steps where the returned path departs from greedy. Mean predicted cover-link counts against the truth for both decoders.
   - **Caps.** A five-hour wall limit, a run-stage deadline of 4 h 50 min, and 500 MiB. Keep the sealer's stdout outside the manifested set. Seal and read back.
   - **Report.** Report commands, paths, digests, runtime and bytes, every gate, all contrasts, deviations, and the first unresolved failure if any. Send the final report once and leave no background watchers.

## Counting

Promote only if the valid primary gain is at least 0.005, both seeds favor the candidate, and the paired interval has a positive lower bound.

- **If promoted,** the incumbent becomes E0048's raw states decoded by the width-4 beam at the calibrated cutoffs, and the count resets to zero.
- **Otherwise,** a valid completion raises the count from zero to one.

E0049 is the fourth record of batch 10 (E0046–E0050).
