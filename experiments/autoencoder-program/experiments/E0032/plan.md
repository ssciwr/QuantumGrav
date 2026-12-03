# E0032 time-reversal (order-dual) training augmentation at E0029's budget and order

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0032/`. The coordinator owns Git and the ledger.

## Question and the single change

[Batch 06](../../reviews/batch-06.md) proposal 1 starts from a sign of overfitting in E0029. Between epochs 600–720 and 1,320–1,440, seed 7's training NLL fell from 68.8 to 62.9 while its development NLL rose from 93.6 to 95.5.

The pilot graphs are fixed-count sprinklings of the 1+1D Minkowski causal diamond. That distribution is invariant under the time reflection t → −t. The generator, `experiments/minkowski64-pilot/generate.jl`, asserts on every exported cover link that the source index is below the destination index and that the source's time coordinate is below the destination's.

If atoms are labelled in increasing time order, the order dual of a training graph is an exact draw from the same distribution under the same labelling convention. The dual reverses time and relabels atom k as 63 − k, so each cover (u, v) becomes (63 − v, 63 − u).

**Does presenting the duals of the training graphs in alternate epochs improve the E0029 incumbent by the qualifying margin?**

**The single change.** In every even-numbered training epoch (2, 4, …, 1,440), the batch at index i presents the dual of training graph i instead of graph i itself. Odd epochs are unchanged. Everything else matches E0029 exactly:

- the start from the E0023 states, with seeds 7 and 17;
- `randperm(384)` per epoch from the same order generator, with batch 32;
- 1,440 epochs, which gives 17,280 updates;
- an unmodified constant Adam rate of 1e-3, observed by the step pre-hook;
- clip 10 and negative-pair coefficient 0.25;
- EMA tracking at decay 0.99;
- the same validation callback on the original 64 development graphs.

**Labelling precondition.** Before any fit, verify that the training graphs' atom indices are in increasing time order. Read the installed CausalSets.jl `generate_sprinkling` source read-only in the Julia depot and confirm that it returns atoms sorted by time coordinate. If that cannot be confirmed, stop and report.

**Building the duals.**

- Build the dual of each of the 384 training graphs at the edge-list level, before `prepare`.
- Then build the duals' encoder inputs (`prepare`), their likelihood caches (`cache_likelihood` with the E0019 reference model and its codes for the dual graphs), and their omitted-negative pairs (`e0003.omitted_pairs`), using the same functions as for the originals.
- Never use development graphs or their duals in fitting.
- Track the epoch from the batch count: E0002's `fit` calls `train_batch` 12 times per epoch, so the epoch is ⌊calls / 12⌋ + 1. Assert that this agrees with the validation-callback epoch counter.

## Checks

Compute every flag, and stop before scoring if any check fails.

1. **Valid duals.** Every dual is a valid ordered cover reduction. Its covers are minimal, every source index is below its destination, and the edge count is unchanged.
2. **Double dual.** Taking the dual twice returns the original edge list bit for bit.
3. **No collisions.** No dual's fingerprint, under the baseline's graph fingerprint, equals any training or development fingerprint. Report any self-dual training graphs. They are allowed, and are presented as they are.
4. **Same batch order.** The full 17,280-entry batch trace equals E0029's `<seed>/fit/actual_update_trace.json`.
5. **Divergence point.** The raw-state hashes at epochs 0 and 1 equal E0029's archived hashes, and the hash at epoch 2 differs from E0029's.
6. **Learning rate.** The rate is a constant 1e-3 over all 17,280 updates.
7. **Even epochs use duals.** Each even-epoch batch reads only dual tensors, and each odd-epoch batch only original tensors. Log each batch's source and assert it.
8. **Carried-over checks.** These are unchanged from E0029:
   - frozen-tensor equality to the cache model for every scored state;
   - altered-target rescoring, with its assertion that F1 changes;
   - the epoch-zero diagnostics and the EMA swap and restore;
   - the locked replays of E0029 raw, E0029 EMA and E0023 to within 1e-6.

## Selection and contrasts

**Primary candidate.** Take the earliest minimum of raw development NLL over epochs 0–1,440. Calibrate its threshold on the 0.01–0.99 grid: the highest development mean F1, with ties broken to the lowest threshold.

**Secondary.** Take the earliest minimum of EMA development NLL, calibrated the same way.

**Contrasts.** Average the seed differences within each graph, then bootstrap the 64 graphs 10,000 times at seed 20261202.

- **Primary:** raw candidate − E0029 raw, the incumbent, under the standard rule. E0029 is the equal-budget, equal-order control.
- **Secondary:** EMA − E0029 raw, EMA − raw, and matched − shuffled for the primary candidate.
- **Descriptive only:** threshold-only cross-fitted and leave-one-out versions of the primary contrast, computed from the 99-threshold per-graph grids. Use E0030's preregistered split, `default_rng(20261204).permutation(64)`. Also report the training-NLL and development-NLL block medians over epochs 600–720 and 1,320–1,440, next to E0029's.

**Counting policy, fixed in advance.** A qualifying result promotes the candidate and resets the count to 0. Any other valid result counts as a non-improvement, taking the count from 2 to 3.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify every digest before loading.

**E0029, the incumbent and the order reference.**

- `E0029/attempt-01/artifact-manifest.json` `2097a923cabf1d038a15ec64442348c691d5236f2857072fe59697975147b2f9`.
- Its trace, curve and hash files' digests come from that manifest.

| Checkpoint | SHA-256 | Epoch | Locked threshold / F1 |
| --- | --- | ---: | --- |
| `7/raw/checkpoint.pt` | `39bea61e314bb32cabadb6d34be9dc25e35a5bbabf254bad9233b3b74b9d42d8` | 789 | 0.50 / 0.8765756711363792 |
| `17/raw/checkpoint.pt` | `82d4e6b4cc687d3de957135f5d88bbc843aef833569e4c0327f8f7e35a7b53b9` | 1169 | 0.64 / 0.8688966548070312 |
| `7/ema/checkpoint.pt` | `61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec` | 615 | 0.52 / 0.8765562465414405 |
| `17/ema/checkpoint.pt` | `7372947457ef184f76f89538bce900756615e52d16a038492eeeedb737febc0c` | 1099 | 0.62 / 0.8703302200883627 |

**E0023, the start.**

- `E0023/attempt-01/artifact-manifest.json` `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6`.

| Checkpoint | SHA-256 | Locked threshold / F1 |
| --- | --- | --- |
| `7/candidate/checkpoint.pt` | `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee` | 0.56 / 0.8632742138579488 |
| `17/candidate/checkpoint.pt` | `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9` | 0.56 / 0.8544828649610281 |

**Frozen sources.** Use E0029's sources as the starting point.

| Source | SHA-256 |
| --- | --- |
| E0029/run_experiment.py | `b3781d3b8f5c28b699c3f34909c7a07264028608ab9efa5b97077f3603564579` |
| E0029/run_attempt.sh | `9ec2f36b596258b7e68a6f7d6fd43e1f270221ab0f0a78d2a8f427cc09cfebe7` |
| E0029/seal.py | `95db69ca98d9d6918a81091a58773570dcc85c67fd285fc24d703a693e9f86fe` |
| E0019/run_experiment.py, imported unchanged | `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5` |
| Decoder | `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf` |
| B0000 `artifact-manifest.json` | `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036` |
| `baseline/run.py` | `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a` |
| Split | `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` |

**Data access.** Fit on the 384 training graphs and their duals only. Use the 64 development graphs for validation and scoring. Never touch the pilot test fold or any confirmation data.

## Runner requirements

Copy E0029's runner, launch script and sealer. Change only these things:

- the IDs and paths;
- the dual construction, its checks, and the epoch-parity switch inside `train_batch`;
- the references: E0029 raw is the incumbent and E0029 EMA is a reference;
- the identity targets.

Keep everything else unchanged:

- the altered-target assertion;
- frozen-tensor equality;
- computed flags;
- correct E0032 IDs;
- the launch copy equals the executed runner, and this is asserted at start.

Adopt the batch-06 and E0031 lessons:

- Save the full 99-threshold per-graph grids for every scored state.
- Put `e0002.fit`'s internal outputs in `fit/ema_selected_internal/`, with a README line.
- Name the storage probe for E0032.
- Keep every worker bookkeeping file inside the attempt.
- Write the sealer's own output to a file outside the manifested set, or to the terminal only, so that no manifested file changes after sealing.

## Ordered execution

1. **Archive setup.**
   - Probe the mount, device, capacity, and write, fsync and read-back in the new, unused `E0032/attempt-01/`.
   - Send all outputs, scratch, temporary files and caches there. Use `python -B` with TMPDIR set inside the attempt. Write nothing to `/tmp` or `/private/tmp`.
   - Archive the launch bytes, commands, environment and plan hash.
2. **Preflight.**
   - Run the labelling precondition.
   - Run dual checks 1–3.
   - Replay E0029 raw, E0029 EMA and E0023 at their locked values.
   - Check frozen tensors and run the epoch-zero diagnostics.
   - On success, proceed autonomously.
3. **Fit.** Run one 1,440-epoch fit per seed with deterministic CPU and one thread. Expect about 400 s per seed. Before scoring, check identity checks 4–7 and save the trace, the per-batch source log, the curves and the selected checkpoints.
4. **Score.** Follow E0029's protocol for the raw candidate, the EMA secondary, E0029 raw and E0029 EMA.
5. **Caps and seal.**
   - Stay within 30 minutes and 500 MiB, with no other fits or searches. If the projected time after the first seed would breach the cap, stop and report.
   - Seal `artifact-manifest.json` with ID E0032 and read back every artifact.
   - In the report, include the labelling confirmation, the dual check results, the self-dual count, the identity results, the selected epochs and thresholds, all contrasts with intervals and seed deltas, the descriptive cross-fitted estimates, the NLL block medians, the SHA-256 of the runner, launch script, sealer and manifest, the wall time and size, and any deviations.
   - On failure, stop with the evidence saved. Ask the coordinator before any replacement fit. Do not stage, commit, push or edit the ledger.
