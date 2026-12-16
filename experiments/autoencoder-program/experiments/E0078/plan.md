# E0078 tail weight average (scoring only): the uniform average of E0076's last 30 archived EMA states

## Question and control

This is batch 16's third record ([proposal](../../proposals/batch-16.md), item 3). It runs on the Intel host under batch 15's amendments 1 and 2 and batch 16's standing additions. E0076 continued E0073's end state for 276,480 updates at Adam 0.0005 and gained +0.001087 [0.000030, 0.002142] over E0073 (count 3). E0077, the same segment at 0.00025, gave E0077 − E0076 = −0.000524 [−0.001796, 0.000685] with both seeds negative (count 4). Under the registered rule, **B16 is E0076's lineage**. Does the uniform average of B16's last 30 archived EMA states improve free ordered cover-link F1? Expected: 0 to +0.001 over E0076 EMA, so about +0.001 to +0.002 over E0073. The chance of qualifying, which needs +0.005 over E0073, is below 0.01. No training runs; this record only averages sealed states and scores the result.

**Control: E0073 EMA**, the incumbent. Its sealed attempt-02 grids are native host grids.

**Matched reference: E0076 EMA**, B16's selected EMA state (same host and lineage; the average replaces the NLL-selected state). E0078 − E0076 is the tail-average factor's matched contrast. It is descriptive for promotion, but it is the registered input to batch 16's closing rule: the tail average enters Q16 (E0080) if E0078 is not promoted and E0078 − E0076 has a positive mean with both seeds positive, each at its own cutoff.

**The candidate, declared in advance.** For each seed, the uniform average of E0076's 30 EMA states archived at looks 5,412, 5,424, …, 5,760 (every 12th look over the last 360 looks, looks 5,401–5,760, that is the last 69,120 updates; the states sit at updates 1,039,104, 1,041,408, …, 1,105,920, 2,304 updates apart):
- for each of the 31 trainable tensors, convert each of the 30 float32 tensors to float64, sum them in look order, divide by 30, and cast the result to float32 (round to nearest);
- the 9 frozen tensors (`latent` and the eight `base.node_updater.gru.*` and `base.parent_logit_mlp.*` decoder tensors) are identical in all 30 states (the coordinator checked this on this host for both seeds); copy them from the look-5,760 state and gate their equality;
- there is no selection over looks and no other candidate. The cutoff is calibrated on 0.01–0.99 on the development set as for every record, ties going to the lowest.

The averaged state is saved as `E0078/attempt-01/{seed}/tail_average/checkpoint.pt` with the same key layout as the dense files (`model`, `epoch` 5760, `arm` `ema_tail_average_5412_5760`) and its SHA-256 goes into the manifest.

## Primary rule

The EMA-primary amendment applies; the tail average is the EMA-primary candidate.

**Control.** E0073 EMA, locked, from its sealed attempt-02 grids at `E0073/attempt-02/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Host grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323` | 4312 | 0.62 | 0.9615831710398197 | `393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f` |
| 17 | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7` | 4288 | 0.60 | 0.9624798679724336 | `95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c` |

The mean is 0.9620315, rounded. Assert the per-seed values exactly, and the mean only within 10⁻⁷.

**Registered secondary.** None besides the raw comparison below: the record has no raw arm of its own. E0073 raw (seed 7 look 4,208 cutoff 0.57 `46101785…`, grid `21d979a0…`; seed 17 look 4,124 cutoff 0.54 `871f9133…`, grid `7cbe7a47…`; F1 0.9610461) is replayed as part of the control replay and reported descriptively against the tail average.

**Matched reference (sealed, same host).** E0076 EMA and raw, from `E0076/attempt-01/{seed}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (manifest `326747d5…`):

| Seed | Arm | Look | Cutoff | F1 (exact) | Checkpoint | Host grid |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 7 | EMA | 5649 | 0.65 | 0.962911662645638 | `ed638bc12d6d3b398048e9438f7d3e85fc529cac7d272c5bb333d4a04fc42a35` | `cc17927d898a9367fb9b946e046c9329adb8d80dfc3db5445e843f342da8428f` |
| 17 | EMA | 5724 | 0.56 | 0.9633249910548329 | `f7b0f0fd44e583207d880a25268141dd867f202e88a464296e0739323b53097b` | `ac589a066f592074115acc5e1214a7b470e0420a065e99c9a47203777eb11e25` |
| 7 | raw | 5480 | 0.53 | 0.9630569061264396 | `2bad15338885b692b4125cdd6443982390ebb9ccf18b487710666089c28303f7` | `c31ba9ce0ec884066d320436c98dd0869154200eea201cfed87d20ae5b9ba62f` |
| 17 | raw | 5710 | 0.55 | 0.962668870575726 | `e8a8aa61471a6bf40d4543f34bf7e24908b57d81b1bb9b1e8850834a6d7e1d1c` | `175e6705737dd39bc1d7ff1b748a952914af9a623b061c5cd2f921b8bcc2574a` |

E0076 EMA's mean is 0.9631183. Re-scoring E0076's selected checkpoints at their cutoffs must give grids bitwise equal to these (the matched-reference replay, a gate).

**Descriptive contrasts.** Never used for selection or promotion. All graph-paired, `default_rng(20261202)`, 10,000 resamples, reported with intervals and called resolved or unresolved, from sealed grids verified against their manifests:
- **E0078 − E0076 EMA** (the matched contrast), each at its own cutoff; also at E0076's cutoffs (0.65 / 0.56). Report the per-seed deltas and the decision flag `E0078_minus_E0076_positive_both_seeds` (the Q16 input above).
- **Common-cutoff primary:** the tail average at E0073's cutoffs (0.62 / 0.60) minus E0073 EMA.
- **E0078 − E0076 raw**, each at its own cutoff, and **E0078 − E0073 raw**, each at its own cutoff.
- **E0078 − E0077 EMA**, each at its own cutoff (E0077 attempt-01 grids, manifest `c07d6cf0…`; seed 7 look 5,747 cutoff 0.51, seed 17 look 5,711 cutoff 0.55).
- **Development NLL** of the averaged state, EMA-style evaluation exactly as the curve computes it, per seed, against E0076's EMA curve at its selected look and at looks 5,412 and 5,760, and against the mean of E0076's EMA curve over the 30 averaged looks.
- **Distances.** The relative L2 distance of the averaged state from E0076's look-5,760 EMA state and from its selected EMA state, and the mean relative L2 distance of the 30 inputs from their average.
- **Fragility** (batch 16): the per-graph median delta of the primary, always; the full block if the primary lands within 1 SE of the margin.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0078/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. Their paths name the old checkout; the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0078/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0077's committed sources in `experiments/E0077/` (commit `380c45c`), which inherit E0076's: they load state files (`load_state_model`), replay E0073 and E0076 as host references, score 64 × 99 grids, calibrate cutoffs, run the diagnostics, ablations, threshold diagnostics and fragility block, use H0001's `historical-shim/`, and run the detached pipeline with the memory safeguard and the deadline. Drop the fit, the stream gates, the resume gate, the rate-ratio gate, the truncation arm and the dense archive; keep the scoring, analysis, report and seal path.

  | Source (`experiments/E0077/`) | SHA-256 |
  | --- | --- |
  | `e0077_base.py` | `fff1a2ee14be840d2ba72c3fb2e7610f8ac4f20fa9c9db690bce68a775a9c337` |
  | `build_runner.py` | `8dc1e2187598adc44bcde1d4aff3cf17c16fa757caa60553f929f50632f972c3` |
  | `run_experiment.py` | `4a76febdd0e30cb71821d9fc31e406314e9023bc29381d2a74b0ccdffb268948` |
  | `e0077.py` | `60d74c534f5fc5c4045bd66b0a9c380837c0ae007aacb908a331eba62378483d` |
  | `analysis_extra.py` | `83b87bdadedeab43579a7d1c2cdce2a34570be6ccafce914389a35a4aa9f747b` |
  | `pipeline.py` | `00652c5ec4a7100e1757b462c5c4eae694086261fcd5a7f58bf1c06f6eaaca7c` |
  | `seal.py` | `6740716d34a9fc5da7b4f8851a9754765847807da0377ffe5c3666774a0757d7` |
  | `verify_seal.py` | `be85524fb0fd9583fd15d0305b191c24b062f0a05af0eaf2303e881122eeccdc` |

  Generate no data. Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the inherited scoring path consumes must be verified against its digest as listed in E0077's `manifest-digest-check.json` (`E0077/attempt-01/`). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0076/attempt-01/artifact-manifest.json` | `326747d574481f7ea9d981e92ffc490cb716f29357d8cfdde27b3d27e7a28e4b` |
  | `E0076/attempt-01/7/fit/dense_archive_index.json` | `4bff3c03b97c7dcd5a5558c8fb6f9ceb4845af59ed559487e0f52bdf9246d01c` |
  | `E0076/attempt-01/17/fit/dense_archive_index.json` | `2ad8d051b749f92fce82025cd0a52e6fd67be9374730fe472e6567efc18c5cc6` |
  | `E0076/attempt-01/7/fit/ema_validation_curve.json` | `3c69374636bf58498a1dd03c3e308b87fd090574903002b02625fea9e84b483b` |
  | `E0076/attempt-01/17/fit/ema_validation_curve.json` | `12987753ad633bbae1a84eef37ac8a44770a86f50891ae8bc31033400dd0693b` |
  | `E0077/attempt-01/artifact-manifest.json` | `c07d6cf009e6ad2f5fbad143fc67c2f18e0841fec4d5f6d0e5f1e5512ee31751` |
  | `E0073/attempt-02/artifact-manifest.json` | `f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7` |
  | `E0075/attempt-01/artifact-manifest.json` | `27fc53d19aa61ea867fa6a8fc2e24de090d7212c176d735daa67060d9a61b435` |
  | `E0071/attempt-01/artifact-manifest.json` | `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426` |
  | `E0070/attempt-01/artifact-manifest.json` | `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2` |
  | `H0001/attempt-02/artifact-manifest.json` | `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |

  Each of the 60 EMA dense files (30 per seed, `E0076/attempt-01/{seed}/fit/dense_states/ema_look_{L}.pt`, L = 5,412, 5,424, …, 5,760) must match both its entry in E0076's manifest and its entry in the dense-archive index above (SHA-256 and size), and its `epoch` must equal L and its `arm` `ema`. E0076's and E0073's grids and selected checkpoints are listed in their manifests; E0077's grids in E0077's. Confirm that every entry used matches.
- **Grid layout.** Grids are 64 × 99 (graphs × thresholds). Orient by shape, and save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process, with the two seeds as parallel processes. Use the same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 16](../../proposals/batch-16.md) and E0077's plan:
- **Gates are not relaxed.** Every check is implemented under a gating key. If any check cannot pass as written, stop before scoring with `preflight_failed` and report; the coordinator commits a plan amendment first. Hard-coded `True` entries are moved out of gate dictionaries into a `notes` field.
- **Same-host references only.** E0073, E0076 and E0077 are same-host records; no contrast crosses hosts.
- **Feasibility (coordinator).** Every gate is a file or integer equality, or a same-host bitwise equality. The averaging identity holds exactly: a float32 value converted to float64 and divided by one is unchanged, and for the 9 frozen tensors 30 equal float32 values summed in float64 are exact (each partial sum k·x needs at most 29 significant bits), so dividing by 30 returns the float32 value bitwise.
- **Inherited gates, by name.** *Frozen-tensor gate:* **kept** (the averaged state's frozen tensors equal E0019's start values, as `frozen_equal` checks for scored arms). *Closure and input gate, cache-prefix gate:* **kept** as they run in the scoring path. *Optimizer, full-pool, resume, stream, rate-ratio and first-update gates, truncation arm, dense-archive checks:* **dropped** (no training). Any other gate the inherited scoring path executes stays as it runs in E0077, and the report lists it by key. A worker that finds a listed gate inapplicable stops with `preflight_failed`.
- **Repair scripts are archived before they run,** with any later edit under a new file name and its own `repair-log.json` entry.
- **Nothing is deleted.** Nothing under the attempt directory is deleted; nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`.
- **Means and missing values.** Means from exact per-seed values before rounding. Every "missing" claim is checked against the sealed keys.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoff and at E0073's cutoffs, paired against E0073 EMA, and at the selected cutoff paired against E0076 EMA. Report the pooled taxonomy counts in `worker-report.md`.
- **Ablation (descriptive).** At the averaged state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly. Read the results as co-adaptation.
- **Fragility.** Per-graph median delta always; the full block (jackknife minimum; leave-k-out for k = 1, 2, 3, 5 both ways and, for a promotion, the smallest k that drops the gain below the margin; per-seed intervals; both cross-fit conventions; the median-unbiased conditional estimate) if the primary lands within 1 SE of the margin.
- **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary.
- **Caps.** Run-stage deadline 258,600 s (batch 15 amendment 2; the record needs minutes), 1 GiB of run artifacts. Past the deadline the pipeline terminates its children and seals as `failed_sealed` with `last_error` "deadline".
- **Memory.** 64 GB of RAM (CYCLE.md safeguard): projection above 48 GiB fails preflight; above 56 GiB during the run the pipeline terminates its children and seals as `failed_sealed` with "memory cap". E0077's scoring stage ran well within E0077's 17.5 GiB peak.

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–5 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0078/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside the attempt directory (kept).
   - Set every `experiment_id` to E0078.
   - Scan the copied sources for stale E0077 labels (E0077 is a descriptive comparator only), stale E0076 labels other than intended references (E0076 is the source of the averaged states and the matched reference), stale E0073 labels other than the control, any remaining training call or optimizer construction, and any use of `tempfile` or the system temporary directory, or any `unlink`/`remove`/`rmtree` under the attempt directory. Fix or report each.
   - Save launch snapshots, hashes, environment and command lines.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path in `smoke-test/` with a two-state average (looks 5,748 and 5,760) on both seeds, through averaging, scoring, analyse, report and seal. Mark it `"non_evidential": true`; it is never a candidate.
3. **Preflight.**
   - **Inputs.** The 60 dense files match the manifest and the index as above; for each seed the 31 trainable tensors differ across the 30 states and the 9 frozen tensors are bitwise equal in all 30 and to E0019's start values.
   - **Averaging identity (gate).** Averaging the single look-5,760 state with the declared procedure (n = 1) reproduces it bitwise on all 40 tensors; averaging two copies of it (n = 2) does too.
   - **Order and arithmetic.** The averaging code lists the 30 looks it reads; they are exactly 5,412 + 12k for k = 0, …, 29.
   - **Control replay (same host).** Replay E0073's EMA and raw selected checkpoints at their locked cutoffs; the grids must equal E0073's attempt-02 grids bitwise.
   - **Matched-reference replay (same host).** Replay E0076's EMA and raw selected checkpoints at their cutoffs; the grids must equal E0076's sealed grids bitwise.
   - **Time and memory projection** from the smoke test, the time multiplied by 1.2.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Average and score** (pipeline).
   - Launch `pipeline.py` detached. It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, polls memory, and runs the two seeds as parallel child processes, waiting for both.
   - Per seed: build the averaged state, save it and record its digest; check the frozen-tensor gate and that all values are finite (a non-finite value is a valid failure: write the record and the report, seal, and set `stage: "failed_sealed"`; do not retry); evaluate its development NLL as the curve computes it; score its 64 × 99 grid and calibrate its cutoff; replay E0073 and E0076 (EMA and raw) and score E0077's selected EMA grids from its sealed files; run callback equivalence, target substitution, cyclic shuffle and cover validity on the averaged state; run the ablations and diagnostics.
5. **Analyse, report and seal** (pipeline).
   - **Primary.** E0078 minus E0073 EMA on host grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, bootstrap SE, the count of graphs favouring the candidate and the per-graph median delta.
   - **Secondaries and descriptive.** Raw matched minus shuffled for the averaged state; all contrasts above, including the decision flag `E0078_minus_E0076_positive_both_seeds`; the NLL and distance diagnostics; the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top. It covers commands, paths, digests, runtime, bytes and peak memory, every gate by key, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest, and list the averaged checkpoints' SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception, write a failure record and the report, seal what exists, and set `stage: "failed_sealed"` with `last_error`. Never retry, and leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain over E0073 is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

A promotion resets the count to zero and makes E0078 (the averaged states) the incumbent. Any other valid completion raises the count from four to five, a numerical failure included. E0078 is batch 16's third counted record; batch 16 continues with E0079's 24,576-pool arm (E0077 − E0076 was not positive on both seeds).
