# E0072 linear cool-down on E0070's 87.5% state: updates 483,841–552,960 with the rate decayed linearly to zero

## Question and control

This is batch 15's second follow-up ([proposal](../../proposals/batch-15.md), item 2). It runs on the Intel host under amendments 1 and 2. E0070 ran its last 69,120 updates at a constant Adam rate of 0.001. Does decaying the rate linearly to zero over those same updates, from the same state and on the same stream, improve free ordered cover-link F1? Expected: 0 to +0.0015 over the constant-rate tail, that is about +0.0026 to +0.0041 over E0066. The chance of qualifying is small, about 0.05–0.1.

**Control.** E0066's EMA states, the incumbent, scored on this host. These are [H0001](../H0001/result.md)'s host grids, as amendment 1 item 2 requires: H0001's S arm found that 9 of 16 host grids differ from the archive away from the locked cutoffs. The locked values are unchanged.

**Matched reference.** H0001's T arm: the same host, start state and stream, at constant rate 0.001. E0072 − T is the cool-down effect and is descriptive. E0072 − E0070 (arm64) is reported alongside, with H0001's host noise on this tail: T − E0070 = −0.000212 [−0.000524, 0.000019].

**The change, relative to E0070 and to T.** Only the rate on updates 483,841–552,960 changes:

lr(u) = 0.001 × ((552,961 − u) / 69,120)

The expression is evaluated in Python double precision in exactly this form: the ratio first, then the product. Set it on the single parameter group before each `optimizer.step()`.
- At u = 483,841 the ratio is exactly 1.0, so lr is exactly 0.001. The coordinator checked `0.001*((552961-483841)/69120) == 0.001` on this host.
- At u = 552,960 the rate is 1.4467592592592593e-08.
- The rate never reaches zero, and no other setting changes.

**How it is run.**
- Load E0070's resumable state at update 483,840 (look 2,520) and restore **everything** in it, as H0001's T arm did:
  - raw and EMA parameters;
  - the Adam state (moments, step counts, `lr` 0.001);
  - the global RNG and the stream generator `order_state`;
  - the current permutation, the position and the pass counter.
- Assert the loaded `lr` is 0.001; the schedule then sets it per update.
- Run updates 483,841–552,960, with looks 2,521–2,880 every 192 updates.
- Everything else is E0070's recipe:
  - the model and its 31 tensors;
  - Adam betas (0.9, 0.999), eps 10⁻⁸ and no decay;
  - clip `max_norm` 1,000;
  - the loss, EMA 0.99 and the scoring rules.
- Looks 0–2,520 are E0070's sealed curve, referenced by digest and not recomputed. Its curve file already carries E0065's looks 0–1,440.

**Pool, stream and arithmetic** (E0070's and T's, unchanged).
- **Pool.** E0070's 12,288 rows.
- **Stream.** The per-seed generator `manual_seed(20261215 + seed)`, with `randperm(12288)` per pass cut into 384 batches of 32.
- **Segment.** 69,120 updates × 32 / 12,288 = 180 passes: segment passes 541–720, global passes 1,981–2,160.
- **Orientation.** Each graph is presented 180 times in the segment, 90 per orientation. Duals go on even global passes (1,982, …, 2,160); global pass 1,981 is original orientation.
- **Exposure at the end.** Each original pool graph has 2,160 presentations and each train-extra-03 graph 720, as at E0070's end.
- **State position.** The state falls at the end of segment pass 540. A pass is 384 updates, or two looks.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at the earliest EMA development-NLL minimum over all 2,881 looks: E0070's sealed looks 0–2,520 and this record's looks 2,521–2,880. Calibrate its cutoff on 0.01–0.99, with ties going to the lowest.

**Declared in advance: a minimum in looks 0–2,520.** The minimum over looks 0–2,520 alone is EMA look 2,509 for seed 7 and 2,499 for seed 17. E0070 archived neither state, so neither can be scored. If the candidate's minimum lies in looks 0–2,520 on either seed:
- the record is not promotable and counts as a valid non-improvement;
- this record's own earliest EMA minimum over looks 2,521–2,880 is scored and reported descriptively.

Likewise, E0070's own selections (looks 2,851 and 2,864) lie in the replaced tail. They cannot be reproduced and are not gates.

**Control.** E0066 EMA, locked, scored on this host. These are H0001's host grids at `H0001/attempt-02/sarm/`:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Host grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed` | 2817 | 0.61 | 0.9557088660076261 | `8c97a26e730e9441ac87d061e3f00640372c43d0198f2dab1d86254ae4e7dafc` |
| 17 | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe` | 2837 | 0.59 | 0.9574747271835804 | `1db6966de0210d9342194c743879c8d72d61ad51b3bb9570858348c061bca4fb` |

The mean is 0.9565918, rounded. Assert the per-seed values exactly, and the mean only within 10⁻⁷.

**Registered secondary.** E0072 raw minus E0066 raw. E0072 raw is the earliest raw-NLL minimum over 2,881 looks, under the same rule for looks 0–2,520 (raw minima there: 2,366 for seed 7, 2,392 for seed 17). E0066 raw is taken at its locked values on H0001's host grids:

| Seed | Look | Cutoff | Checkpoint | F1 | Host grid |
| --- | ---: | ---: | --- | ---: | --- |
| 7 | 2697 | 0.54 | `c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a` | 0.9511707602068782 | `f6da3515c39187660ea250db2cc29b04fa1ea2f80c98da3feef07e5754847c66` |
| 17 | 2877 | 0.57 | `c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df` | 0.9545125095173717 | `cdb02def9f716aa2dcb7f1636966392ee59272a853c2d28dc9263b52439bccc6` |

**Truncation arm (validity gate).** It tests the splice:
- The spliced curves' looks 0–2,520 must equal E0070's sealed `ema_validation_curve.json` entries bitwise:
  - seed 7 file `3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33`;
  - seed 17 file `d9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0`.
- Selection restricted to those looks must give EMA looks 2,509 / 2,499 and raw looks 2,366 / 2,392 (seed 7 / 17). The coordinator computed these from the sealed curves.

No grid is scored for these looks, because their states are not archived.

**Matched reference: H0001's T arm**, from the sealed manifest `1bfb0d3a…`:

| Seed | T EMA look / cutoff / F1 | T EMA grid SHA-256 | T raw look / cutoff / F1 | T raw grid SHA-256 |
| --- | --- | --- | --- | --- |
| 7 | 2,851 / 0.52 / 0.9590470334514976 | `512ad9f0e64b50013e9f491b7632926162933d48d393781e277afb0276e0e072` | 2,848 / 0.54 / 0.957064519636333 | `a7909e5f8387b39f5f08baaaa23999f5e0f65805ae91ca3d42ab95af5114bf06` |
| 17 | 2,864 / 0.67 / 0.9589851787313819 | `b01d3c849d2f0b371c82c888d35f1e5b11888c77ef59bcbfd9c624a596aa7b6d` | 2,792 / 0.60 / 0.95594007615 | `bec8c12ed5704fc67e8ee1891a2ea5b5947ba5957e737a42cf060baeaeb54b88` |

The grids are `H0001/attempt-02/score/T_{ema,raw}_{seed}_grid.npy`.

**Descriptive contrasts.** They are never used for selection or promotion. All are graph-paired, use `default_rng(20261202)` with 10,000 resamples, and are reported with intervals, called resolved or unresolved. Each uses sealed grids verified against their manifests:
- **E0072 EMA − T EMA** (matched; the cool-down effect): each at its own look and cutoff, and at T's cutoffs.
- **E0072 EMA − E0070 EMA** (arm64, sealed grids): each at its own look and cutoff, next to H0001's T − E0070.
- **E0072 EMA − own raw**, against T's +0.002514 and E0070's +0.002729.
- **Common-cutoff primary:** E0072's selected EMA state at E0066's cutoffs (0.61 / 0.59) minus E0066 EMA.
- **End-of-budget dynamics**, for both seeds:
  - the EMA development-NLL least-squares slope over looks 2,640–2,880, in nats per 100,000 updates;
  - the number of looks between each seed's EMA-NLL minimum and the end;
  - the fixed-cutoff EMA F1 slopes over the same looks, per 10,000 updates, at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58).

  Report T's values, from its sealed curves, and E0070's (−0.73 / −0.69; 29 / 16) alongside.
- **NLL against T,** per look over looks 2,521–2,880, EMA and raw. Both runs are on the same host and stream, so the difference is the schedule's effect plus same-host noise; H0001 shows that the noise is small.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0072/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. Their paths name the old checkout; the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0072/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from H0001 attempt-02's committed sources in `experiments/H0001/attempt-02/`. They already restore E0070's 483,840 state on this host, gate the stream against E0070's archived trace, use `historical-shim/` for the five historical modules, and run the detached pipeline with the memory safeguard. The sources:

  | Source | SHA-256 |
  | --- | --- |
  | `h0001_base.py` | `8bfbf122…` |
  | `build_runner.py` | `50fc9d76…` |
  | `run_experiment.py` | `cb0c7210…` |
  | `h0001.py` | `de991a97…` |
  | `pipeline.py` | `abfc4ad2…` |
  | `seal.py` | `8b5834e1…` |
  | `verify_seal.py` | `e2c01bcd…` |

  Full digests are in H0001's [result](../H0001/result.md). For the diagnostics, ablations and threshold diagnostics, port the code from E0071's `analysis_extra.py` (`d63b80ae…`).

  **Changes:**
  - Add the rate schedule above, logging the lr per update.
  - Drop the S arm.
  - Change the control replay to compare against H0001's host grids bitwise.
  - Add the first-update gate, the truncation arm, the matched-reference contrasts and the descriptive outputs of this plan.
  - Write a resumable end state.
  - Use the archive `E0072/attempt-01/`.

  Generate no data. Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the inherited runner consumes must be verified against its digest as listed in E0071's plan and `manifest-digest-check.json`. List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `H0001/attempt-02/artifact-manifest.json` | `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810` |
  | `E0070/attempt-01/artifact-manifest.json` | `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2` |
  | `E0070/attempt-01/7/fit/resumable_state_483840.pt` | `55dd8567059ecdcdc38997a14135c14b7c3ba6230b2a811cefc8514c9380814b` |
  | `E0070/attempt-01/17/fit/resumable_state_483840.pt` | `1000199796412eb6df627a13e589c65a2ef963d7dcb56bc76e2379c0b203bd46` |
  | `E0070/attempt-01/7/fit/actual_update_trace.json` | `3263a1bfbbc210d8ba2dcd0416f290b1cf948d379361b168ab8eb307147ed8d1` |
  | `E0070/attempt-01/17/fit/actual_update_trace.json` | `2da6c72b5899ed11709e486e8170236cca2c73ff981fd785aa0126f4cfa25915` |
  | `E0070/attempt-01/7/fit/per_pass_orientation.json` | `098e6b5a52b81be795b1dc9f6445be1d92b57781e65e9257df547a40c19cb9a5` |
  | `E0070/attempt-01/17/fit/per_pass_orientation.json` | `f8d3ad5ab2be1f1a4347c000b1b275ae544ba34ef003aa1b6561078243049c09` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `E0071/attempt-01/artifact-manifest.json` | `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |

  The H0001 host grids, T grids and T curve files are listed in H0001's manifest, and E0070's curve files and checkpoints in E0070's. Confirm that every entry used matches.
- **Grid layout.** Grids are 64 × 99 (graphs × thresholds). Orient by shape, and save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process (as in H0001), with the two seeds as parallel processes. Use the same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

These are as in [batch 15](../../proposals/batch-15.md) and its amendments:
- **Gates are not relaxed.** Every check in this plan is implemented under a gating key. If any check cannot pass as written, stop before the fit with `preflight_failed` and report; the coordinator commits a plan amendment before any fit. Cross-host floating-point equalities are descriptive (amendment 1 item 3). They are listed as such below and are never gates.
- **Feasibility (coordinator).** Every gate is one of the following, with no ratio test:
  - an integer or file equality;
  - a same-host bitwise equality;
  - a bitwise comparison against a sealed host-produced file named here.

  The first-update gate compares two updates in one process at an identical lr of exactly 0.001.
- **Global RNG.** The runner restores the loaded global RNG, and the resume gate compares it bitwise as a gating key.
- **Nothing is deleted.** Nothing under the attempt directory is deleted, inherited code included. Probe files and resume-gate scratch states stay under `E0072/attempt-01/` and are sealed, and nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`.
- **Means and missing values.** Means are computed from exact per-seed values before rounding. Every "missing" or "not tabulated" claim is checked against the sealed keys.
- **Training-subset NLL.** Record raw and EMA NLL on the first 64 pool rows in original orientation and on the first 64 train-extra-03 rows (pool rows 6,144–6,207), every 12th look and at the selected looks. Exposure at E0072's end equals E0070's and T's: 2,160 and 720 presentations.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0066's cutoffs (0.61, 0.59), paired against E0066 on host scoring.
- **Fragility.** The fragility block applies if the primary lands within 1 SE of the 0.005 margin:
  - the jackknife minimum;
  - leave-k-out for k = 1, 2, 3, 5 (most and least favourable);
  - per-seed intervals;
  - both cross-fit conventions;
  - the median-unbiased conditional estimate.
- **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with both conventions (control locked and re-calibrated), for the primary and the raw secondary.
- **Caps.** 72 hours, with a run-stage deadline of 258,600 s (amendment 2), and 1 GiB of run artifacts. The pipeline terminates its children past the deadline and seals as `failed_sealed` with `last_error` "deadline".
- **Memory.** 64 GB of RAM (CYCLE.md safeguard).
  - The preflight measures each child's peak RSS and projects the parallel total. Above 48 GiB is a preflight failure. H0001 measured about 8.6–8.9 GiB per fit process.
  - The pipeline polls the total RSS at least every 30 s. Above 56 GiB it terminates the children and seals as `failed_sealed` with "memory cap".

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0072/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside the attempt directory (kept).
   - Set every `experiment_id` to E0072.
   - Scan the copied sources for the following, and fix or report each:
     - stale H0001 labels, other than intended references;
     - any clip value other than 1,000 in the candidate path;
     - any lr other than the schedule;
     - any reseeding or discarding of the loaded stream generator;
     - any S-arm code left in the path;
     - any use of `tempfile` or the system temporary directory, or any `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path in `smoke-test/` at a tiny budget: 768 updates from the loaded state, with the schedule's formula applied over those updates. This covers `pipeline.py`'s select, analyse, report and seal stages. Mark it `"non_evidential": true`, and gate its stream against the archived trace prefix.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0070's 483,840 state.
     - The file hashes to the digest above.
     - Its raw parameters hash to E0070's `raw_state_sha256_by_epoch[2520]`: seed 7 `3261aa837854de6eb192338b5eb4ffe9b1131d22601a506d220cd4373cb110d9`, seed 17 `6edba87061dc82765a8e6ba82a34ade9d2d798c90532dad6b6e978abf7ba0099`. This is a hash of stored tensors, so it does not depend on the host.
     - The update counter is 483,840 and `pass_idx` is 1,980. Every one of the 31 tensors has 483,840 Adam steps. The single group has lr 0.001, zero decay, betas (0.9, 0.999) and eps 10⁻⁸. Clip `max_norm` is 1,000.
     - After loading, the global RNG, the stream generator state, the permutation, the position and the pass counter equal the saved values bitwise.
     - **Descriptive, not a gate:** the host-evaluated look-2,520 NLLs minus E0070's curve. The sealed values are seed 7 EMA 28.659183502197266 and raw 31.34368133544922, seed 17 EMA 28.05587387084961 and raw 30.772008895874023. H0001 measured differences of about 10⁻⁵.
   - **Stream (integer).**
     - The batch indices and orientations of updates 483,841–552,960 are gated in two places:
       - they must equal entries 207,361–276,480 of E0070's archived `actual_update_trace.json` and the corresponding passes of `per_pass_orientation.json`;
       - they must equal the batch indices and orientations in H0001's T-arm `{seed}/fit/actual_update_trace.json`.

       The preflight checks the first pass. The post-fit check covers all 180 passes.
     - An independent generator from `manual_seed(20261215 + seed)`, advanced 540 segment passes, must match the loaded `order_state`, `perm`, `pos` and `pass_idx`.
   - **Schedule.**
     - `lr(483,841)` is exactly 0.001.
     - `lr(u)` strictly decreases.
     - `lr(552,960)` equals `0.001*(1/69120)`, computed by the same expression.
   - **First-update gate (same host).** From two independent loads of the same state, one update at the scheduled lr(483,841) and one at constant 0.001 must give bitwise-equal raw, EMA and Adam states.
   - **Resume equality (same host).** For each seed, compare 192 continuous scheduled updates against 96 + save + reload + 96. The scratch state goes under `E0072/attempt-01/preflight/`. The lr sequence, raw, EMA, Adam state, stream generator state, permutation, position, next-batch indices and **global RNG** must be bitwise equal, all under gating keys.
   - **Inherited same-host checks.** Frozen tensors, closure and input gates, dual checks and the optimizer gate.
   - **Control replay (same host).** Replay E0066's EMA and raw selected checkpoints at their locked cutoffs. The grids must equal H0001's host grids bitwise (digests above).
   - **Time projection.** H0001's parallel fit ran at 0.227 s per update, which projects 69,120 updates to 18,835 s at ×1.2. Re-project from this preflight and multiply by 1.2. If the result exceeds 258,600 s, stop and report.
   - **Memory projection.** Use the rule under Standing additions.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached. It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, polls memory, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Each seed runs once, continuously from the loaded state, for 69,120 Adam calls (updates 483,841–552,960) under the schedule, with a validation every 192 updates (looks 2,521–2,880).
   - Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record and the report, seal, and set `stage: "failed_sealed"`. Do not retry.
   - Save the EMA and raw states at the segment's selected looks, and the resumable end state at 552,960.
   - **Post-fit checks:**
     - the full stream gate above, over all 180 passes, and each pass covering all 12,288 rows once;
     - every tensor at 552,960 Adam steps;
     - the per-update lr log equal to the schedule on all 69,120 updates, with zero decay and `max_norm` 1,000;
     - the decoder bitwise frozen;
     - all values finite.
   - **Descriptive outputs:**
     - free F1 every 6th look, raw and EMA, at both curve cutoff pairs;
     - training loss and development NLL per look, with training loss split by original rows and train-extra-03 rows;
     - the training-subset NLLs;
     - the pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction;
     - the mean raw-to-EMA parameter distance per look;
     - the relative L2 distance of the end raw and EMA states from T's end state (`H0001/attempt-02/{seed}/fit/resumable_end_state.pt`: seed 7 `26248378…`, seed 17 `94ece1ec…`).
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over the 2,881 spliced looks under the rules above, and run the truncation arm.
   - Calibrate the cutoff of each selected tail state on 0.01–0.99.
   - Score E0066 EMA and raw at their locked cutoffs (the control replay). Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly. Read the results as co-adaptation.
   - Run the diagnostics as under Standing additions.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0072 EMA minus E0066 EMA on host grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, bootstrap SE, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0066 raw (registered), EMA minus own raw, and raw matched minus shuffled.
   - **Descriptive.** All contrasts and dynamics listed above, and the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top. It covers commands, paths, digests, runtime, bytes and peak memory, every gate, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest, and list the checkpoint and resumable-state SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception, write a failure record and the report, seal what exists, and set `stage: "failed_sealed"` with `last_error`. Never retry, and leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

A promotion resets the count to zero and makes E0072 the incumbent. Any other valid completion raises the count from five to six. That includes a numerically unstable fit and the declared case of a minimum in looks 0–2,520. For batch 15's closing rule (item 5), the cool-down enters Q15 if E0072 − T (the matched reference) has a positive mean with both seeds positive. E0072 is batch 15's second counted record.
