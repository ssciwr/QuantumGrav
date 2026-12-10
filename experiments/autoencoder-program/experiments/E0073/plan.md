# E0073 the continuation at rate 0.0005: E0070's end state resumed for updates 552,961–829,440 at Adam 0.0005

## Question and control

This is batch 15's third follow-up ([proposal](../../proposals/batch-15.md), item 3). It runs on the Intel host under amendments 1 and 2. E0071 continued E0070's lineage for updates 552,961–829,440 at constant Adam 0.001 and gained +0.004159 over E0066 (0.89 SE below the margin), with E0071 − E0070 +0.001537 (unresolved). Does the same continuation at half the rate, 0.0005, from the same state and on the same stream, improve free ordered cover-link F1? Expected: −0.001 to +0.002 over E0071, that is about +0.003 to +0.006 over E0066. The chance of qualifying is about 0.15–0.25.

**Control.** E0066's EMA states, the incumbent, scored on this host: H0001's host grids (amendment 1 item 2), as in E0072. The locked values are unchanged.

**Matched reference.** E0071 (arm64): the same start state, stream and budget at rate 0.001. E0073 − E0071 is descriptive. It contains the rate effect **and** the cross-host drift; report it next to H0001's host noise on a constant-rate tail (T − E0070 −0.000212 [−0.000524, 0.000019] at E0070's cutoffs). E0071's selected EMA states re-score bitwise on this host (H0001 S arm), so its grids are taken from H0001's host files.

**The change, relative to E0071.** Only the Adam rate on updates 552,961–829,440 changes, from 0.001 to 0.0005. Nothing else changes.

**How it is run.**
- Load E0070's resumable end state (update 552,960, look 2,880) and restore **everything** in it, as E0071 did:
  - raw and EMA parameters;
  - the Adam state (moments, step counts, `lr` 0.001);
  - the global RNG and the stream generator `order_state`;
  - the current permutation, the position and the pass counter.

  The loaded stream generator is kept, never discarded or reseeded.
- Assert the loaded `lr` is 0.001, then set the single parameter group's `lr` to 0.0005 once, before the first `optimizer.step()`. The coordinator checked on this host that `0.0005 == 0.001/2` in double precision and that `np.float32(0.0005) == np.float32(0.001)/2`.
- Run updates 552,961–829,440, with looks 2,881–4,320 every 192 updates.
- Everything else is E0071's recipe:
  - the model and its 31 tensors;
  - Adam betas (0.9, 0.999), eps 10⁻⁸ and no decay;
  - clip `max_norm` 1,000;
  - the loss, EMA 0.99 and the scoring rules.
- Looks 0–2,880 are E0070's sealed curve (which already carries E0065's looks 0–1,440), referenced by digest and not recomputed.

**Pool, stream and arithmetic** (E0071's, unchanged).
- **Pool.** E0070's 12,288 rows: rows 0–6,143 are E0065's pool in its row order, rows 6,144–12,287 train-extra-03 in E0054's order.
- **Stream.** The per-seed generator `manual_seed(20261215 + seed)`, with `randperm(12288)` per pass cut into 384 batches of 32. E0073 consumes stream passes 721–1,440 (global passes 2,161–2,880), exactly as E0071 did.
- **Segment.** 276,480 updates × 32 / 12,288 = 720 passes. Each graph is presented 720 times in the segment, 360 per orientation. Duals go on even global passes (2,162, …, 2,880); global pass 2,161 is original orientation.
- **Exposure at the end.** Each original pool graph has 2,880 presentations and each train-extra-03 graph 1,440, as at E0071's end.
- **Checkpoints.** Resumable states after updates 622,080 (segment pass 180), 725,760 (pass 450), 760,320 (pass 540, the start of the last 69,120 updates) and the end state at 829,440 (pass 720). All fall on pass and look boundaries and store `lr` 0.0005.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at the earliest EMA development-NLL minimum over all 4,321 looks: E0070's sealed looks 0–2,880 and this record's looks 2,881–4,320. Calibrate its cutoff on 0.01–0.99, with ties going to the lowest. If the minimum lies in looks 0–2,880, the candidate is E0070's selected EMA state (looks 2,851 / 2,864), scored by H0001's E0070 host grids, and E0073 − E0070 is identically zero; say so.

**Control.** E0066 EMA, locked, on H0001's host grids at `H0001/attempt-02/sarm/`:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Host grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed` | 2817 | 0.61 | 0.9557088660076261 | `8c97a26e730e9441ac87d061e3f00640372c43d0198f2dab1d86254ae4e7dafc` |
| 17 | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe` | 2837 | 0.59 | 0.9574747271835804 | `1db6966de0210d9342194c743879c8d72d61ad51b3bb9570858348c061bca4fb` |

The mean is 0.9565918, rounded. Assert the per-seed values exactly, and the mean only within 10⁻⁷.

**Registered secondary.** E0073 raw (the earliest raw-NLL minimum over 4,321 looks) minus E0066 raw at its locked values on H0001's host grids:

| Seed | Look | Cutoff | Checkpoint | F1 | Host grid |
| --- | ---: | ---: | --- | ---: | --- |
| 7 | 2697 | 0.54 | `c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a` | 0.9511707602068782 | `f6da3515c39187660ea250db2cc29b04fa1ea2f80c98da3feef07e5754847c66` |
| 17 | 2877 | 0.57 | `c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df` | 0.9545125095173717 | `cdb02def9f716aa2dcb7f1636966392ee59272a853c2d28dc9263b52439bccc6` |

**Truncation arm (validity gate).** Selection restricted to looks 0–2,880 must reproduce E0070's sealed selections (`selection_table` in E0070's `summary.json`):

| Seed | EMA look / cutoff / F1 / checkpoint | Raw look / cutoff / F1 / checkpoint |
| --- | --- | --- |
| 7 | 2,851 / 0.52 / 0.9590984946116805 / `23e7ff2e0fb84577cec640e939fb0afae377fbe414692da10cdd199f1ed80d1d` | 2,848 / 0.59 / 0.9569851886481047 / `8be0d48895293f8f727433b7e1606071d9d65ffcba822205c52d6fa7cce747f4` |
| 17 | 2,864 / 0.65 / 0.9593289168551564 / `802f8c5d07fee603e7494046a6ea58d45fb805b8354cad234e8148d13b143aed` | 2,792 / 0.59 / 0.9559844937175512 / `96d5e776c476a04a80dd490d116a522a6b2db3a6231eabf35e88fb5b887394e2` |

- The selections come from E0070's sealed curve files (seed 7 `3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33`, seed 17 `d9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0`).
- The grids are re-scored on this host from E0070's sealed checkpoints and must equal H0001's host grids bitwise (a same-host gate): EMA seed 7 `cb0b06e49c71861a7cb2a3d9fbe93cd1fa764bb5e500fab6f838376c996f2d5c`, seed 17 `b5a9b4b65a8699f2e1241dd26650296ed7669c0d114e9b2779260eb72a313812`; raw seed 7 `d6f30fd52b333c4bf5fe8cb99c15b781042a4d672652eda3cb8678551c1dda7e`, seed 17 `60c9e9339e9b5633982d134354bcf64cff4184fe122d042610f7031e2a9eb400`.
- **Descriptive, not a gate:** equality with E0070's arm64 grids. H0001 found all four bitwise equal.

**Matched reference: E0071** (manifest `73c0af6e…`), each seed's selected states:

| Seed | E0071 EMA look / cutoff / F1 / checkpoint | EMA host grid (H0001) | E0071 raw look / cutoff / F1 | Raw host grid (H0001) |
| --- | --- | --- | --- | --- |
| 7 | 3,883 / 0.61 / 0.9608681 / `f2cc11a0bec31c98594821c739c4dfcd1944706b3c52a9d4db01be4ba93e1392` | `3123ef677b1e15cfb3afeddcd9d6c81745359de9f423595c81f98111d3dc2c91` | 4,074 / 0.56 / 0.9585480 | `8483d27cf4d5d2485888bbfe7e259b51a815dbd21c4570715c35e09600a09fb1` |
| 17 | 4,243 / 0.61 / 0.9606333 / `dea5936596137992ee6871b2119a06634c88b00b1159be4ce885df4c0e76c502` | `04373bc874ec090f8315244376c39e5e9eb1e041f74d93a06aa06537e9b8dabc` | 4,257 / 0.56 / 0.9592964 | `918e4c9b95f72ad05c8aa809b16b178ec199ee51b5d9a4bd9c79682b87d03120` |

Take exact per-seed F1 values from E0071's sealed `summary.json`; the rounded values above are not equality targets. E0071's curve files are seed 7 `8812d19f21c28f6225b3b61b5a63f35e313119330157ab90bd62c6425a26d14d` and seed 17 `b4108316f6281dd571fff018d6e7907c883c354ed8fde60a82cc965e7d62c0e7`.

**Descriptive contrasts.** They are never used for selection or promotion. All are graph-paired, use `default_rng(20261202)` with 10,000 resamples, and are reported with intervals, called resolved or unresolved. Each uses sealed grids verified against their manifests:
- **E0073 EMA − E0071 EMA** (matched; rate 0.0005 against 0.001, plus host drift): each at its own look and cutoff, and at E0071's cutoffs (0.61 / 0.61). Report H0001's T − E0070 alongside.
- **E0073 EMA − E0070 EMA** (the third segment at 0.0005 against none), each at its own look and cutoff.
- **E0073 EMA − own raw**, against E0071's +0.001829.
- **Common-cutoff primary:** E0073's selected EMA state at E0066's cutoffs (0.61 / 0.59) minus E0066 EMA.
- **End-of-budget dynamics**, for both seeds:
  - the EMA development-NLL least-squares slope over looks 4,080–4,320, in nats per 100,000 updates;
  - the number of looks between each seed's EMA-NLL minimum and the end;
  - the fixed-cutoff EMA F1 slopes over the same looks, per 10,000 updates, at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58).

  Report E0071's values, recomputed from its sealed curves, alongside (its result: −0.26 / −0.43; 437 / 77 looks).
- **NLL against E0071,** per look over looks 2,881–4,320, EMA and raw: mean, largest difference, last look, and the minimum of each curve with its look. This mixes the rate effect with cross-host drift; say so.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0073/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. Their paths name the old checkout; the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0073/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0072's committed sources in `experiments/E0072/`, which already run on this host: they use `H0001/attempt-02/historical-shim/` for the five historical modules, replay the control against H0001's host grids, carry the `LR_SCHED` hook and the per-update lr log, splice a sealed curve with a new segment, and run the detached pipeline with the memory safeguard and the deadline.

  | Source | SHA-256 |
  | --- | --- |
  | `e0072_base.py` | `5cec12867d38ddf79974ef8d8c41bc2bb5fd15ad839e4ac6cddd035a0eeb2069` |
  | `build_runner.py` | `5d615c8313c7c7808ff3d32dc9b454fea0616056f42841419b0d21f0b4ecc17a` |
  | `run_experiment.py` | `74f7b008dd6aa9ca28dbcd6960725df9e90072b7b684edbab0f07df9e9c3e76b` |
  | `e0072.py` | `5e2d770363a602142ee623bda00c67d00b7300869fcebeccd9cfbab3dda446d2` |
  | `analysis_extra.py` | `aa747bc7fd05c3a7e40dc7851f2b94a351bfe69df245d59810eb0e423f8cab7c` |
  | `pipeline.py` | `0977a9d05c0ea4d5b031242a231861d0f9dbea67f85beb129991f84c4294743a` |
  | `seal.py` | `ddb522500a0448a09593d894907af1ef82626d7644d1b9ce4203de6a693b32c2` |
  | `verify_seal.py` | `b8f8351db3eac545fa703f5cd89a2a4a24463a7776fc7b42f45e2f5600b9e4d5` |

  The runner's loaded-state keys are E0071's (552,960 / 2,880 / 2,160 / 720); E0072 substituted its own constants, so E0073 restores E0071's. E0071's committed sources (`experiments/E0071/`) are the reference for the 4,321-look splice, the resumable states and the independent stream regeneration.

  **Changes:**
  - Load E0070's end state instead of its 483,840 state; restore E0071's start constants (update 552,960, look 2,880, `pass_idx` 2,160, stream pass 720).
  - Replace the schedule with the constant rate 0.0005, set once after the lr assertion; keep the per-update lr log.
  - Replace the first-update gate with the rate-ratio gate below.
  - Gate the stream against E0071's archived trace and an independent regeneration (below); drop the gates against E0070's 483,840 trace and H0001's T trace.
  - Point the truncation arm at E0070's looks 0–2,880 and H0001's E0070 host grids.
  - Replace E0072's matched-reference contrasts with this plan's.
  - Save the four resumable states.
  - Use the archive `E0073/attempt-01/`.

  Generate no data. Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the inherited runner consumes must be verified against its digest as listed in E0072's `manifest-digest-check.json` (32 rows). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0070/attempt-01/artifact-manifest.json` | `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2` |
  | `E0070/attempt-01/7/fit/resumable_end_state.pt` | `6c76f5ea42f3eddefc829dd9eeb3fcfddadb24ec2c0391883d99418cfb6c5ff3` |
  | `E0070/attempt-01/17/fit/resumable_end_state.pt` | `a506d69c260be96b5239f43197bbefd636270b4e9c23b4238593f584ad4da73e` |
  | `E0071/attempt-01/artifact-manifest.json` | `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426` |
  | `E0071/attempt-01/7/fit/actual_update_trace.json` | `5a8e04d9f08b50364f26caf7394d3f1f2748b2a55fd1b2bd452db2f52b9f9eb3` |
  | `E0071/attempt-01/17/fit/actual_update_trace.json` | `b1fa3c544b4e3e41540b4b40b4bebaa4aa9e6171e3dcb95c0b447eb08881c768` |
  | `E0071/attempt-01/7/fit/per_pass_orientation.json` | `0a77877c0fcb6b953fbb8b8ee09291028a46666a151da625d8ae2a151f5f5261` |
  | `E0071/attempt-01/17/fit/per_pass_orientation.json` | `77b5284cb31b492b4aecbb312e013fdc7a238e831bdfc7f3c8df96593678f97b` |
  | `H0001/attempt-02/artifact-manifest.json` | `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810` |
  | `E0072/attempt-01/artifact-manifest.json` | `4efdd95eebf3e29ed0eed7d9c94aeb5cee8115a5725deac17f481953fbfefa74` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |

  E0070's selected checkpoints and curve files are listed in E0070's manifest; E0071's checkpoints, curves and grids in E0071's; the H0001 host grids in H0001's. Confirm that every entry used matches. E0072's archive is not consumed; its manifest is listed only because its sources are the base.
- **Grid layout.** Grids are 64 × 99 (graphs × thresholds). Orient by shape, and save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process, with the two seeds as parallel processes. Use the same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

These are as in [batch 15](../../proposals/batch-15.md) and its amendments:
- **Gates are not relaxed.** Every check in this plan is implemented under a gating key. If any check cannot pass as written, stop before the fit with `preflight_failed` and report; the coordinator commits a plan amendment before any fit. Cross-host floating-point equalities are descriptive (amendment 1 item 3); they are listed as such below and are never gates.
- **Feasibility (coordinator).** Every gate is an integer or file equality, a same-host bitwise equality, a bitwise comparison against a sealed host-produced file named here, or the one ratio test below, whose bound is derived there.
- **Global RNG.** The runner restores the loaded global RNG, and the resume gate compares it bitwise as a gating key.
- **Nothing is deleted.** Nothing under the attempt directory is deleted, inherited code included. Probe files and resume-gate scratch states stay under `E0073/attempt-01/` and are sealed, and nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`.
- **Means and missing values.** Means are computed from exact per-seed values before rounding. Every "missing" or "not tabulated" claim is checked against the sealed keys.
- **Training-subset NLL.** Record raw and EMA NLL on the first 64 pool rows in original orientation and on the first 64 train-extra-03 rows (pool rows 6,144–6,207), every 12th look **and at the selected looks** (E0072 tabulated only the 12-look grid). Exposure at E0073's end equals E0071's: 2,880 and 1,440 presentations.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0066's cutoffs (0.61, 0.59), paired against E0066 on host scoring. Report the pooled taxonomy counts in `worker-report.md`.
- **Fragility.** The fragility block applies if the primary lands within 1 SE of the 0.005 margin:
  - the jackknife minimum;
  - leave-k-out for k = 1, 2, 3, 5 (most and least favourable);
  - per-seed intervals;
  - both cross-fit conventions;
  - the median-unbiased conditional estimate.
- **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with both conventions (control locked and re-calibrated), for the primary and the raw secondary.
- **Caps.** 72 hours, with a run-stage deadline of 258,600 s (amendment 2), and 1 GiB of run artifacts. The pipeline terminates its children past the deadline and seals as `failed_sealed` with `last_error` "deadline".
- **Memory.** 64 GB of RAM (CYCLE.md safeguard).
  - The preflight measures each child's peak RSS and projects the parallel total. Above 48 GiB is a preflight failure. E0072 measured about 9.0 GiB per fit process and 17.5 GiB in total.
  - The pipeline polls the total RSS at least every 30 s. Above 56 GiB it terminates the children and seals as `failed_sealed` with "memory cap".

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0073/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside the attempt directory (kept).
   - Set every `experiment_id` to E0073.
   - Scan the copied sources for the following, and fix or report each:
     - stale E0072 labels, other than intended references;
     - any clip value other than 1,000 in the candidate path;
     - any rate other than 0.0005 in the training path after the lr assertion, and any schedule left active;
     - any reseeding or discarding of the loaded stream generator;
     - any gate against E0070's 483,840 trace or H0001's T trace left in the path;
     - any use of `tempfile` or the system temporary directory, or any `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path in `smoke-test/` at a tiny budget: 768 updates (two passes) from E0070's end state at 0.0005. This covers `pipeline.py`'s select, analyse, report and seal stages. Mark it `"non_evidential": true`, and gate its stream against the prefix of E0071's archived trace.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0070's end state.
     - The file hashes to the digest above.
     - Its raw parameters hash to E0070's `raw_state_sha256_by_epoch[2880]`: seed 7 `1f4491d7e34431c2ea1266d809c38368ea5a7f3a6dc0693f2f7cf69059c11bd1`, seed 17 `6f3e907344a7ebc013bb958e46c6763d4b95a3c8261833c7e2efc230ad50c8d3`. This is a hash of stored tensors, so it does not depend on the host.
     - The update counter is 552,960, `looks_done` 2,881, `ema_updates` 552,960, `pass_idx` 2,160, `pos` 384. Every one of the 31 tensors has 552,960 Adam steps. The single group has lr 0.001 as loaded, zero decay, betas (0.9, 0.999) and eps 10⁻⁸. Clip `max_norm` is 1,000.
     - After loading, the global RNG, the stream generator state, the permutation, the position and the pass counter equal the saved values bitwise.
     - **Descriptive, not a gate:** the host-evaluated look-2,880 NLLs minus E0070's curve. The sealed values are seed 7 EMA 27.927650451660156 and raw 31.33966636657715, seed 17 EMA 27.678232192993164 and raw 29.703018188476562.
   - **Pool.** Rows 0–12,287 equal E0070's loaded pool (same loader, train-extra-03 files matching their manifest); the dual of each row is its flipped, transposed original.
   - **Stream (integer).**
     - The batch indices and orientations of updates 552,961–829,440 must equal E0071's archived `actual_update_trace.json` (`first_update` 552,961, 276,480 batches) and `per_pass_orientation.json`, and an independent regeneration of stream passes 721–1,440 from a fresh `manual_seed(20261215 + seed)` advanced 720 passes. The preflight checks the first pass; the post-fit check covers all 720 passes.
     - The independent generator, advanced 720 passes, must match the loaded `order_state`; its 720th permutation must equal the loaded `perm`; the first 32 entries of pass 721 must equal the saved `next_batch_indices`. Global pass 2,161 is original orientation and 2,162 dual.
   - **Rate.** After the assertion the group's `lr` is exactly 0.0005, and `0.0005 == 0.001/2` holds in double precision.
   - **Rate-ratio gate (same host).** From two independent loads of the same state, run one update on the same batch, one at lr 0.0005 and one at lr 0.001. Gate on:
     - the Adam `exp_avg`, `exp_avg_sq` and step counts bitwise equal between the two (they do not depend on the rate);
     - for every element of the 31 raw tensors, with p₀ the loaded value, Δₕ = p(0.0005) − p₀ and Δ_f = p(0.001) − p₀ computed in float64 from the float32 values: |Δₕ − 0.5 Δ_f| ≤ 10⁻⁵ |Δ_f| + ulp₃₂(p₀), where ulp₃₂(p₀) is `np.spacing(np.float32(|p₀|))`. Report the largest ratio of the left side to the bound.

     **Feasibility.** In torch 2.2.2's single-tensor CPU Adam path, the step is `addcdiv_(exp_avg, denom, value=-lr/bias_correction1)`. Halving the rate halves the step value exactly (a power-of-two scale), so the two updates differ only in the float32 rounding of p₀ + step. Each rounding is at most half an ulp of the result, which is below 2⁻²⁴(|p₀| + |Δ|). The total error is therefore below 0.75 ulp₃₂(p₀) + 2·10⁻⁷ |Δ_f|, inside the bound. If the inherited Adam path is not the single-tensor one, record which path runs and keep the same bound.
   - **Resume equality (same host).** For each seed, compare 192 continuous updates at 0.0005 against 96 + save + reload + 96. The scratch state goes under `E0073/attempt-01/preflight/`. The lr, raw, EMA, Adam state, stream generator state, permutation, position, next-batch indices and **global RNG** must be bitwise equal, all under gating keys.
   - **Inherited same-host checks.** Frozen tensors, closure and input gates, dual checks and the optimizer gate.
   - **Control replay (same host).** Replay E0066's EMA and raw selected checkpoints at their locked cutoffs. The grids must equal H0001's host grids bitwise (digests above).
   - **Truncation-arm grids (same host).** Re-score E0070's four selected checkpoints; the grids must equal H0001's E0070 host grids bitwise (digests above).
   - **Time projection.** E0072's parallel fit ran at 0.258 and 0.278 s per update including looks. At 0.278 s, 276,480 updates take 76,861 s, or 92,233 s (25.6 h) at ×1.2. Re-project from the smoke test and preflight and multiply by 1.2. If the result exceeds 258,600 s, stop and report.
   - **Memory projection.** Use the rule under Standing additions.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached. It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, polls memory, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Each seed runs once, continuously from the loaded state, for 276,480 Adam calls (updates 552,961–829,440) at 0.0005, with a validation every 192 updates (looks 2,881–4,320).
   - Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record and the report, seal, and set `stage: "failed_sealed"`. Do not retry.
   - Save the EMA and raw states at the segment's selected looks, the resumable states at 622,080, 725,760 and 760,320, and the end state at 829,440.
   - **Post-fit checks:**
     - the full stream gate above, over all 720 passes, each pass covering all 12,288 rows once, with duals exactly on even global passes 2,162–2,880;
     - every tensor at 829,440 Adam steps;
     - the per-update lr log equal to 0.0005 on all 276,480 updates, with zero decay and `max_norm` 1,000;
     - the decoder bitwise frozen;
     - all values finite.
   - **Descriptive outputs:**
     - free F1 every 6th look, raw and EMA, at both curve cutoff pairs;
     - training loss and development NLL per look, with training loss split by original rows and train-extra-03 rows;
     - the training-subset NLLs;
     - the pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction;
     - the mean raw-to-EMA parameter distance per look;
     - the relative L2 distance of the end raw and EMA states from E0071's end state (`E0071/attempt-01/{seed}/fit/resumable_end_state.pt`: seed 7 `d3a895ba…`, seed 17 `c1eb42ec…`).
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over the 4,321 spliced looks under the rules above, and run the truncation arm.
   - Calibrate the cutoff of each selected state on 0.01–0.99.
   - Score E0066 EMA and raw at their locked cutoffs (the control replay). Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly. Read the results as co-adaptation.
   - Run the diagnostics as under Standing additions.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0073 EMA minus E0066 EMA on host grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, bootstrap SE, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0066 raw (registered), EMA minus own raw, and raw matched minus shuffled.
   - **Descriptive.** All contrasts and dynamics listed above, and the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top. It covers commands, paths, digests, runtime, bytes and peak memory, every gate, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest, and list the checkpoint and resumable-state SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception, write a failure record and the report, seal what exists, and set `stage: "failed_sealed"` with `last_error`. Never retry, and leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

A promotion resets the count to zero and makes E0073 the incumbent. Any other valid completion raises the count from six to seven, a numerically unstable fit and a selection in looks 0–2,880 included. For batch 15's closing rule (item 5), rate 0.0005 enters Q15 if E0073 − E0071 (the matched reference) has a positive mean with both seeds positive; the record states that this contrast includes cross-host drift. E0073 is batch 15's third counted record.
