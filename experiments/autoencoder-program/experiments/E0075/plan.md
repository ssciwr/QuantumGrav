# E0075 linear cool-down on the incumbent: E0073's 760,320 state, updates 760,321–829,440 with the rate decayed linearly from 0.0005 to zero

## Question and control

This is batch 15's fifth record and its registered closing rule ([proposal](../../proposals/batch-15.md), item 5). It runs on the Intel host under amendments 1 and 2.

**Which branch of item 5.** E0071 − E0070 was positive with both seeds positive, so item 5's "otherwise" branch applies. E0073 was promoted, so the base B is the incumbent, E0073. Q15 is the set of factors among E0072–E0074 that were not promoted and whose contrast against their matched reference had a positive mean with both seeds positive:
- the cool-down (E0072 − T +0.001116, both seeds positive) is in Q15;
- rate 0.0005 was promoted (E0073), so it is part of B, not a Q15 factor;
- the 6,144 lineage is not in Q15 (E0074 − E0071 −0.000861, seeds split).

So Q15 = {cool-down}: resume B's state at the start of its last 69,120 updates and decay the rate linearly to zero. The batch-15 review is asked to confirm this reading.

Does decaying the rate linearly to zero over E0073's last 69,120 updates, from the same state and on the same stream, improve free ordered cover-link F1? Expected: 0 to +0.001 over E0073 (E0072's cool-down at twice the rate gave +0.0011 over its constant-rate tail, unresolved; at 0.0005 the raw iterate is already close to the EMA, EMA − own raw +0.0010 in E0073). The chance of qualifying, which needs +0.005 over E0073 itself, is below 0.02.

**Control and matched reference: E0073 EMA**, the incumbent. E0073 ran on this host, so its sealed attempt-02 grids are native host grids. It is also the matched reference: the same host, start state and stream, at constant rate 0.0005. The primary is therefore itself the cool-down effect.

**The change, relative to E0073.** Only the rate on updates 760,321–829,440 changes:

lr(u) = 0.0005 × ((829,441 − u) / 69,120)

The cool-down starts from the rate B ran at (E0073's constant 0.0005), as E0072's started from E0070's 0.001. The expression is evaluated in Python double precision in exactly this form: the ratio first, then the product. Set it on the single parameter group before each `optimizer.step()`.
- At u = 760,321 the ratio is exactly 1.0, so lr is exactly 0.0005. The coordinator checked `0.0005*((829441-760321)/69120) == 0.0005` with `QuantumGravPy/.venv-intel/bin/python`.
- At u = 829,440 the rate is 7.233796296296296e-09, equal to `0.0005*(1/69120)`.
- The rate never reaches zero, and no other setting changes.

**How it is run.**
- Load E0073's resumable state at update 760,320 (look 3,960) and restore **everything** in it, as E0073 did for E0070's end state:
  - raw and EMA parameters, `ema_pending` and `ema_updates`;
  - the Adam state (moments, step counts, `lr` 0.0005);
  - the global RNG (`global_rng_state`) and the stream generator `order_state`;
  - the current permutation, the position, the pass counter, the next-batch indices, `looks_done` and `seen`.
- Assert the loaded `lr` is 0.0005; the schedule then sets it per update.
- Run updates 760,321–829,440, with looks 3,961–4,320 every 192 updates.
- Everything else is E0073's recipe:
  - the model and its 31 tensors;
  - Adam betas (0.9, 0.999), eps 10⁻⁸ and no decay;
  - clip `max_norm` 1,000;
  - the loss, EMA 0.99 and the scoring rules.
- Looks 0–2,880 are E0070's sealed curve and looks 2,881–3,960 E0073's sealed curve, referenced by digest and not recomputed.

**Pool, stream and arithmetic** (E0073's, unchanged).
- **Pool.** E0070's 12,288 rows: rows 0–6,143 are E0065's pool in its row order, rows 6,144–12,287 train-extra-03 in E0054's order.
- **Stream.** The per-seed generator `manual_seed(20261215 + seed)`, with `randperm(12288)` per pass cut into 384 batches of 32. E0075 consumes stream passes 1,261–1,440 (global passes 2,701–2,880), exactly as E0073 and E0071 did.
- **Segment.** 69,120 updates × 32 / 12,288 = 180 passes. Each graph is presented 180 times in the segment, 90 per orientation. Duals go on even global passes (2,702, …, 2,880); global pass 2,701 is original orientation.
- **Exposure at the end.** Each original pool graph has 2,880 presentations and each train-extra-03 graph 1,440, as at E0073's end.
- **State position (checked by the coordinator on this host for both seeds).** The loaded state has `updates` 760,320, `pass_idx` 2,700, `pos` 384, `looks_done` 3,961, `stream` "E0071", Adam lr 0.0005 and 760,320 steps on all 31 tensors. A fresh `torch.Generator().manual_seed(20261215 + seed)` advanced 1,260 `randperm(12288)` passes reproduces the loaded `order_state` and `perm` bitwise; the first 32 entries of its pass 1,261 equal the saved `next_batch_indices` and entry 207,361 of E0073's archived trace.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at the earliest EMA development-NLL minimum over all 4,321 looks: E0070's sealed looks 0–2,880, E0073's sealed looks 2,881–3,960 and this record's looks 3,961–4,320. Calibrate its cutoff on 0.01–0.99, with ties going to the lowest.

**Declared in advance: a minimum in looks 0–3,960.** The minimum over looks 0–3,960 alone is EMA look 3,883 for seed 7 and 3,899 for seed 17. E0073 archived neither EMA state, so neither can be scored. If the candidate's minimum lies in looks 0–3,960 on either seed:
- the record is not promotable and counts as a valid non-improvement;
- this record's own earliest EMA minimum over looks 3,961–4,320 is scored and reported descriptively.

E0073's own selections (EMA looks 4,312 and 4,288; raw 4,208 and 4,124) lie in the replaced tail. They are the control, scored from E0073's sealed grids; they are not reproduced and are not gates.

**Control.** E0073 EMA, locked, from its sealed attempt-02 grids at `E0073/attempt-02/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Host grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323` | 4312 | 0.62 | 0.9615831710398197 | `393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f` |
| 17 | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7` | 4288 | 0.60 | 0.9624798679724336 | `95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c` |

The mean is 0.9620315, rounded. Assert the per-seed values exactly, and the mean only within 10⁻⁷.

**Registered secondary.** E0075 raw minus E0073 raw. E0075 raw is the earliest raw-NLL minimum over 4,321 looks, under the same rule for looks 0–3,960 (raw minima there: 3,780 for seed 7, 3,511 for seed 17). E0073 raw is taken at its locked values:

| Seed | Look | Cutoff | Checkpoint | F1 | Host grid |
| --- | ---: | ---: | --- | ---: | --- |
| 7 | 4208 | 0.57 | `461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918` | 0.9602280724793673 | `21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3` |
| 17 | 4124 | 0.54 | `871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5` | 0.9618641920387745 | `7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b` |

**Truncation arm (validity gate).** It tests the splice:
- The spliced curves' looks 0–2,880 must equal E0070's sealed `ema_validation_curve.json` entries bitwise (seed 7 file `3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33`, seed 17 `d9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0`), and looks 2,881–3,960 must equal E0073's sealed `E0073/attempt-02/{seed}/fit/ema_validation_curve.json` entries 0–1,079 bitwise (seed 7 `aa4d9f0e516ae413b3515f91fb2272eb4ca5f5aa6e5ca3ea406726c8b176d410`, seed 17 `ae918c709b69635e77470d1898374f632afc6cef33456628a9d18a881b5be8e6`), for the EMA and raw NLLs and the raw hashes. E0073's `spliced_curves.json` (seed 7 `2ae321d0…`, seed 17 `126e2d7f…`) holds the same values for looks 0–3,960 and may be used as a cross-check.
- Selection restricted to looks 0–3,960 must give EMA looks 3,883 / 3,899 and raw looks 3,780 / 3,511 (seed 7 / 17). The coordinator computed these from the sealed curves.

No grid is scored for these looks.

**Descriptive contrasts.** They are never used for selection or promotion. All are graph-paired, use `default_rng(20261202)` with 10,000 resamples, and are reported with intervals, called resolved or unresolved. Each uses sealed grids verified against their manifests:
- **Common-cutoff primary:** E0075's selected EMA state at E0073's cutoffs (0.62 / 0.60) minus E0073 EMA.
- **E0075 EMA − own raw**, against E0073's +0.000985.
- **E0075 EMA − E0071 EMA** on H0001's host grids (`H0001/attempt-02/sarm/E0071_ema_{seed}_host_grid.npy`, cutoffs 0.61 / 0.61), each at its own look and cutoff, next to H0001's T − E0070 (−0.000212 [−0.000524, 0.000019]); it includes cross-host drift and the rate and schedule effects together.
- **End-of-budget dynamics**, for both seeds:
  - the EMA development-NLL least-squares slope over looks 4,080–4,320, in nats per 100,000 updates;
  - the number of looks between each seed's EMA-NLL minimum and the end;
  - the fixed-cutoff EMA F1 slopes over the same looks, per 10,000 updates, at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58).

  Report E0073's values alongside (EMA-NLL slopes −0.33 and −0.31; minima 8 and 32 looks before the end; recompute its F1 slopes from its sealed curves).
- **NLL against E0073,** per look over looks 3,961–4,320, EMA and raw: mean, largest difference, last look, and each curve's minimum with its look. Both runs are on the same host and stream from the same state, so the difference is the schedule's effect plus same-host noise; H0001 shows that the noise is small.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0075/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. Their paths name the old checkout; the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0075/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0073 attempt-02's committed sources in `experiments/E0073/attempt-02/` (not the untracked attempt-01 files in `experiments/E0073/*.py`). They already restore a resumed state of this lineage on this host, gate the stream against E0071's archived trace, splice curves over 4,321 looks, replay a host control, use H0001's `historical-shim/` for the five historical modules, and run the detached pipeline with the memory safeguard. The sources:

  | Source | SHA-256 |
  | --- | --- |
  | `e0073_base.py` | `a98729f8a0d7362e20842614ba4c64e6357469dfe35efb77f95b7b26374fc81d` |
  | `build_runner.py` | `d7ce887461a5a0fdfd128f0f2cb33038e575423a9ce066de8869cc4102db0c9b` |
  | `run_experiment.py` | `2cbc788f2b87a4d6df5d65a4019d7e12d5cae203f1c2e5c1dcc454721ae5d3dc` |
  | `e0073.py` | `5394c543a982245416bfb0717e635ca811b5f2676e3b8b770193a1bccdf0194e` |
  | `analysis_extra.py` | `5ed5f1847a4f11746fbfc7530a5ae8a5b5eb04d113aa31c2d8a49eef59bd7d56` |
  | `pipeline.py` | `93d3776d2337aa9d6991636d15b4721cf9c07df7b60cda61cfc3fd0313bdcf80` |
  | `seal.py` | `e354cfbdd83b7fc6f675851691d2c95db2c89cc99b9ffc87b69b085b69841c32` |
  | `verify_seal.py` | `83b48fee48367cd842f80dde02fefbc4210b1eccdec1e9acb9d6ab08be97f34a` |

  E0072's committed sources (`experiments/E0072/`) are the reference for the per-update schedule hook and the first-update gate; E0074's committed sources (`experiments/E0074/`) for scoring E0073 as a host control from its attempt-02 grids.

  **Changes:**
  - Replace E0073's constant-rate switch with the schedule above, logging the lr per update.
  - Load E0073's 760,320 state instead of E0070's end state; run 69,120 updates with looks 3,961–4,320.
  - Splice curves from three sources (E0070 0–2,880, E0073 2,881–3,960, own 3,961–4,320).
  - Change the control to E0073 EMA and raw and the control replay to compare against E0073's attempt-02 grids bitwise.
  - Add the first-update gate, the truncation arm and the descriptive outputs of this plan.
  - Write a resumable end state.
  - Use the archive `E0075/attempt-01/`.

  Generate no data. Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the inherited runner consumes must be verified against its digest as listed in E0073's `manifest-digest-check.json` (`E0073/attempt-02/`, 32 rows). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0073/attempt-02/artifact-manifest.json` | `f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7` |
  | `E0073/attempt-02/7/fit/resumable_state_760320.pt` | `ad08bc37a8eb4a771a81adc03c63f22d70986718ec9387b396c3a769117cfdc3` |
  | `E0073/attempt-02/17/fit/resumable_state_760320.pt` | `f234c3d1dac6e684c6617307c390c53c960915148177bef287e4aa2a1c31a959` |
  | `E0073/attempt-02/7/fit/actual_update_trace.json` | `a5495a5bb2687c17cd681f8f0a31bd5ffae72eb99ebbb7459b7295eb4b4553a0` |
  | `E0073/attempt-02/17/fit/actual_update_trace.json` | `a21e40f098fe380de1ee0694e61552143947c4b9a6a42ab53d6704b0cc68b5f3` |
  | `E0071/attempt-01/artifact-manifest.json` | `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426` |
  | `E0071/attempt-01/7/fit/actual_update_trace.json` | `5a8e04d9f08b50364f26caf7394d3f1f2748b2a55fd1b2bd452db2f52b9f9eb3` |
  | `E0071/attempt-01/17/fit/actual_update_trace.json` | `b1fa3c544b4e3e41540b4b40b4bebaa4aa9e6171e3dcb95c0b447eb08881c768` |
  | `E0071/attempt-01/7/fit/per_pass_orientation.json` | `0a77877c0fcb6b953fbb8b8ee09291028a46666a151da625d8ae2a151f5f5261` |
  | `E0071/attempt-01/17/fit/per_pass_orientation.json` | `77b5284cb31b492b4aecbb312e013fdc7a238e831bdfc7f3c8df96593678f97b` |
  | `E0070/attempt-01/artifact-manifest.json` | `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2` |
  | `H0001/attempt-02/artifact-manifest.json` | `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |

  E0073's selected checkpoints, curve files, grids and end states are listed in E0073's manifest; E0070's curve files in E0070's; E0071's host grids in H0001's. Confirm that every entry used matches.
- **Grid layout.** Grids are 64 × 99 (graphs × thresholds). Orient by shape, and save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process, with the two seeds as parallel processes. Use the same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

These are as in [batch 15](../../proposals/batch-15.md) and its amendments:
- **Gates are not relaxed.** Every check in this plan is implemented under a gating key. If any check cannot pass as written, stop before the fit with `preflight_failed` and report; the coordinator commits a plan amendment before any fit. Cross-host floating-point equalities are descriptive (amendment 1 item 3). This record's start state, control and stream reference were all produced on this host.
- **Feasibility (coordinator).** Every gate is an integer or file equality, a same-host bitwise equality, or a bitwise comparison against a sealed host-produced file named here (E0073's grids and curves). The stream regeneration and the loaded state's counters were checked on this host (above). The first-update gate compares two updates in one process at an identical lr of exactly 0.0005; no ratio test is registered.
- **Global RNG.** The runner restores the loaded global RNG, and the resume gate compares it bitwise as a gating key.
- **Nothing is deleted.** Nothing under the attempt directory is deleted, inherited code included. Probe files and resume-gate scratch states stay under `E0075/attempt-01/` and are sealed, and nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`.
- **Means and missing values.** Means are computed from exact per-seed values before rounding. Every "missing" or "not tabulated" claim is checked against the sealed keys.
- **Training-subset NLL.** Record raw and EMA NLL on the first 64 pool rows in original orientation and on the first 64 train-extra-03 rows (pool rows 6,144–6,207), every 12th look **and at the selected looks**, with the presentation counts at each selected look. Exposure at E0075's end equals E0073's: 2,880 and 1,440 presentations.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0073's cutoffs (0.62, 0.60), paired against E0073 EMA. Report the pooled taxonomy counts in `worker-report.md`.
- **Fragility.** The fragility block applies if the primary lands within 1 SE of the 0.005 margin:
  - the jackknife minimum;
  - leave-k-out for k = 1, 2, 3, 5 (most and least favourable);
  - per-seed intervals;
  - both cross-fit conventions;
  - the median-unbiased conditional estimate.
- **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with both conventions (control locked and re-calibrated), for the primary and the raw secondary.
- **Caps.** 72 hours, with a run-stage deadline of 258,600 s (amendment 2), and 1 GiB of run artifacts. The pipeline terminates its children past the deadline and seals as `failed_sealed` with `last_error` "deadline".
- **Memory.** 64 GB of RAM (CYCLE.md safeguard).
  - The preflight measures each child's peak RSS and projects the parallel total. Above 48 GiB is a preflight failure. E0073 measured about 9.1 GiB per fit process and 16.8 GiB in total.
  - The pipeline polls the total RSS at least every 30 s. Above 56 GiB it terminates the children and seals as `failed_sealed` with "memory cap".

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0075/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside the attempt directory (kept).
   - Set every `experiment_id` to E0075.
   - Scan the copied sources for the following, and fix or report each:
     - stale E0073 labels, other than intended references (E0073 is the control, the start state and the curve source);
     - any clip value other than 1,000 in the candidate path;
     - any lr other than the schedule, including E0073's constant-rate switch left active;
     - any reseeding or discarding of the loaded stream generator;
     - any use of `tempfile` or the system temporary directory, or any `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path in `smoke-test/` at a tiny budget: 768 updates from the loaded state, with the schedule's formula applied over those updates. This covers `pipeline.py`'s select, analyse, report and seal stages. Mark it `"non_evidential": true`, and gate its stream against the archived trace prefix.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0073's 760,320 state.
     - The file hashes to the digest above.
     - Its raw parameters hash to E0073's `raw_state_sha256_by_look` entry for look 3,960 (curve index 1,079): seed 7 `fbab4e6cfc3356cc0a60401e5132a9a06f312125ab01ac1397e64e9a87f41faf`, seed 17 `62fa0c422a854268a76bcb166a0f41773a1372a2c08289755406135ccc5e8dd6`.
     - The update counter is 760,320, `pass_idx` 2,700, `pos` 384 and `looks_done` 3,961. Every one of the 31 tensors has 760,320 Adam steps. The single group has lr 0.0005, zero decay, betas (0.9, 0.999) and eps 10⁻⁸. Clip `max_norm` is 1,000.
     - After loading, the global RNG, the stream generator state, the permutation, the position, the pass counter and the next-batch indices equal the saved values bitwise.
     - **Descriptive, not a gate:** the look-3,960 EMA and raw development NLLs evaluated from the loaded state minus E0073's curve values (seed 7 EMA 26.614830017089844 and raw 27.589374542236328, seed 17 EMA 26.26690101623535 and raw 27.582672119140625). Both come from this host, so bitwise equality is expected; report whether it holds and any difference. It is registered as descriptive because the in-fit look evaluates the EMA after any pending EMA flush, which the coordinator has not traced through the code.
   - **Stream (integer).**
     - The batch indices and orientations of updates 760,321–829,440 must equal entries 207,361–276,480 (indices 207,360–276,479) of E0073's archived `actual_update_trace.json`, which equal E0071's archived trace at the same entries, and the corresponding passes of E0071's `per_pass_orientation.json`. The preflight checks the first pass. The post-fit check covers all 180 passes.
     - An independent generator from `manual_seed(20261215 + seed)`, advanced 1,260 passes, must match the loaded `order_state` and `perm`; the first 32 entries of pass 1,261 must equal the saved `next_batch_indices`. Global pass 2,701 is original orientation and 2,702 dual.
   - **Schedule.**
     - `lr(760,321)` is exactly 0.0005.
     - `lr(u)` strictly decreases.
     - `lr(829,440)` equals `0.0005*(1/69120)`, computed by the same expression.
   - **First-update gate (same host).** From two independent loads of the same state, one update at the scheduled lr(760,321) and one at constant 0.0005 must give bitwise-equal raw, EMA and Adam states.
   - **Resume equality (same host).** For each seed, compare 192 continuous scheduled updates against 96 + save + reload + 96. The scratch state goes under `E0075/attempt-01/preflight/`. The lr sequence, raw, EMA, Adam state, stream generator state, permutation, position, next-batch indices and **global RNG** must be bitwise equal, all under gating keys.
   - **Inherited same-host checks.** Frozen tensors, closure and input gates, dual checks and the optimizer gate.
   - **Control replay (same host).** Replay E0073's EMA and raw selected checkpoints at their locked cutoffs. The grids must equal E0073's attempt-02 grids bitwise (digests above).
   - **Time projection.** E0073's parallel fit ran at 0.235–0.241 s per update and E0074's at 0.273–0.280; 69,120 updates at 0.28 s project to 23,224 s at ×1.2. Re-project from this preflight and multiply by 1.2. If the result exceeds 258,600 s, stop and report.
   - **Memory projection.** Use the rule under Standing additions.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached. It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, polls memory, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Each seed runs once, continuously from the loaded state, for 69,120 Adam calls (updates 760,321–829,440) under the schedule, with a validation every 192 updates (looks 3,961–4,320).
   - Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record and the report, seal, and set `stage: "failed_sealed"`. Do not retry.
   - Save the EMA and raw states at the segment's selected looks, and the resumable end state at 829,440.
   - **Post-fit checks:**
     - the full stream gate above, over all 180 passes, and each pass covering all 12,288 rows once;
     - every tensor at 829,440 Adam steps;
     - the per-update lr log equal to the schedule on all 69,120 updates, with zero decay and `max_norm` 1,000;
     - the decoder bitwise frozen;
     - all values finite.
   - **Descriptive outputs:**
     - free F1 every 6th look, raw and EMA, at both curve cutoff pairs;
     - training loss and development NLL per look, with training loss split by original rows and train-extra-03 rows;
     - the training-subset NLLs;
     - the pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction;
     - the mean raw-to-EMA parameter distance per look;
     - the relative L2 distance of the end raw and EMA states from E0073's end state (`E0073/attempt-02/{seed}/fit/resumable_end_state.pt`: seed 7 `0c2138d1af73a1cea21ff98738f81753cf796b2e135640cfef81d61875ab782a`, seed 17 `fef16ae3c1f74731ec151fae7f3dbaef42b9709b1cad4af5af0df0950911891a`).
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over the 4,321 spliced looks under the rules above, and run the truncation arm.
   - Calibrate the cutoff of each selected tail state on 0.01–0.99.
   - Score E0073 EMA and raw at their locked cutoffs (the control replay). Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly. Read the results as co-adaptation.
   - Run the diagnostics as under Standing additions.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0075 EMA minus E0073 EMA on host grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, bootstrap SE, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0073 raw (registered), EMA minus own raw, and raw matched minus shuffled.
   - **Descriptive.** All contrasts and dynamics listed above, and the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top. It covers commands, paths, digests, runtime, bytes and peak memory, every gate, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest, and list the checkpoint and resumable-state SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception, write a failure record and the report, seal what exists, and set `stage: "failed_sealed"` with `last_error`. Never retry, and leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

A promotion resets the count to zero and makes E0075 the incumbent. Any other valid completion raises the count from one to two. That includes a numerically unstable fit and the declared case of a minimum in looks 0–3,960. E0075 is batch 15's fifth counted record (H0001 is outside the count); the batch-15 review follows it, covering E0071–E0075, H0001 and amendments 1 and 2, before any further experiment.
