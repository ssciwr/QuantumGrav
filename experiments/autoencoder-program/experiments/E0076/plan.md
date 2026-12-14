# E0076 the incumbent lineage continued at 0.0005: E0073's end state resumed for updates 829,441–1,105,920 at Adam 0.0005

## Question and control

This is batch 16's first record ([proposal](../../proposals/batch-16.md), item 1). It runs on the Intel host under batch 15's amendments 1 and 2 and batch 16's standing additions. E0073 (the incumbent) continued E0070's lineage for updates 552,961–829,440 at constant Adam 0.0005; its EMA NLL was still falling at the end (−0.33 and −0.31 nats per 100,000 updates, minima 8 and 32 looks before the end). Does a further 276,480 updates at the same rate, from E0073's end state and on the continuation of the same stream, improve free ordered cover-link F1? Expected: +0.0005 to +0.002 over E0073. The chance of qualifying, which needs +0.005 over E0073 itself, is below 0.02; the record is mainly the saturation test of the incumbent lineage.

**Control and matched reference: E0073 EMA**, the incumbent. E0073 ran on this host, so its sealed attempt-02 grids are native host grids. It is also the matched reference: the same host and the identical lineage through look 4,320. E0076 − E0073 is the budget step at 0.0005.

**The change, relative to E0073.** None in the recipe. The run only continues: 276,480 more updates at the same constant rate on the continuation of the same stream.

**How it is run.**
- Load E0073's resumable end state at update 829,440 (look 4,320) and restore **everything** in it, as E0075 did for E0073's 760,320 state:
  - raw and EMA parameters, `ema_pending` and `ema_updates`;
  - the Adam state (moments, step counts, `lr` 0.0005);
  - the global RNG (`global_rng_state`) and the stream generator `order_state`;
  - the current permutation, the position, the pass counter, the next-batch indices, `looks_done` and `seen`.

  The loaded stream generator is kept, never discarded or reseeded.
- Assert the loaded `lr` is 0.0005. It is **asserted, not set**: no code path writes the group's `lr`. There is no schedule and no rate switch.
- Run updates 829,441–1,105,920, with looks 4,321–5,760 every 192 updates.
- Everything else is E0073's recipe:
  - the model and its 31 tensors;
  - Adam betas (0.9, 0.999), eps 10⁻⁸ and no decay;
  - clip `max_norm` 1,000;
  - the loss, EMA 0.99 and the scoring rules.
- Looks 0–2,880 are E0070's sealed curve and looks 2,881–4,320 E0073's sealed attempt-02 curve, referenced by digest and not recomputed.

**Pool, stream and arithmetic.**
- **Pool.** E0070's 12,288 rows, unchanged: rows 0–6,143 are E0065's pool in its row order, rows 6,144–12,287 train-extra-03 in E0054's order.
- **Stream.** The per-seed generator `manual_seed(20261215 + seed)`, with `randperm(12288)` per pass cut into 384 batches of 32. E0073 consumed stream passes 721–1,440; E0076 consumes stream passes 1,441–2,160 (global passes 2,881–3,600). No archived trace covers these passes, so the reference is an independent regeneration.
- **Segment.** 276,480 updates × 32 / 12,288 = 720 passes. Each graph is presented 720 times in the segment, 360 per orientation. Duals go on even global passes (2,882, …, 3,600); global pass 2,881 is original orientation.
- **Exposure at the end.** Each original pool graph has 2,880 + 720 = 3,600 presentations and each train-extra-03 graph 1,440 + 720 = 2,160.
- **State position (checked by the coordinator on this host for both seeds).** The loaded end state has `updates` 829,440, `ema_updates` 829,440, `ema_pending` False, `pass_idx` 2,880, `pos` 384, `looks_done` 4,321, `stream` "E0071", one Adam group with lr 0.0005, betas (0.9, 0.999), eps 10⁻⁸, zero decay, and 829,440 steps on all 31 tensors. A fresh `torch.Generator().manual_seed(20261215 + seed)` advanced 1,440 `randperm(12288)` passes reproduces the loaded `order_state` and `perm` bitwise, and the first 32 entries of its pass 1,441 equal the saved `next_batch_indices`.
- **Resumable states.** After updates 898,560 (segment pass 180), 967,680 (pass 360), 1,036,800 (pass 540) and the end state at 1,105,920 (pass 720). All fall on pass and look boundaries (looks 4,680, 5,040, 5,400 and 5,760) and store `lr` 0.0005.
- **Dense state archive (batch 16).** The EMA and raw parameter states at every 12th look of the segment, looks 4,332, 4,344, …, 5,760: 120 looks, so 240 files per seed and 480 in all, about 100 kB each (E0073's `segment_best_ema.pt` is 100,394 bytes), about 48 MB. Each file's SHA-256 goes in the manifest with its look and arm. The last 30 EMA files (looks 5,412–5,760) are E0078's declared input if B16 is E0076's lineage.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at the earliest EMA development-NLL minimum over all 5,761 looks: E0070's sealed looks 0–2,880, E0073's sealed looks 2,881–4,320 and this record's looks 4,321–5,760. Calibrate its cutoff on 0.01–0.99, with ties going to the lowest.

**Declared in advance: a minimum in looks 0–4,320.** The earliest EMA minimum over looks 0–4,320 alone is E0073's own selection (look 4,312 for seed 7, 4,288 for seed 17), which E0073 archived and scored. If a seed's candidate minimum lies in looks 0–4,320:
- that seed's candidate is E0073's selected EMA state, scored by E0073's sealed grid at its locked cutoff, so that seed's E0076 − E0073 is identically zero;
- the record cannot satisfy "both seeds favour the candidate", is not promotable and counts as a valid non-improvement; if both seeds select there, E0076 − E0073 is identically zero; say so;
- this record's own earliest EMA minimum over looks 4,321–5,760 is scored and reported descriptively for that seed.

**Control.** E0073 EMA, locked, from its sealed attempt-02 grids at `E0073/attempt-02/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Host grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323` | 4312 | 0.62 | 0.9615831710398197 | `393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f` |
| 17 | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7` | 4288 | 0.60 | 0.9624798679724336 | `95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c` |

The mean is 0.9620315, rounded. Assert the per-seed values exactly, and the mean only within 10⁻⁷.

**Registered secondary.** E0076 raw minus E0073 raw. E0076 raw is the earliest raw-NLL minimum over 5,761 looks. Under batch 16's raw-arm rule, a raw minimum in looks 0–4,320 is E0073's archived raw selection (looks 4,208 / 4,124) and is a valid raw comparator, with the seed's raw delta identically zero. E0073 raw is taken at its locked values:

| Seed | Look | Cutoff | Checkpoint | F1 | Host grid |
| --- | ---: | ---: | --- | ---: | --- |
| 7 | 4208 | 0.57 | `461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918` | 0.9602280724793673 | `21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3` |
| 17 | 4124 | 0.54 | `871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5` | 0.9618641920387745 | `7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b` |

**Truncation arm (validity gate).**
- **Splice.** The spliced curves' looks 0–2,880 must equal E0070's sealed `ema_validation_curve.json` entries bitwise (seed 7 file `3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33`, seed 17 `d9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0`), and looks 2,881–4,320 must equal all 1,440 entries of E0073's sealed `E0073/attempt-02/{seed}/fit/ema_validation_curve.json` bitwise (seed 7 `aa4d9f0e516ae413b3515f91fb2272eb4ca5f5aa6e5ca3ea406726c8b176d410`, seed 17 `ae918c709b69635e77470d1898374f632afc6cef33456628a9d18a881b5be8e6`), for the EMA NLLs (key `validation_nll_by_look`), the raw NLLs (`raw_validation_nll_by_look`) and the raw hashes (`raw_state_sha256_by_look`). E0073's `spliced_curves.json` (seed 7 `2ae321d062bc4add46bc7ccf9e36641d4975ebf5dc928012a5abd69d08d07b22`, seed 17 `126e2d7f4a1810d5b5b1ebc2c68446068e0e05a5ff75529086221f8db5c1a5b7`) holds the same values for looks 0–4,320 and is used as a cross-check.
- **Selections.** Selection restricted to looks 0–4,320 must give E0073's sealed selections (`selection_table` in E0073 attempt-02's `summary.json`): EMA looks 4,312 / 4,288 and raw looks 4,208 / 4,124 (seed 7 / 17), with the checkpoint digests above.
- **Re-scores (same host).** Re-scoring E0073's four archived selected states at their locked cutoffs must give grids bitwise equal to E0073's sealed attempt-02 grids (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`). This is the control replay; one scoring serves both gates.

**Descriptive contrasts.** They are never used for selection or promotion. All are graph-paired, use `default_rng(20261202)` with 10,000 resamples, and are reported with intervals, called resolved or unresolved. Each uses sealed grids verified against their manifests:
- **Common-cutoff primary:** E0076's selected EMA state at E0073's cutoffs (0.62 / 0.60) minus E0073 EMA.
- **E0076 EMA − own raw**, against E0073's +0.000985.
- **E0076 EMA − E0075 EMA** (both same-host continuations of E0073's lineage; E0075 cooled the last 69,120 updates of E0073's segment instead): each at its own look and cutoff, from E0075's sealed grids (`E0075/attempt-01/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`, digests in E0075's manifest `27fc53d1…`).
- **End-of-budget dynamics**, for both seeds:
  - the EMA development-NLL least-squares slope over looks 5,520–5,760, in nats per 100,000 updates;
  - the number of looks between each seed's EMA-NLL minimum and the end;
  - the fixed-cutoff EMA F1 slopes over the same looks, per 10,000 updates, at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58).

  Report E0073's values over looks 4,080–4,320 alongside (EMA-NLL slopes −0.33 and −0.31; minima 8 and 32 looks before the end; recompute its F1 slopes from its sealed curves).
- **NLL step over the segment,** EMA and raw, per seed: the minimum over looks 4,321–5,760 with its look, minus the minimum over looks 0–4,320, and the look-5,760 value minus the look-4,320 value.
- **Fragility** (batch 16): the per-graph median delta of the primary, always; the full fragility block if the primary lands within 1 SE of the margin (below).

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0076/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. Their paths name the old checkout; the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0076/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0075's committed sources in `experiments/E0075/`. They already restore a resumed state of this lineage from E0073's attempt-02 archive on this host, assert the loaded lr without setting it, splice curves from E0070 and E0073, replay E0073 as the host control against its attempt-02 grids, use H0001's `historical-shim/` for the five historical modules, and run the detached pipeline with the memory safeguard and the deadline.

  | Source | SHA-256 |
  | --- | --- |
  | `e0075_base.py` | `ec363b10dd6402a1e064e4a288e311649341a7d7626a796aceb4476773031165` |
  | `build_runner.py` | `f6fd5e15807f0df2eac480955f3762df2cd169ff9d4d0da3a3f9455a5110fefa` |
  | `run_experiment.py` | `de39101a4de90f786bc2e28e73a7eeae6af6600c6ccf13ea9cc31eb043f85abf` |
  | `e0075.py` | `9ffc3fc147850dc4515c477a408ba2c9a0a89a97b8f9a52775e60665a9c96b85` |
  | `analysis_extra.py` | `e91732d92a0b7c15a93c0ba091e481c61ae7a451a409180eaa4c3265bfcc5f2e` |
  | `pipeline.py` | `e7695dc7a86991f75229781d967dcb3ebf8621101c7990665daad92af42e5f1e` |
  | `seal.py` | `d067e886b86c54915efead71c851a241e58f44997c7448ba3dfb9011668fad55` |
  | `verify_seal.py` | `3ee2b31f97ac2478cf31a0a5a59641d5d0f73b4441c64df79a621a9824530c43` |

  E0073's committed attempt-02 sources (`experiments/E0073/attempt-02/`) are the reference for the constant-rate 276,480-update segment, the four resumable states and the full-pass stream gate over 720 passes.

  **Changes:**
  - Load E0073's end state at 829,440 instead of its 760,320 state; start constants update 829,440, `pass_idx` 2,880, stream pass 1,440, `looks_done` 4,321.
  - Remove the schedule: no code writes the rate; keep the per-update lr log and gate it at 0.0005.
  - Drop the first-update gate (it compared the schedule's first rate with the constant; there is no schedule).
  - Gate the stream against an independent regeneration of stream passes 1,441–2,160 (no archived trace exists for them); drop the gates against E0073's and E0071's archived traces.
  - Splice curves from E0070 (0–2,880) and E0073 (2,881–4,320, all 1,440 entries) and this record (4,321–5,760).
  - Add the loaded-state NLL gate, the dense state archive, the four resumable states, the truncation arm and the descriptive outputs of this plan.
  - Use the archive `E0076/attempt-01/`.

  Generate no data. Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the inherited runner consumes must be verified against its digest as listed in E0075's `manifest-digest-check.json` (`E0075/attempt-01/`, 32 rows, equal to E0073's). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0073/attempt-02/artifact-manifest.json` | `f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7` |
  | `E0073/attempt-02/7/fit/resumable_end_state.pt` | `0c2138d1af73a1cea21ff98738f81753cf796b2e135640cfef81d61875ab782a` |
  | `E0073/attempt-02/17/fit/resumable_end_state.pt` | `fef16ae3c1f74731ec151fae7f3dbaef42b9709b1cad4af5af0df0950911891a` |
  | `E0073/attempt-02/7/fit/ema_validation_curve.json` | `aa4d9f0e516ae413b3515f91fb2272eb4ca5f5aa6e5ca3ea406726c8b176d410` |
  | `E0073/attempt-02/17/fit/ema_validation_curve.json` | `ae918c709b69635e77470d1898374f632afc6cef33456628a9d18a881b5be8e6` |
  | `E0075/attempt-01/artifact-manifest.json` | `27fc53d19aa61ea867fa6a8fc2e24de090d7212c176d735daa67060d9a61b435` |
  | `E0071/attempt-01/artifact-manifest.json` | `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426` |
  | `E0070/attempt-01/artifact-manifest.json` | `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2` |
  | `H0001/attempt-02/artifact-manifest.json` | `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |

  E0073's selected checkpoints, curve files, grids and end states are listed in E0073's manifest; E0070's curve files in E0070's; E0075's grids in E0075's. Confirm that every entry used matches. E0071's archive is consumed only through the inherited runner's manifest checks; no E0071 trace is a reference here.
- **Grid layout.** Grids are 64 × 99 (graphs × thresholds). Orient by shape, and save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process, with the two seeds as parallel processes. Use the same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

These are as in [batch 16](../../proposals/batch-16.md), which keeps all of batch 15's and its amendments':
- **Gates are not relaxed.** Every check in this plan is implemented under a gating key. If any check cannot pass as written, stop before the fit with `preflight_failed` and report; the coordinator commits a plan amendment before any fit. Hard-coded `True` entries (for example `clip_applied_to_the_optimizer_parameter_list_structurally_in_fit_pool`) are moved out of gate dictionaries into a `notes` field.
- **Same-host references only.** Every reference in this plan (E0070's curves as spliced data, E0073 and E0075) is a same-host record or a sealed curve file; no contrast crosses hosts.
- **Feasibility (coordinator).** Every gate is an integer or file equality, a same-host bitwise equality, or a bitwise comparison against a sealed host-produced file named here. The loaded-state NLL equality held bitwise in E0075's preflight for E0073's 760,320 state on this host (registered there as descriptive). The stream regeneration and the loaded state's counters were checked on this host (above). No ratio test is registered.
- **Inherited gates, by name.**
  - *Optimizer gate, resumed form:* **kept** as in E0075 (`optimizer_gate` in `e0075.py`), adapted to 829,440 steps: one group holding exactly the 31 trainable tensors, Adam, loaded lr 0.0005, zero decay, betas (0.9, 0.999), eps 10⁻⁸, amsgrad off, runner clip 1,000, Adam state covering 31 tensors at 829,440 steps. Its hard-coded `True` entry moves to notes.
  - *Full-pool gate:* **adapted** (`full_pool_gate` in `run_experiment.py`) to resume from E0073's end state: 768 updates (global passes 2,881 and 2,882) against an independent regeneration of stream passes 1,441 and 1,442; first batch equals the loaded `next_batch_indices`; each pass covers all 12,288 rows once; pass 2,881 original and 2,882 dual orientation; new rows loaded equal the generated covers with E0065's pool prefix unchanged; duals of all rows equal the flipped, transposed originals; a dual-presented batch of new rows passes the training path with a finite loss; the lr log constant at 0.0005 (not E0071's 0.001).
  - *Cache-prefix gate:* **kept** (`cache_prefix_gate`): rows 0–6,143 of the 12,288-row cache, original and dual, equal an independent 6,144-row build.
  - *Frozen-tensor gate:* **kept** (`frozen_equal`): the decoder and every frozen tensor equal E0019's start at load, in every scored arm and post-fit.
  - *Closure and input gate:* **kept** as in E0075.
  - *First-update gate:* **dropped** (no schedule; see Changes). *Rate-ratio gate:* not applicable (no rate change; E0077 registers it).

  Any other gate the inherited runner executes stays as it runs in E0075, and the report lists it by key. A worker that finds a listed gate inapplicable stops with `preflight_failed`.
- **Global RNG.** The runner restores the loaded global RNG, and the resume gate compares it bitwise as a gating key.
- **Repair scripts are archived before they run.** A repair or resume script's bytes are copied into the attempt directory before it runs; any later edit gets a new file name and its own `repair-log.json` entry.
- **Nothing is deleted.** Nothing under the attempt directory is deleted, inherited code included. Probe files and resume-gate scratch states stay under `E0076/attempt-01/` and are sealed, and nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`.
- **Means and missing values.** Means are computed from exact per-seed values before rounding. Every "missing" or "not tabulated" claim is checked against the sealed keys.
- **Training-subset NLL.** Record raw and EMA NLL on the first 64 pool rows in original orientation and on the first 64 train-extra-03 rows (pool rows 6,144–6,207), every 12th look **and at the selected looks**, with the presentation counts at each selected look. Exposure at E0076's end: 3,600 and 2,160 presentations.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0073's cutoffs (0.62, 0.60), paired against E0073 EMA. Report the pooled taxonomy counts in `worker-report.md`.
- **Fragility.** The per-graph median delta is always reported. The full block applies if the primary lands within 1 SE of the 0.005 margin:
  - the jackknife minimum;
  - leave-k-out for k = 1, 2, 3, 5 (most and least favourable), and for a promotion the smallest k whose removal of the most favourable graphs drops the gain below the margin;
  - per-seed intervals;
  - both cross-fit conventions;
  - the median-unbiased conditional estimate.
- **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, with both conventions (control locked and re-calibrated), for the primary and the raw secondary.
- **Caps.** 72 hours, with a run-stage deadline of 258,600 s (batch 15 amendment 2), and 1 GiB of run artifacts. The pipeline terminates its children past the deadline and seals as `failed_sealed` with `last_error` "deadline".
- **Memory.** 64 GB of RAM (CYCLE.md safeguard).
  - The preflight measures each child's peak RSS and projects the parallel total. Above 48 GiB is a preflight failure. E0073 measured about 9.1 GiB per fit process and 16.8 GiB in total; E0075 17.5 GiB in total.
  - The pipeline polls the total RSS at least every 30 s. Above 56 GiB it terminates the children and seals as `failed_sealed` with "memory cap".

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0076/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside the attempt directory (kept).
   - Set every `experiment_id` to E0076.
   - Scan the copied sources for the following, and fix or report each:
     - stale E0075 labels, other than intended references (E0075 is a descriptive comparator only);
     - stale E0073 labels other than intended references (E0073 is the control, the start state and a curve source);
     - any clip value other than 1,000 in the candidate path;
     - any write to the optimizer's `lr`, any schedule hook left active, and any rate other than 0.0005;
     - any reseeding or discarding of the loaded stream generator;
     - any gate against E0073's or E0071's archived update traces left in the path;
     - any use of `tempfile` or the system temporary directory, or any `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path in `smoke-test/` at a tiny budget: 768 updates (two passes) from E0073's end state at 0.0005, including at least one dense-archive write (use a 12-look interval relative to the smoke start, or fewer looks, and say which). This covers `pipeline.py`'s select, analyse, report and seal stages. Mark it `"non_evidential": true`, and gate its stream against the independent regeneration of stream passes 1,441–1,442.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0073's end state.
     - The file hashes to the digest above.
     - Its raw parameters hash to E0073's `raw_state_sha256_by_look` entry for look 4,320 (curve index 1,439): seed 7 `6cff5157c8bbaf53de6ea49b9159e7723c16da978c1470694c840053027cc6ff`, seed 17 `64c2007fe79afcdf4376496044ffbc2d1e19a87e3a6bfdfe279140b02979e78e`.
     - The update counter is 829,440, `ema_updates` 829,440, `ema_pending` False, `pass_idx` 2,880, `pos` 384 and `looks_done` 4,321. Every one of the 31 tensors has 829,440 Adam steps. The single group has lr 0.0005 as loaded, zero decay, betas (0.9, 0.999) and eps 10⁻⁸. Clip `max_norm` is 1,000.
     - After loading, the global RNG, the stream generator state, the permutation, the position, the pass counter and the next-batch indices equal the saved values bitwise.
     - **Gating (batch 16):** the look-4,320 EMA and raw development NLLs evaluated from the loaded state equal E0073's curve values (index 1,439) bitwise: seed 7 EMA 26.37264060974121 and raw 28.15408706665039, seed 17 EMA 26.108692169189453 and raw 27.965150833129883. Gating key `loaded_state_nll_equals_E0073_look_4320_bitwise`.
   - **Stream (integer).**
     - An independent generator from `manual_seed(20261215 + seed)`, advanced 1,440 passes, must match the loaded `order_state` and `perm`; the first 32 entries of its pass 1,441 must equal the saved `next_batch_indices`. Global pass 2,881 is original orientation and 2,882 dual.
     - The batch indices and orientations of updates 829,441–1,105,920 must equal the regeneration of stream passes 1,441–2,160 cut into 384 batches of 32, with duals exactly on even global passes. The preflight checks the first two passes (the adapted full-pool gate); the post-fit check covers all 720 passes.
   - **Rate.** The loaded group's `lr` is exactly 0.0005 and stays so through the preflight runs; no code writes it.
   - **Resume equality (same host).** For each seed, compare 192 continuous updates against 96 + save + reload + 96. The scratch state goes under `E0076/attempt-01/preflight/`. The lr, raw, EMA, Adam state, stream generator state, permutation, position, next-batch indices and **global RNG** must be bitwise equal, all under gating keys.
   - **Inherited gates.** As listed by name under Standing additions.
   - **Control replay and truncation re-scores (same host).** Replay E0073's EMA and raw selected checkpoints at their locked cutoffs. The grids must equal E0073's attempt-02 grids bitwise (digests above).
   - **Time projection.** E0073's 276,480-update parallel fit ran at 0.235–0.241 s per update (64,936–66,529 s wall); E0075's at 0.269–0.276. At 0.276 s, 276,480 updates take 76,308 s, or 91,570 s (25.4 h) at ×1.2. Re-project from the smoke test and preflight and multiply by 1.2. If the result exceeds 258,600 s, stop and report.
   - **Memory projection.** Use the rule under Standing additions.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached. It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, polls memory, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Each seed runs once, continuously from the loaded state, for 276,480 Adam calls (updates 829,441–1,105,920) at 0.0005, with a validation every 192 updates (looks 4,321–5,760).
   - Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record and the report, seal, and set `stage: "failed_sealed"`. Do not retry.
   - Save the EMA and raw states at the segment's selected looks, the dense archive every 12 looks, the resumable states at 898,560, 967,680 and 1,036,800, and the end state at 1,105,920.
   - **Post-fit checks:**
     - the full stream gate above, over all 720 passes, each pass covering all 12,288 rows once, with duals exactly on even global passes 2,882–3,600;
     - every tensor at 1,105,920 Adam steps;
     - the per-update lr log equal to 0.0005 on all 276,480 updates, with zero decay and `max_norm` 1,000;
     - 120 dense-archive looks per arm per seed, each raw file's parameter hash, computed as the curve computes it, equal to the curve's `raw_state_sha256_by_look` entry at that look;
     - the decoder bitwise frozen;
     - all values finite.
   - **Descriptive outputs:**
     - free F1 every 6th look, raw and EMA, at both curve cutoff pairs;
     - training loss and development NLL per look, with training loss split by original rows and train-extra-03 rows;
     - the training-subset NLLs;
     - the pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction;
     - the mean raw-to-EMA parameter distance per look;
     - the relative L2 distance of the end raw and EMA states from E0073's end state (digests above).
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over the 5,761 spliced looks under the rules above, and run the truncation arm.
   - Calibrate the cutoff of each selected segment state on 0.01–0.99.
   - Score E0073 EMA and raw at their locked cutoffs (the control replay). Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected segment state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly. Read the results as co-adaptation.
   - Run the diagnostics as under Standing additions.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0076 EMA minus E0073 EMA on host grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, bootstrap SE, the count of graphs favouring the candidate and the per-graph median delta.
   - **Secondaries.** Raw minus E0073 raw (registered), EMA minus own raw, and raw matched minus shuffled.
   - **Descriptive.** All contrasts and dynamics listed above, and the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top. It covers commands, paths, digests, runtime, bytes and peak memory, every gate by key, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest, and list the checkpoint, dense-archive and resumable-state SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception, write a failure record and the report, seal what exists, and set `stage: "failed_sealed"` with `last_error`. Never retry, and leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

A promotion resets the count to zero and makes E0076 the incumbent. Any other valid completion raises the count from two to three, a numerically unstable fit and the declared case of a minimum in looks 0–4,320 included. E0076 is batch 16's first counted record.

**Saturation trigger (registered in batch 16).** If E0076 − E0073 (the primary, which is also the matched contrast) is not positive with both seeds positive, the coordinator sets `WAITING_FOR_USER` with the early-stop question (the batch-15 review recommends stopping and running C0002) before E0077. A declared minimum in looks 0–4,320 on either seed trips it.
