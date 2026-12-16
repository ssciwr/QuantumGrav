# E0079 the 24,576-graph pool: E0073's end state resumed for updates 829,441–1,105,920 at Adam 0.0005 on a pool adding train-extra-04 and train-extra-05, with a fresh stream

## Question and control

This is batch 16's fourth record ([proposal](../../proposals/batch-16.md), item 4). E0077 − E0076 was negative on both seeds, so item 4 takes its pool arm. It runs on the Intel host under batch 15's amendments 1 and 2 and batch 16's standing additions. E0076 continued E0073's end state for 276,480 updates at 0.0005 on the 12,288-graph pool and gained +0.001087 over E0073. Does the same segment, drawn instead from a 24,576-graph pool (E0070's 12,288 rows plus 12,288 newly generated graphs) on a fresh stream, do better? Expected: −0.0005 to +0.0015 over E0076. The chance of qualifying, which needs +0.005 over E0073, is below 0.02.

**Control: E0073 EMA**, the incumbent, from its sealed attempt-02 host grids. **Matched reference: E0076 EMA** (same host, same start state, rate and budget). E0079 − E0076 is the pool step from 12,288 to 24,576 graphs and includes a stream redraw; it decides whether the 24,576 pool enters Q16.

**The change, relative to E0076.**
- The pool doubles to 24,576 rows (below).
- The loaded stream generator, permutation, position and next-batch indices are discarded and replaced by a fresh per-seed stream. Everything else in the loaded state is restored exactly as in E0076: raw and EMA parameters, `ema_pending` and `ema_updates`, the Adam state (moments, step counts, `lr` 0.0005, asserted, not set), the global RNG (`global_rng_state`), the global pass counter (2,880), `looks_done` and `seen`.
- No other recipe change: the model and its 31 tensors, Adam betas (0.9, 0.999), eps 10⁻⁸, no decay, clip `max_norm` 1,000, the loss, EMA 0.99 and the scoring rules are E0076's.

## New data

The user's 2026-12-03 decision allows extra training data generated with the user's CausalSets.jl `sparse_links_causets` code at commit 67c21ae and its own `SparseLinksCauset`, without CausalSetZoology, stored only on the external drive, at generator seeds disjoint from the pilot (64001–64512) and the confirmation range (from 1,000,000). The worktree path it names does not exist on this host. On 2026-12-16 the user updated the local clone so that it holds that branch; this plan uses it as follows.

- **Generator source.** The local clone `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/CausalSets.jl`. Its branch `sparse_links_causets` ends at `67c21ae2f462326e6a27aa8470f06c466da59cbe`, which contains `src/causets/sparse_links_causet.jl` (checked by the coordinator). The clone's checkout is on `main` and **stays there**: switch no branch, create no worktree, and run no state-changing git command in it. Export the commit read-only with `git -C <clone> archive 67c21ae2f462326e6a27aa8470f06c466da59cbe` into `~/.cache/quantumgrav-e0079-julia/CausalSets.jl-67c21ae/` (outside the repository and the archive), and record `git rev-parse 67c21ae^{tree}`, the archive's SHA-256 and the exported tree. Record the deviation from the named worktree path.
- **Julia.** The host's Julia (`/Users/fabian/.juliaup/bin/julia`, 1.13.2 here; E0039 used 1.13.4 on arm64; record the version as a host deviation) with `--startup-file=no` and at most 6 threads. Environment and `TMPDIR` under `~/.cache/quantumgrav-e0079-julia/`; `CausalSets` is `Pkg.develop`ed from the exported path. Copy the environment's `Project.toml`, `Manifest.toml` and provenance into `julia_env_record/` in the attempt. No symlinks into the archive, no `rm -rf`.
- **Generator script.** `experiments/E0039/generate.jl`, copied byte-identically to `experiments/E0079/generate.jl` (SHA-256 `d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3`).
- **Draws.** Two directories of 6,144 graphs of 64 atoms each, generated as E0039 generated train-extra-03:
  - `data/train-extra-04/`: base seed 111904, sample k uses `Xoshiro(111904 + k)`, seeds 111,905–118,048;
  - `data/train-extra-05/`: base seed 118048, seeds 118,049–124,192.

  Together these are proposal item 4's 12,288 new graphs at seeds 111,905–124,192, disjoint from the pilot, train-extra-01 (100,001–102,688), train-extra-02 (102,689–105,760), train-extra-03 (105,761–111,904), A0001 (200,001–200,256) and the confirmation range.
- **Data checks** (from `experiments/E0039/check_data.py`, SHA-256 `fabdbd7c9d49a4c8d057a593a3141d294f1cbcaaf1aae711fc64eae5ccbe4892`, adapted per directory). Stop on any failure of checks 1–4:
  1. thread invariance on the first 64 samples (single-thread file equal to the threaded output's prefix);
  2. validity: 6,144 valid ordered cover graphs of 64 atoms, header `(6144, 64, base seed)`;
  3. disjointness by fingerprint: no new graph or its dual equals any pilot training graph or its dual, any development graph, any train-extra-01, -02 or -03 graph or its dual, or any other new graph (across -04 and -05) or its dual, self-duals excepted and reported. The pilot test fold, its metrics and the A0001 cohort are not read; seed disjointness covers them;
  4. two-sample KS tests of cover links, maximum in- and out-degree and longest chain against the pilot training graphs; stop if any p < 0.001;
  5. seed ranges, descriptive.
- **Seal.** Each directory is sealed with its own `artifact-manifest.json` in E0039's format (generator digest, plan digest, CausalSets path, commit, tree, branch, Julia version, command, threads, per-graph seeds and fingerprints) and read back before the fit uses it. The data seals are written once; never overwrite an existing `data/` directory.

## Pool, stream and arithmetic

- **Pool.** 24,576 rows. Rows 0–12,287 are E0070's (and E0076's) 12,288 rows in their order: rows 0–6,143 E0065's pool, rows 6,144–12,287 train-extra-03 in E0054's order. Rows 12,288–18,431 are train-extra-04 and rows 18,432–24,575 train-extra-05, each in sample order.
- **Stream.** A new per-seed generator `torch.Generator(device='cpu').manual_seed(20261216 + seed)`; the constant 20261216 is used by no earlier record. Each pass is `torch.randperm(24576, generator=...)`, cut into 768 batches of 32. The loaded `order_state`, `perm`, `pos` and `next_batch_indices` are not used.
- **Segment.** 276,480 updates × 32 / 24,576 = 360 passes (stream passes 1–360, global passes 2,881–3,240). Duals go on even global passes (2,882, …, 3,240); global pass 2,881 is original orientation. Each graph is presented 360 times in the segment, 180 per orientation.
- **Looks.** Every 192 updates, looks 4,321–5,760 (1,440 looks); a pass is 4 looks.
- **Exposure at the end.** Each original pool graph has 2,880 + 360 = 3,240 presentations, each train-extra-03 graph 1,440 + 360 = 1,800, each new graph 360. (E0076: 3,600, 2,160.)
- **Resumable states.** After updates 898,560 (segment pass 90), 967,680 (pass 180), 1,036,800 (pass 270) and the end state at 1,105,920 (pass 360), at looks 4,680, 5,040, 5,400 and 5,760. All fall on pass and look boundaries and store `lr` 0.0005 and the new stream's generator state.
- **Dense state archive (batch 16).** The EMA and raw states at every 12th look of the segment, looks 4,332, …, 5,760 (120 looks, 480 files, about 48 MB), each SHA-256 in the manifest with its look and arm.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at the earliest EMA development-NLL minimum over all 5,761 looks: E0070's sealed looks 0–2,880, E0073's sealed attempt-02 looks 2,881–4,320 and this record's looks 4,321–5,760. Calibrate its cutoff on 0.01–0.99, ties to the lowest.

**Declared in advance: a minimum in looks 0–4,320.** As in E0076: that seed's candidate is E0073's selected EMA state at its locked cutoff, its E0079 − E0073 is identically zero, the record is not promotable and counts as a valid non-improvement, and this record's own earliest EMA minimum over looks 4,321–5,760 is scored and reported descriptively.

**Control.** E0073 EMA, locked, from `E0073/attempt-02/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Host grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323` | 4312 | 0.62 | 0.9615831710398197 | `393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f` |
| 17 | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7` | 4288 | 0.60 | 0.9624798679724336 | `95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c` |

The mean is 0.9620315, rounded. Assert the per-seed values exactly and the mean within 10⁻⁷.

**Registered secondary.** E0079 raw minus E0073 raw (earliest raw-NLL minimum over 5,761 looks; a raw minimum in looks 0–4,320 is E0073's archived raw selection under the raw-arm rule). E0073 raw at its locked values:

| Seed | Look | Cutoff | Checkpoint | F1 | Host grid |
| --- | ---: | ---: | --- | ---: | --- |
| 7 | 4208 | 0.57 | `461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918` | 0.9602280724793673 | `21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3` |
| 17 | 4124 | 0.54 | `871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5` | 0.9618641920387745 | `7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b` |

**Matched contrast (registered; decides Q16).** E0079 EMA minus E0076 EMA, each at its own selected look and cutoff, graph-paired, from E0076's sealed grids:

| Seed | E0076 EMA look | Cutoff | F1 | Checkpoint SHA-256 | Grid SHA-256 |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 5649 | 0.65 | 0.9629117 | `ed638bc12d6d3b398048e9438f7d3e85fc529cac7d272c5bb333d4a04fc42a35` | `cc17927d898a9367fb9b946e046c9329adb8d80dfc3db5445e843f342da8428f` |
| 17 | 5724 | 0.56 | 0.9633250 | `f7b0f0fd44e583207d880a25268141dd867f202e88a464296e0739323b53097b` | `ac589a066f592074115acc5e1214a7b470e0420a065e99c9a47203777eb11e25` |

The 24,576 pool enters Q16 if this contrast has a positive mean with both seeds positive and E0079 is not promoted.

**Truncation arm (validity gate).** As E0076's:
- **Splice.** Looks 0–2,880 equal E0070's sealed `ema_validation_curve.json` entries bitwise (seed 7 `3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33`, seed 17 `d9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0`) and looks 2,881–4,320 equal all 1,440 entries of E0073's `attempt-02/{seed}/fit/ema_validation_curve.json` bitwise (seed 7 `aa4d9f0e516ae413b3515f91fb2272eb4ca5f5aa6e5ca3ea406726c8b176d410`, seed 17 `ae918c709b69635e77470d1898374f632afc6cef33456628a9d18a881b5be8e6`), for the EMA NLLs, the raw NLLs and the raw hashes; E0073's `spliced_curves.json` (seed 7 `2ae321d0…`, seed 17 `126e2d7f…`, full digests in E0073's manifest) is a cross-check.
- **Selections.** Selection restricted to looks 0–4,320 gives E0073's sealed selections: EMA 4,312 / 4,288, raw 4,208 / 4,124.
- **Re-scores.** E0073's four selected states re-scored at their locked cutoffs give grids bitwise equal to E0073's attempt-02 grids. This is the control replay.

**Descriptive contrasts** (never used for selection or promotion; graph-paired, `default_rng(20261202)`, 10,000 resamples, with intervals, called resolved or unresolved):
- common-cutoff primary: E0079's selected EMA state at E0073's cutoffs (0.62 / 0.60) minus E0073 EMA;
- common-cutoff matched: E0079's selected EMA state at E0076's cutoffs (0.65 / 0.56) minus E0076 EMA;
- E0079 raw − E0076 raw (E0076 raw: looks 5,480 / 5,710, cutoffs 0.53 / 0.55, grids and checkpoints in E0076's manifest);
- E0079 EMA − own raw, against E0076's +0.000255;
- end-of-budget dynamics, both seeds: EMA development-NLL least-squares slope over looks 5,520–5,760 (nats per 100,000 updates), looks between each EMA-NLL minimum and the end, and fixed-cutoff EMA F1 slopes per 10,000 updates at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58); report E0076's values over the same looks from its sealed curves alongside;
- NLL step, EMA and raw, per seed: the minimum over looks 4,321–5,760 with its look minus the minimum over looks 0–4,320, and the look-5,760 value minus the look-4,320 value; E0076's values alongside;
- training loss per look split by original rows (0–6,143), train-extra-03 rows (6,144–12,287) and new rows (12,288–24,575), against E0076's split;
- fragility: the per-graph median delta of the primary, always; the full block if the primary lands within 1 SE of the margin.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch, here or in the CausalSets.jl clone.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0079/attempt-01/`; data under `…/program/data/train-extra-04/` and `…/data/train-extra-05/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`; their paths name the old checkout, and the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0079/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0076's committed sources in `experiments/E0076/`: they resume E0073's end state on this host, assert the loaded lr without setting it, splice curves from E0070 and E0073, replay E0073 as the host control, archive dense states, write the four resumable states, and run the detached pipeline with the memory safeguard and the deadline.

  | Source | SHA-256 |
  | --- | --- |
  | `e0076_base.py` | `99f492a3d55339c622c8253cc06a1f9d9ab84df9ffbbf06f4185da054f30b70e` |
  | `build_runner.py` | `d1c514ea2eae8f02a4af3c43f2063078d9c8b36e7d4b8ac88027f3d1af14118c` |
  | `run_experiment.py` | `57a1625f450303c8b6a63a291d10c44f507884b41659a23b7905459def8e8b41` |
  | `e0076.py` | `94fe3395f1935a1e080faeeed32fbf60e511fd6cdafc0ff9487256decaedf058` |
  | `analysis_extra.py` | `ddd8d89e11bcf7bfcb6540c45f20ed9c1461fea0d0b120f7427bf0a4a768a4ef` |
  | `pipeline.py` | `2092b537933185fc71b83aaeac2aa55b3f768d1652025eb069c4e06d28410b1a` |
  | `seal.py` | `7f079c2c218df63d7d451e67fcacfaa844b10c441ab1c328a242122e7435e5c6` |
  | `verify_seal.py` | `d09407495e305a1fa0a6d683e829897891b06d629fa022bcc7ff497d9a4af12f` |

  E0067's committed sources (`experiments/E0067/`) are the reference for discarding a loaded stream and starting a fresh registered stream on an enlarged pool from a resumed state; E0039's `generate.jl` and `check_data.py` for generation and data checks.

  **Changes:**
  - Discard the loaded stream; start the fresh stream above. Gate it against an independent regeneration of stream passes 1–360 of `randperm(24576)` from `manual_seed(20261216 + seed)`.
  - Extend the pool to 24,576 rows: load train-extra-04 and -05 after checking each file against its manifest; the training cache grows accordingly.
  - Add the matched contrast against E0076 and the descriptive contrasts above; keep E0076's dense archive, resumable states and truncation arm with the new pass arithmetic (768 batches per pass, 360 passes).
  - Drop the E0075 comparator (E0076's descriptive contrast), and use the archive `E0079/attempt-01/`.

  Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their digests. Every other manifest the inherited runner consumes is verified as listed in E0076's `manifest-digest-check.json` (`E0076/attempt-01/`). List each in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0073/attempt-02/artifact-manifest.json` | `f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7` |
  | `E0073/attempt-02/7/fit/resumable_end_state.pt` | `0c2138d1af73a1cea21ff98738f81753cf796b2e135640cfef81d61875ab782a` |
  | `E0073/attempt-02/17/fit/resumable_end_state.pt` | `fef16ae3c1f74731ec151fae7f3dbaef42b9709b1cad4af5af0df0950911891a` |
  | `E0076/attempt-01/artifact-manifest.json` | `326747d574481f7ea9d981e92ffc490cb716f29357d8cfdde27b3d27e7a28e4b` |
  | `E0071/attempt-01/artifact-manifest.json` | `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426` |
  | `E0070/attempt-01/artifact-manifest.json` | `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2` |
  | `H0001/attempt-02/artifact-manifest.json` | `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
  | `data/train-extra-02/artifact-manifest.json` | `4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |

  The train-extra-04 and -05 manifests are produced by this record; their digests go in the report and every later plan.
- **Grid layout.** 64 × 99 (graphs × thresholds). Orient by shape and save as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process, the two seeds as parallel processes. The same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 16](../../proposals/batch-16.md), keeping all of batch 15's and its amendments':
- **Gates are not relaxed.** Every check here runs under a gating key. If any check cannot pass as written, stop before the fit with `preflight_failed`; the coordinator commits an amendment before any fit. Hard-coded `True` entries move from gate dictionaries to `notes`.
- **Same-host references only.** E0070's curves enter as spliced sealed data; E0073 and E0076 are same-host records.
- **Inherited gates, by name.**
  - *Optimizer gate, resumed form:* **kept** as in E0076 (829,440 steps at load, loaded lr 0.0005 asserted, one group of 31 tensors, zero decay, betas (0.9, 0.999), eps 10⁻⁸, amsgrad off, clip 1,000).
  - *Full-pool gate:* **adapted** to the 24,576 pool: 1,536 updates (global passes 2,881 and 2,882) against an independent regeneration of stream passes 1 and 2; the first batch equals the first 32 entries of the fresh generator's pass 1 (not the loaded `next_batch_indices`); each pass covers all 24,576 rows once; pass 2,881 original and 2,882 dual; rows 12,288–24,575 load equal to their generated covers; duals of all rows equal the flipped, transposed originals; a dual-presented batch of new rows passes the training path with a finite loss; the lr log constant at 0.0005.
  - *Cache-prefix gate:* **adapted:** rows 0–12,287 of the 24,576-row cache, original and dual, equal an independent 12,288-row build of E0076's pool, and rows 0–6,143 an independent 6,144-row build.
  - *Frozen-tensor gate:* **kept** (decoder and every frozen tensor equal E0019's start at load, in every scored arm and post-fit).
  - *Closure and input gate:* **kept** as in E0076.
  - *Loaded-state NLL gate:* **kept** (below).
  - *Stream gate:* **replaced** by the fresh-stream regeneration gate (above); E0076's gate against the continued 20261215 stream is dropped because the loaded stream is discarded.
  - *First-update and rate-ratio gates:* not applicable (no schedule, no rate change).

  Any other gate the inherited runner executes stays as it runs in E0076 and is listed by key. A worker that finds a listed gate inapplicable stops with `preflight_failed`.
- **Repair scripts are archived before they run;** later edits get a new file name and a `repair-log.json` entry.
- **Nothing is deleted** under the attempt or data directories. Probe files and scratch states stay under `E0079/attempt-01/` and are sealed; nothing goes to the system temporary directory (the Julia `TMPDIR` is under `~/.cache/quantumgrav-e0079-julia/`).
- **Means and missing values.** Means from exact per-seed values before rounding; every "missing" claim is checked against sealed keys.
- **Training-subset NLL.** Raw and EMA NLL on the first 64 pool rows (original orientation), the first 64 train-extra-03 rows (6,144–6,207) and the first 64 train-extra-04 rows (12,288–12,351), every 12th look and at the selected looks, with presentation counts.
- **Diagnostics.** Error taxonomy and free versus true-prefix gap at the selected cutoffs and at E0073's cutoffs, paired against E0073 EMA; pooled taxonomy counts in `worker-report.md`.
- **Fragility.** As in E0076.
- **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
- **Caps.** 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2), 1 GiB of run artifacts (the data directories do not count). Past the deadline the pipeline terminates its children and seals as `failed_sealed` with `last_error` "deadline".
- **Memory.** 64 GB of RAM. The preflight measures each child's peak RSS with the 24,576-row cache and projects the parallel total; above 48 GiB is a preflight failure (E0076 measured about 9 GiB per fit process). The pipeline polls total RSS at least every 30 s and above 56 GiB terminates and seals as `failed_sealed` with "memory cap".

## Ordered execution and gates

Steps 1–4 are the worker's interactive part. Steps 5–7 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0079/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 2 GiB free, a write probe inside the attempt directory (kept). Check that `data/train-extra-04/` and `data/train-extra-05/` do not yet exist.
   - Set every `experiment_id` to E0079. Scan the copied sources for stale E0076 labels (other than intended references: E0076 is the matched reference), stale E0073 labels (other than control, start state and curve source), any clip other than 1,000, any write to the optimizer's `lr`, any use of the loaded stream generator or `next_batch_indices` in the candidate path, any gate against E0076's continued stream left in the path, and any `tempfile`, system temporary directory or `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines. If this plan is inconsistent or impossible as written, stop before launch and report.
2. **Generation and data checks.** Export the generator, set up Julia, generate train-extra-04 and -05, run checks 1–5 on each, seal each data directory and read it back. Stop on any failure.
3. **Smoke test.** The complete path in `smoke-test/` at a tiny budget: 1,536 updates (two passes) from E0073's end state on the 24,576 pool at 0.0005, including at least one dense-archive write (say which interval). It covers `pipeline.py`'s select, analyse, report and seal stages, is marked `"non_evidential": true`, and gates its stream against the regeneration of stream passes 1–2.
4. **Preflight.**
   - **Loaded state.** For each seed: the file hashes to the digest above; the raw parameters hash to E0073's `raw_state_sha256_by_look` at look 4,320 (seed 7 `6cff5157c8bbaf53de6ea49b9159e7723c16da978c1470694c840053027cc6ff`, seed 17 `64c2007fe79afcdf4376496044ffbc2d1e19a87e3a6bfdfe279140b02979e78e`); `updates` 829,440, `ema_updates` 829,440, `ema_pending` False, `pass_idx` 2,880, `looks_done` 4,321; all 31 tensors at 829,440 Adam steps; one group with lr 0.0005 as loaded, zero decay, betas (0.9, 0.999), eps 10⁻⁸; clip 1,000. The global RNG after loading equals the saved state bitwise.
   - **Gating:** the look-4,320 EMA and raw development NLLs from the loaded state equal E0073's curve values bitwise: seed 7 EMA 26.37264060974121, raw 28.15408706665039; seed 17 EMA 26.108692169189453, raw 27.965150833129883. Key `loaded_state_nll_equals_E0073_look_4320_bitwise`.
   - **Stream (integer).** The candidate's batch indices and orientations equal the independent regeneration from `manual_seed(20261216 + seed)` (preflight: first two passes; post-fit: all 360), with duals exactly on even global passes.
   - **Rate.** The group's `lr` is exactly 0.0005 throughout; no code writes it.
   - **Resume equality (same host).** 192 continuous updates against 96 + save + reload + 96, scratch state under `E0079/attempt-01/preflight/`. lr, raw, EMA, Adam state, the new stream generator state, permutation, position, next-batch indices and global RNG bitwise equal, all gating.
   - **Inherited gates.** As listed above.
   - **Control replay and truncation re-scores.** E0073's four selected states at their locked cutoffs give grids bitwise equal to its attempt-02 grids. E0076's two EMA grids are verified against E0076's manifest (they are not recomputed).
   - **Time projection.** E0076 ran at about 0.235–0.28 s per update per process in parallel. Re-project from the smoke test and preflight on the 24,576 pool, ×1.2. Above 258,600 s, stop and report.
   - **Memory projection.** As above.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, launch nothing.
5. **Fit** (pipeline).
   - Launched detached; `stage: "pipeline"`, `pid`, `heartbeat_utc` at least every 10 minutes and at every stage change; memory polling; two parallel seed processes.
   - Each seed runs once, continuously from the loaded state, for 276,480 Adam calls (updates 829,441–1,105,920) at 0.0005, validating every 192 updates (looks 4,321–5,760).
   - Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record and the report, seal, `failed_sealed`. No retry.
   - Save the segment's selected-look states, the dense archive, the resumable states at 898,560, 967,680 and 1,036,800 and the end state at 1,105,920.
   - **Post-fit checks:** the full stream gate over 360 passes, each covering all 24,576 rows once, duals exactly on even global passes 2,882–3,240; every tensor at 1,105,920 Adam steps; the lr log 0.0005 on all 276,480 updates, zero decay, `max_norm` 1,000; 120 dense looks per arm per seed with raw hashes matching the curve; decoder bitwise frozen; all values finite.
   - **Descriptive outputs:** free F1 every 6th look (raw and EMA, both curve cutoff pairs); training loss and development NLL per look (training loss split three ways as above); training-subset NLLs; pre-clip gradient norm per update and its per-look median, maximum, count above 10⁴ and clip-active fraction; mean raw-to-EMA distance per look; relative L2 distance of the end raw and EMA states from E0073's end state and from E0076's end state (`02a2725d…`, `77f14e75…`, full digests in E0076's manifest).
6. **Select and score** (pipeline). The primary EMA and secondary raw selections over 5,761 spliced looks and the truncation arm; calibrate on 0.01–0.99; score E0073 EMA and raw at their locked cutoffs (control replay); callback equivalence, target substitution, cyclic shuffle and cover validity. Ablation (descriptive): zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob` one at a time at each selected state, score at its cutoff, restore exactly; read as co-adaptation. Diagnostics as above.
7. **Analyse, report and seal** (pipeline).
   - **Primary.** E0079 EMA − E0073 EMA on host grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, SE, graphs favouring the candidate, per-graph median delta.
   - **Matched.** E0079 EMA − E0076 EMA, the same statistics.
   - **Secondaries.** Raw − E0073 raw (registered), EMA − own raw, raw matched − shuffled.
   - **Descriptive.** Everything listed above and the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes (including the data-check summaries and the two data-manifest digests) at its top: commands, paths, digests, runtime, bytes, peak memory, every gate by key, the selection table, all contrasts, diagnostics, deviations and the first unresolved failure.
   - **Seal.** Sealer stdout outside the manifest; `base_commit` and `launch_commit` and the two data-manifest digests in the manifest; checkpoint, dense-archive and resumable-state SHA-256s listed. Seal, read back with `verify_seal.py`, then `stage: "sealed"`. On any failed gate or exception: failure record, report, seal what exists, `failed_sealed` with `last_error`. Never retry; leave no background processes.

## Counting

Promote only if all three hold: the primary EMA gain over E0073 is at least 0.005; both seeds favour the candidate; the paired interval's lower bound is positive. A promotion resets the count to zero and makes E0079 the incumbent. Any other valid completion raises the count from five to six, a numerically unstable fit and the declared case of a minimum in looks 0–4,320 included.

**Q16.** If E0079 is not promoted and E0079 − E0076 has a positive mean with both seeds positive, the 24,576 pool enters Q16 and, under item 5, E0080's base B is E0079's lineage (the only Q16 factor among E0077 and E0079); otherwise Q16 is empty and B is E0076's lineage.
