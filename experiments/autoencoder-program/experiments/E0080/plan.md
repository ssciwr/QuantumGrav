# E0080 batch 16's closing record: E0076's end state resumed for updates 1,105,921–1,382,400 at Adam 0.0005 on the continuation of its stream

## Question and control

This is batch 16's fifth and closing record ([proposal](../../proposals/batch-16.md), item 5). It runs on the Intel host under batch 15's amendments 1 and 2 and batch 16's standing additions.

**The closing rule applied.** Q16 is the set of factors among E0077–E0079 that were not promoted and whose matched contrast had a positive mean with both seeds positive. None qualifies: rate 0.00025 (E0077 − E0076 −0.000524, both seeds negative), the tail average (E0078 − E0076 −0.000119, seeds split) and the 24,576 pool (E0079 − E0076 −0.000028, seeds split). No record of E0076–E0079 was promoted. So **Q16 is empty and the base B is E0076's lineage**: E0080 resumes E0076's end state for updates 1,105,921–1,382,400 on B's continued stream at B's rate, 0.0005, with no other factor, and selection runs over 7,201 looks.

E0076 continued the incumbent lineage at 0.0005 for 276,480 updates and gained +0.001087 [0.000030, 0.002142] over E0073; its EMA NLL was still falling at the end (−0.16 and −0.38 nats per 100,000 updates over looks 5,520–5,760, minima 111 and 36 looks before the end). Does a further 276,480 updates at the same rate on the same stream improve free ordered cover-link F1? The proposal expected +0.001 to +0.004 over E0073 with Q16 factors; with Q16 empty the coordinator expects +0.0005 to +0.0025 over E0073 (−0.0005 to +0.0015 over E0076). The chance of qualifying, which needs +0.005 over E0073, is below 0.03.

**Control: E0073 EMA**, the incumbent, from its sealed attempt-02 host grids. **Matched reference: E0076 EMA** (same host, the identical lineage through look 5,760). E0080 − E0076 is the budget step from 1,105,920 to 1,382,400 updates at 0.0005.

**The change, relative to E0076.** None in the recipe. The run only continues: 276,480 more updates at the same constant rate on the continuation of the same stream.

**How it is run.**
- Load E0076's resumable end state at update 1,105,920 (look 5,760) and restore **everything** in it, as E0076 did for E0073's end state:
  - raw and EMA parameters, `ema_pending` and `ema_updates`;
  - the Adam state (moments, step counts, `lr` 0.0005);
  - the global RNG (`global_rng_state`) and the stream generator `order_state`;
  - the current permutation, the position, the pass counter, the next-batch indices, `looks_done` and `seen`.

  The loaded stream generator is kept, never discarded or reseeded.
- Assert the loaded `lr` is 0.0005. It is **asserted, not set**: no code path writes the group's `lr`. There is no schedule and no rate switch.
- Run updates 1,105,921–1,382,400, with looks 5,761–7,200 every 192 updates.
- Everything else is E0076's recipe: the model and its 31 tensors; Adam betas (0.9, 0.999), eps 10⁻⁸ and no decay; clip `max_norm` 1,000; the loss, EMA 0.99 and the scoring rules.
- Looks 0–5,760 are E0076's sealed spliced curve (E0070's 0–2,880, E0073's 2,881–4,320, E0076's 4,321–5,760), referenced by digest and not recomputed.

**Pool, stream and arithmetic.**
- **Pool.** E0070's (and E0076's) 12,288 rows, unchanged: rows 0–6,143 are E0065's pool in its row order, rows 6,144–12,287 train-extra-03 in E0054's order. train-extra-04 and -05 are not used.
- **Stream.** The per-seed generator `manual_seed(20261215 + seed)`, with `randperm(12288)` per pass cut into 384 batches of 32. E0076 consumed stream passes 1,441–2,160; E0080 consumes stream passes 2,161–2,880 (global passes 3,601–4,320). No archived trace covers these passes, so the reference is an independent regeneration.
- **Segment.** 276,480 updates × 32 / 12,288 = 720 passes. Each graph is presented 720 times in the segment, 360 per orientation. Duals go on even global passes (3,602, …, 4,320); global pass 3,601 is original orientation.
- **Exposure at the end.** Each original pool graph has 3,600 + 720 = 4,320 presentations and each train-extra-03 graph 2,160 + 720 = 2,880.
- **State position (checked by the coordinator on this host for both seeds).** The loaded end state has `updates` 1,105,920, `ema_updates` 1,105,920, `ema_pending` False, `pass_idx` 3,600, `pos` 384, `looks_done` 5,761, `stream` "E0071", 12,288 entries in `seen`, one Adam group with lr 0.0005, betas (0.9, 0.999), eps 10⁻⁸, zero decay, amsgrad off, and 1,105,920 steps on all 31 tensors. A fresh `torch.Generator().manual_seed(20261215 + seed)` advanced 2,160 `randperm(12288)` passes reproduces the loaded `order_state` and `perm` bitwise, and the first 32 entries of its pass 2,161 equal the saved `next_batch_indices`.
- **Resumable states.** After updates 1,175,040 (segment pass 180), 1,244,160 (pass 360), 1,313,280 (pass 540) and the end state at 1,382,400 (pass 720). All fall on pass and look boundaries (looks 6,120, 6,480, 6,840 and 7,200) and store `lr` 0.0005.
- **Dense state archive.** The EMA and raw states at every 12th look of the segment, looks 5,772, 5,784, …, 7,200: 120 looks, 480 files, about 48 MB, each SHA-256 in the manifest with its look and arm.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at the earliest EMA development-NLL minimum over all 7,201 looks: E0076's sealed spliced looks 0–5,760 and this record's looks 5,761–7,200. Calibrate its cutoff on 0.01–0.99, ties to the lowest.

**Declared in advance: a minimum in looks 0–5,760.** The earliest EMA minimum over looks 0–5,760 alone is E0076's own selection (look 5,649 for seed 7, 5,724 for seed 17), which E0076 archived and scored. If a seed's candidate minimum lies in looks 0–5,760:
- that seed's candidate is E0076's selected EMA state, scored by E0076's sealed grid at its locked cutoff, so that seed's E0080 − E0076 is identically zero and its E0080 − E0073 equals E0076 − E0073 for that seed;
- the record is not promotable (the state is a non-promoted earlier record's) and counts as a valid non-improvement; say so;
- this record's own earliest EMA minimum over looks 5,761–7,200 is scored and reported descriptively for that seed.

**Control.** E0073 EMA, locked, from `E0073/attempt-02/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Host grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323` | 4312 | 0.62 | 0.9615831710398197 | `393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f` |
| 17 | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7` | 4288 | 0.60 | 0.9624798679724336 | `95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c` |

The mean is 0.9620315, rounded. Assert the per-seed values exactly and the mean within 10⁻⁷.

**Registered secondary.** E0080 raw minus E0073 raw. E0080 raw is the earliest raw-NLL minimum over 7,201 looks; under the raw-arm rule a raw minimum in looks 0–5,760 is E0076's archived raw selection (looks 5,480 / 5,710) and is a valid raw comparator. E0073 raw at its locked values:

| Seed | Look | Cutoff | Checkpoint | F1 | Host grid |
| --- | ---: | ---: | --- | ---: | --- |
| 7 | 4208 | 0.57 | `461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918` | 0.9602280724793673 | `21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3` |
| 17 | 4124 | 0.54 | `871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5` | 0.9618641920387745 | `7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b` |

**Matched contrast (registered, descriptive for promotion).** E0080 EMA minus E0076 EMA, each at its own selected look and cutoff, graph-paired, from E0076's sealed grids:

| Seed | Arm | Look | Cutoff | F1 | Checkpoint SHA-256 (`fit/segment_best_*.pt`) | Grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 7 | EMA | 5649 | 0.65 | 0.962911662645638 | `ed638bc12d6d3b398048e9438f7d3e85fc529cac7d272c5bb333d4a04fc42a35` | `cc17927d898a9367fb9b946e046c9329adb8d80dfc3db5445e843f342da8428f` |
| 17 | EMA | 5724 | 0.56 | 0.9633249910548329 | `f7b0f0fd44e583207d880a25268141dd867f202e88a464296e0739323b53097b` | `ac589a066f592074115acc5e1214a7b470e0420a065e99c9a47203777eb11e25` |
| 7 | raw | 5480 | 0.53 | 0.9630569061264396 | `2bad15338885b692b4125cdd6443982390ebb9ccf18b487710666089c28303f7` | `c31ba9ce0ec884066d320436c98dd0869154200eea201cfed87d20ae5b9ba62f` |
| 17 | raw | 5710 | 0.55 | 0.962668870575726 | `e8a8aa61471a6bf40d4543f34bf7e24908b57d81b1bb9b1e8850834a6d7e1d1c` | `175e6705737dd39bc1d7ff1b748a952914af9a623b061c5cd2f921b8bcc2574a` |

**Truncation arm (validity gate).**
- **Splice.** The spliced curves' looks 0–5,760 equal E0076's sealed `spliced_curves.json` entries bitwise (seed 7 `99f5ca24a0cba65ecba3cf61f27299d279653b70a7deffbef8cf0ca27f9c5934`, seed 17 `c3f523fddb328acb51dc51cfa592aad6120e6d6310276f9556087f35fbabecd5`; keys `ema_nll_by_look`, `raw_nll_by_look`, `raw_state_sha256_by_look`, 5,761 entries each), and looks 4,321–5,760 equal all 1,440 entries of E0076's `{seed}/fit/ema_validation_curve.json` (seed 7 `3c69374636bf58498a1dd03c3e308b87fd090574903002b02625fea9e84b483b`, seed 17 `12987753ad633bbae1a84eef37ac8a44770a86f50891ae8bc31033400dd0693b`; keys `validation_nll_by_look`, `raw_validation_nll_by_look`, `raw_state_sha256_by_look`). As a cross-check, looks 0–2,880 equal E0070's sealed curve (seed 7 `3d7c003d…`, seed 17 `d9fcdaad…`) and looks 2,881–4,320 E0073's attempt-02 curve (seed 7 `aa4d9f0e…`, seed 17 `ae918c70…`; full digests in E0076's plan).
- **Selections.** Selection restricted to looks 0–5,760 gives E0076's sealed selections (`selection_table` in E0076's `summary.json`): EMA 5,649 / 5,724 and raw 5,480 / 5,710, with the checkpoint digests above.
- **Re-scores (same host).** E0076's four selected states re-scored at their locked cutoffs give grids bitwise equal to E0076's sealed grids (digests above). E0073's four selected states re-scored at their locked cutoffs give grids bitwise equal to E0073's attempt-02 grids (the control replay).

**Descriptive contrasts** (never used for selection or promotion; graph-paired, `default_rng(20261202)`, 10,000 resamples, with intervals, called resolved or unresolved):
- common-cutoff primary: E0080's selected EMA state at E0073's cutoffs (0.62 / 0.60) minus E0073 EMA;
- common-cutoff matched: E0080's selected EMA state at E0076's cutoffs (0.65 / 0.56) minus E0076 EMA;
- E0080 raw − E0076 raw, each at its own look and cutoff;
- E0080 EMA − own raw, against E0076's +0.000255;
- E0080 EMA − E0079 EMA, each at its own look and cutoff, from E0079's sealed grids (`E0079/attempt-01/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`, digests in E0079's manifest `6bc142b1…`), labelled as differing in budget, pool and stream;
- end-of-budget dynamics, both seeds: EMA and raw development-NLL least-squares slopes over looks 6,960–7,200 (nats per 100,000 updates), looks between each EMA-NLL and raw-NLL minimum and the end, and fixed-cutoff EMA and raw F1 slopes per 10,000 updates at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58); E0076's values over looks 5,520–5,760 from its sealed curves alongside;
- NLL step, EMA and raw, per seed: the minimum over looks 5,761–7,200 with its look minus the minimum over looks 0–5,760, and the look-7,200 value minus the look-5,760 value; E0076's step (over looks 4,321–5,760 against 0–4,320) alongside;
- fragility: the per-graph median delta of the primary, always; the full block if the primary lands within 1 SE of the margin.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0080/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`; their paths name the old checkout, and the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0080/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0076's committed sources in `experiments/E0076/`. They resume a state of this lineage on this host, keep the loaded stream, assert the loaded lr without setting it, splice curves, replay E0073 as the host control, archive dense states, write the four resumable states, and run the detached pipeline with the memory safeguard and the deadline.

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

  E0079's committed sources (`experiments/E0079/`) are the reference for the matched contrast against E0076's sealed grids and for the second-generation splice (a predecessor's own spliced file as the source of earlier looks).

  **Changes:**
  - Load E0076's end state at 1,105,920 instead of E0073's; start constants update 1,105,920, `pass_idx` 3,600, stream pass 2,160, `looks_done` 5,761.
  - Gate the stream against an independent regeneration of stream passes 2,161–2,880.
  - Splice looks 0–5,760 from E0076's `spliced_curves.json` (cross-checked against E0076's own segment curve and the E0070 and E0073 curves) and this record's looks 5,761–7,200; selection over 7,201 looks; the declared case covers looks 0–5,760 with E0076's selections.
  - The truncation arm re-scores E0076's four selected states against E0076's grids, and the control replay re-scores E0073's four.
  - Add the matched contrast against E0076 and the descriptive contrasts above; drop E0076's E0075 comparator; compute the end-state distances against E0076's end state and E0073's end state.
  - Use the archive `E0080/attempt-01/`.

  Generate no data. Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their digests. Every other manifest the inherited runner consumes is verified as listed in E0076's `manifest-digest-check.json` (`E0076/attempt-01/`). List each in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0076/attempt-01/artifact-manifest.json` | `326747d574481f7ea9d981e92ffc490cb716f29357d8cfdde27b3d27e7a28e4b` |
  | `E0076/attempt-01/7/fit/resumable_end_state.pt` | `02a2725d7c4b77d2c6a0d481f3ee0186a7278915202f568932b6b2a61431674f` |
  | `E0076/attempt-01/17/fit/resumable_end_state.pt` | `77f14e7517a03c8a0cc3eed416c26b1fccb03bdffec98295b6fd7721582e5804` |
  | `E0076/attempt-01/7/spliced_curves.json` | `99f5ca24a0cba65ecba3cf61f27299d279653b70a7deffbef8cf0ca27f9c5934` |
  | `E0076/attempt-01/17/spliced_curves.json` | `c3f523fddb328acb51dc51cfa592aad6120e6d6310276f9556087f35fbabecd5` |
  | `E0076/attempt-01/7/fit/ema_validation_curve.json` | `3c69374636bf58498a1dd03c3e308b87fd090574903002b02625fea9e84b483b` |
  | `E0076/attempt-01/17/fit/ema_validation_curve.json` | `12987753ad633bbae1a84eef37ac8a44770a86f50891ae8bc31033400dd0693b` |
  | `E0073/attempt-02/artifact-manifest.json` | `f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7` |
  | `E0079/attempt-01/artifact-manifest.json` | `6bc142b17a6807ef6475fc086ebb8a3c7544877dba907bbb2d70cac2129b1dc9` |
  | `E0071/attempt-01/artifact-manifest.json` | `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426` |
  | `E0070/attempt-01/artifact-manifest.json` | `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2` |
  | `H0001/attempt-02/artifact-manifest.json` | `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |

  E0076's selected checkpoints, grids, dense states and end states are listed in E0076's manifest; E0073's in E0073's. Confirm that every entry used matches.
- **Grid layout.** 64 × 99 (graphs × thresholds). Orient by shape and save as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process, the two seeds as parallel processes. The same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 16](../../proposals/batch-16.md), keeping all of batch 15's and its amendments':
- **Gates are not relaxed.** Every check here runs under a gating key. If any check cannot pass as written, stop before the fit with `preflight_failed`; the coordinator commits an amendment before any fit. Hard-coded `True` entries move from gate dictionaries to `notes`.
- **Same-host references only.** E0070's and E0073's curves enter through E0076's sealed splice; E0073, E0076 and E0079 are same-host records.
- **Inherited gates, by name.**
  - *Optimizer gate, resumed form:* **kept** as in E0076, adapted to 1,105,920 steps at load (loaded lr 0.0005 asserted, one group of 31 tensors, zero decay, betas (0.9, 0.999), eps 10⁻⁸, amsgrad off, clip 1,000).
  - *Full-pool gate:* **adapted** to resume from E0076's end state: 768 updates (global passes 3,601 and 3,602) against an independent regeneration of stream passes 2,161 and 2,162; the first batch equals the loaded `next_batch_indices`; each pass covers all 12,288 rows once; pass 3,601 original and 3,602 dual; train-extra-03 rows load equal to their generated covers with E0065's pool prefix unchanged; duals of all rows equal the flipped, transposed originals; a dual-presented batch of train-extra-03 rows passes the training path with a finite loss; the lr log constant at 0.0005.
  - *Cache-prefix gate:* **kept** (rows 0–6,143 of the 12,288-row cache, original and dual, equal an independent 6,144-row build).
  - *Frozen-tensor gate:* **kept** (decoder and every frozen tensor equal E0019's start at load, in every scored arm and post-fit).
  - *Closure and input gate:* **kept** as in E0076.
  - *Loaded-state NLL gate:* **kept**, against E0076's look 5,760 (below).
  - *Stream gate:* **kept** in E0076's form, against the regeneration of stream passes 2,161–2,880.
  - *First-update and rate-ratio gates:* not applicable (no schedule, no rate change).

  Any other gate the inherited runner executes stays as it runs in E0076 and is listed by key. A worker that finds a listed gate inapplicable stops with `preflight_failed`.
- **Global RNG.** The runner restores the loaded global RNG, and the resume gate compares it bitwise as a gating key.
- **Repair scripts are archived before they run;** later edits get a new file name and a `repair-log.json` entry.
- **Nothing is deleted** under the attempt directory. Probe files and scratch states stay under `E0080/attempt-01/` and are sealed; nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`.
- **Means and missing values.** Means from exact per-seed values before rounding; every "missing" claim is checked against sealed keys.
- **Training-subset NLL.** Raw and EMA NLL on the first 64 pool rows (original orientation) and the first 64 train-extra-03 rows (6,144–6,207), every 12th look and at the selected looks, with presentation counts. Exposure at the end: 4,320 and 2,880.
- **Diagnostics.** Error taxonomy and free versus true-prefix gap at the selected cutoffs and at E0073's cutoffs, paired against E0073 EMA; pooled taxonomy counts in `worker-report.md`.
- **Fragility.** The per-graph median delta always; the full block (jackknife minimum, leave-k-out for k = 1, 2, 3, 5, per-seed intervals, both cross-fit conventions, the median-unbiased conditional estimate, and for a promotion the smallest k whose removal of the most favourable graphs drops the gain below the margin) if the primary lands within 1 SE of the margin.
- **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
- **Caps.** 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2), 1 GiB of run artifacts. Past the deadline the pipeline terminates its children and seals as `failed_sealed` with `last_error` "deadline".
- **Memory.** 64 GB of RAM. The preflight measures each child's peak RSS and projects the parallel total; above 48 GiB is a preflight failure (E0076 peaked at 17.1 GiB in total). The pipeline polls total RSS at least every 30 s and above 56 GiB terminates and seals as `failed_sealed` with "memory cap".

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0080/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, a write probe inside the attempt directory (kept).
   - Set every `experiment_id` to E0080. Scan the copied sources for stale E0076 labels (other than intended references: E0076 is the start state, the curve source, the truncation-arm reference and the matched reference), stale E0073 labels (other than control), stale E0075 comparator code, any clip other than 1,000, any write to the optimizer's `lr`, any reseeding or discarding of the loaded stream generator, start constants left at E0073's values (829,440, 2,880, 1,440, 4,321), and any `tempfile`, system temporary directory or `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines. If this plan is inconsistent or impossible as written, stop before launch and report.
2. **Smoke test.** The complete path in `smoke-test/` at a tiny budget: 768 updates (two passes) from E0076's end state at 0.0005, including at least one dense-archive write (say which interval). It covers `pipeline.py`'s select, analyse, report and seal stages, is marked `"non_evidential": true`, and gates its stream against the regeneration of stream passes 2,161–2,162.
3. **Preflight.**
   - **Loaded state.** For each seed: the file hashes to the digest above; the raw parameters hash to E0076's `raw_state_sha256_by_look` at look 5,760 (curve index 1,439: seed 7 `8668f6d79873486ba48e99a2e22c8f13b5ad8f8887dced168523c71db93f28fd`, seed 17 `845857144cc8abc55c8f91a91be96e273b1dc8e7f7998e0059f94e52e9db5416`); `updates` 1,105,920, `ema_updates` 1,105,920, `ema_pending` False, `pass_idx` 3,600, `pos` 384, `looks_done` 5,761; all 31 tensors at 1,105,920 Adam steps; one group with lr 0.0005 as loaded, zero decay, betas (0.9, 0.999), eps 10⁻⁸; clip 1,000. After loading, the global RNG, stream generator state, permutation, position, pass counter and next-batch indices equal the saved values bitwise.
   - **Gating:** the look-5,760 EMA and raw development NLLs from the loaded state equal E0076's curve values (index 1,439) bitwise: seed 7 EMA 25.888389587402344, raw 27.8009033203125; seed 17 EMA 25.270450592041016, raw 27.437660217285156. Key `loaded_state_nll_equals_E0076_look_5760_bitwise`.
   - **Stream (integer).** An independent generator from `manual_seed(20261215 + seed)`, advanced 2,160 passes, matches the loaded `order_state` and `perm`; the first 32 entries of its pass 2,161 equal the saved `next_batch_indices`. The batch indices and orientations of updates 1,105,921–1,382,400 equal the regeneration of stream passes 2,161–2,880 cut into 384 batches of 32, with duals exactly on even global passes (preflight: the first two passes; post-fit: all 720).
   - **Rate.** The group's `lr` is exactly 0.0005 throughout; no code writes it.
   - **Resume equality (same host).** 192 continuous updates against 96 + save + reload + 96, scratch state under `E0080/attempt-01/preflight/`. lr, raw, EMA, Adam state, stream generator state, permutation, position, next-batch indices and global RNG bitwise equal, all gating.
   - **Inherited gates.** As listed above.
   - **Truncation re-scores and control replay (same host).** E0076's and E0073's four selected states each at their locked cutoffs give grids bitwise equal to their sealed grids (digests above).
   - **Time projection.** E0076 ran at 0.259–0.260 s per update per process, E0079 at 0.240–0.244; at 0.28 s, 276,480 updates take 77,414 s, or 92,897 s at ×1.2. Re-project from the smoke test and preflight, ×1.2. Above 258,600 s, stop and report.
   - **Memory projection.** As above.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, launch nothing.
4. **Fit** (pipeline).
   - Launched detached; `stage: "pipeline"`, `pid`, `heartbeat_utc` at least every 10 minutes and at every stage change; memory polling; two parallel seed processes.
   - Each seed runs once, continuously from the loaded state, for 276,480 Adam calls (updates 1,105,921–1,382,400) at 0.0005, validating every 192 updates (looks 5,761–7,200).
   - Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record and the report, seal, `failed_sealed`. No retry.
   - Save the segment's selected-look states, the dense archive, the resumable states at 1,175,040, 1,244,160 and 1,313,280 and the end state at 1,382,400.
   - **Post-fit checks:** the full stream gate over 720 passes, each covering all 12,288 rows once, duals exactly on even global passes 3,602–4,320; every tensor at 1,382,400 Adam steps; the lr log 0.0005 on all 276,480 updates, zero decay, `max_norm` 1,000; 120 dense looks per arm per seed with raw hashes matching the curve; decoder bitwise frozen; all values finite.
   - **Descriptive outputs:** free F1 every 6th look (raw and EMA, both curve cutoff pairs); training loss and development NLL per look (training loss split by original rows and train-extra-03 rows); training-subset NLLs; pre-clip gradient norm per update and its per-look median, maximum, count above 10⁴ and clip-active fraction; mean raw-to-EMA distance per look; relative L2 distance of the end raw and EMA states from E0076's end state and from E0073's end state (`0c2138d1…`, `fef16ae3…`, full digests in E0073's manifest).
5. **Select and score** (pipeline). The primary EMA and secondary raw selections over 7,201 spliced looks and the truncation arm; calibrate on 0.01–0.99; score E0073 EMA and raw at their locked cutoffs (control replay) and E0076's four selected states at theirs; callback equivalence, target substitution, cyclic shuffle and cover validity. Ablation (descriptive): zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob` one at a time at each selected state, score at its cutoff, restore exactly; read as co-adaptation. Diagnostics as above.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0080 EMA − E0073 EMA on host grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, SE, graphs favouring the candidate, per-graph median delta.
   - **Matched.** E0080 EMA − E0076 EMA, the same statistics.
   - **Secondaries.** Raw − E0073 raw (registered), EMA − own raw, raw matched − shuffled.
   - **Descriptive.** Everything listed above and the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top: commands, paths, digests, runtime, bytes, peak memory, every gate by key, the selection table, all contrasts, diagnostics, deviations and the first unresolved failure.
   - **Seal.** Sealer stdout outside the manifest; `base_commit` and `launch_commit` in the manifest; checkpoint, dense-archive and resumable-state SHA-256s listed. Seal, read back with `verify_seal.py`, then `stage: "sealed"`. On any failed gate or exception: failure record, report, seal what exists, `failed_sealed` with `last_error`. Never retry; leave no background processes.

## Counting

Promote only if all three hold: the primary EMA gain over E0073 is at least 0.005; both seeds favour the candidate; the paired interval's lower bound is positive. A promotion resets the count to zero and makes E0080 the incumbent. Any other valid completion raises the count from six to seven, a numerically unstable fit and the declared case of a minimum in looks 0–5,760 included.

E0080 closes batch 16. The batch-16 review (E0076–E0080) runs before any further experiment. If E0080 is not promoted, the count is 7, and per the proposal that review should recommend stopping and running C0002.
