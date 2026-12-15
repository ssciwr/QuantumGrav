# E0077 the same segment at half the rate: E0073's end state resumed for updates 829,441–1,105,920 at Adam 0.00025

## Question and control

This is batch 16's second record ([proposal](../../proposals/batch-16.md), item 2). It runs on the Intel host under batch 15's amendments 1 and 2 and batch 16's standing additions. E0076 continued E0073's end state for 276,480 updates at constant Adam 0.0005 and gained +0.001087 [0.000030, 0.002142] over E0073 (both seeds positive, count 3; the saturation trigger did not trip). Its raw iterate stayed noisy (raw NLL at look 5,760 about 1.9 nats above the raw minimum) and EMA − own raw fell to +0.0003. Does the same segment at half the rate, from the same state on the identical stream, improve free ordered cover-link F1? Expected: −0.0005 to +0.001 over E0076, so about +0.0006 to +0.002 over E0073. The chance of qualifying, which needs +0.005 over E0073, is below 0.02.

**Control: E0073 EMA**, the incumbent. Its sealed attempt-02 grids are native host grids.

**Matched reference: E0076 EMA** (same host, same start state, identical stream and budget; only the rate differs). E0077 − E0076 is the rate contrast at this budget. It is descriptive for promotion, but it is the registered input to batch 16's items 3–5: "E0077 − E0076 positive with both seeds positive" (each at its own selected look and cutoff) picks E0077's lineage as B16 for E0078 and the batch-64 arm for E0079.

**The change, relative to E0076.** Only the Adam rate on updates 829,441–1,105,920 changes, from 0.0005 to 0.00025. Nothing else changes.

**How it is run.**
- Load E0073's resumable end state at update 829,440 (look 4,320) and restore **everything** in it, as E0076 did:
  - raw and EMA parameters, `ema_pending` and `ema_updates`;
  - the Adam state (moments, step counts, `lr` 0.0005);
  - the global RNG (`global_rng_state`) and the stream generator `order_state`;
  - the current permutation, the position, the pass counter, the next-batch indices, `looks_done` and `seen`.

  The loaded stream generator is kept, never discarded or reseeded.
- Assert the loaded `lr` is 0.0005, then set the single parameter group's `lr` to 0.00025 **once**, before the first `optimizer.step()`, as E0073 set 0.0005 after asserting 0.001 (`LR_NEW` in E0073 attempt-02's runner). The coordinator checked on this host that `0.00025 == 0.0005/2` in double precision and that `np.float32(0.00025) == np.float32(0.0005)/2`. No other code path writes the rate; there is no schedule.
- A state saved inside this record's segment (update > 829,440) carries lr 0.00025, asserted at load and never set.
- Run updates 829,441–1,105,920, with looks 4,321–5,760 every 192 updates.
- Everything else is E0073's recipe:
  - the model and its 31 tensors;
  - Adam betas (0.9, 0.999), eps 10⁻⁸ and no decay;
  - clip `max_norm` 1,000;
  - the loss, EMA 0.99 and the scoring rules.
- Looks 0–2,880 are E0070's sealed curve and looks 2,881–4,320 E0073's sealed attempt-02 curve, referenced by digest and not recomputed.

**Pool, stream and arithmetic.** All as E0076's:
- **Pool.** E0070's 12,288 rows, unchanged: rows 0–6,143 are E0065's pool in its row order, rows 6,144–12,287 train-extra-03 in E0054's order.
- **Stream.** The per-seed generator `manual_seed(20261215 + seed)`, with `randperm(12288)` per pass cut into 384 batches of 32. E0077 consumes stream passes 1,441–2,160 (global passes 2,881–3,600), exactly as E0076 did. E0076's sealed `actual_update_trace.json` (`first_update` 829,441, 276,480 batches) is the archived reference, and an independent regeneration is the second.
- **Segment.** 276,480 updates × 32 / 12,288 = 720 passes. Each graph is presented 720 times in the segment, 360 per orientation. Duals go on even global passes (2,882, …, 3,600); global pass 2,881 is original orientation.
- **Exposure at the end.** Each original pool graph has 3,600 presentations and each train-extra-03 graph 2,160.
- **State position.** As checked for E0076 on this host: the loaded end state has `updates` 829,440, `ema_updates` 829,440, `ema_pending` False, `pass_idx` 2,880, `pos` 384, `looks_done` 4,321, one Adam group with lr 0.0005, betas (0.9, 0.999), eps 10⁻⁸, zero decay, and 829,440 steps on all 31 tensors; E0076's preflight confirmed the stream regeneration bitwise.
- **Resumable states.** After updates 898,560, 967,680, 1,036,800 and the end state at 1,105,920 (looks 4,680, 5,040, 5,400 and 5,760). All store `lr` 0.00025.
- **Dense state archive (batch 16).** The EMA and raw parameter states at every 12th look of the segment, looks 4,332, 4,344, …, 5,760: 120 looks, 240 files per seed and 480 in all, about 48 MB, each SHA-256 in the manifest with its look and arm. The last 30 EMA files (looks 5,412–5,760) are E0078's declared input if B16 is E0077's lineage.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at the earliest EMA development-NLL minimum over all 5,761 looks: E0070's sealed looks 0–2,880, E0073's sealed looks 2,881–4,320 and this record's looks 4,321–5,760. Calibrate its cutoff on 0.01–0.99, with ties going to the lowest.

**Declared in advance: a minimum in looks 0–4,320.** As in E0076: if a seed's candidate minimum lies in looks 0–4,320, that seed's candidate is E0073's selected EMA state, scored by E0073's sealed grid at its locked cutoff, so that seed's E0077 − E0073 is identically zero; the record cannot satisfy "both seeds favour the candidate", is not promotable and counts as a valid non-improvement. This record's own earliest EMA minimum over looks 4,321–5,760 is then scored and reported descriptively for that seed, and it is the state used in E0077 − E0076.

**Control.** E0073 EMA, locked, from its sealed attempt-02 grids at `E0073/attempt-02/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Host grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323` | 4312 | 0.62 | 0.9615831710398197 | `393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f` |
| 17 | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7` | 4288 | 0.60 | 0.9624798679724336 | `95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c` |

The mean is 0.9620315, rounded. Assert the per-seed values exactly, and the mean only within 10⁻⁷.

**Registered secondary.** E0077 raw minus E0073 raw. E0077 raw is the earliest raw-NLL minimum over 5,761 looks; under batch 16's raw-arm rule a raw minimum in looks 0–4,320 is E0073's archived raw selection and the seed's raw delta is identically zero. E0073 raw at its locked values:

| Seed | Look | Cutoff | Checkpoint | F1 | Host grid |
| --- | ---: | ---: | --- | ---: | --- |
| 7 | 4208 | 0.57 | `461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918` | 0.9602280724793673 | `21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3` |
| 17 | 4124 | 0.54 | `871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5` | 0.9618641920387745 | `7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b` |

**Matched reference (sealed, same host).** E0076 EMA and raw, from `E0076/attempt-01/{seed}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (manifest `326747d5…`):

| Seed | Arm | Look | Cutoff | F1 (exact) | Checkpoint | Host grid |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 7 | EMA | 5649 | 0.65 | 0.962911662645638 | `ed638bc12d6d3b398048e9438f7d3e85fc529cac7d272c5bb333d4a04fc42a35` | `cc17927d898a9367fb9b946e046c9329adb8d80dfc3db5445e843f342da8428f` |
| 17 | EMA | 5724 | 0.56 | 0.9633249910548329 | `f7b0f0fd44e583207d880a25268141dd867f202e88a464296e0739323b53097b` | `ac589a066f592074115acc5e1214a7b470e0420a065e99c9a47203777eb11e25` |
| 7 | raw | 5480 | 0.53 | 0.9630569061264396 | `2bad15338885b692b4125cdd6443982390ebb9ccf18b487710666089c28303f7` | `c31ba9ce0ec884066d320436c98dd0869154200eea201cfed87d20ae5b9ba62f` |
| 17 | raw | 5710 | 0.55 | 0.962668870575726 | `e8a8aa61471a6bf40d4543f34bf7e24908b57d81b1bb9b1e8850834a6d7e1d1c` | `175e6705737dd39bc1d7ff1b748a952914af9a623b061c5cd2f921b8bcc2574a` |

E0076 EMA's mean is 0.9631183. Re-scoring E0076's two selected EMA checkpoints at their cutoffs must give grids bitwise equal to these (the matched-reference replay, a gate).

**Truncation arm (validity gate).** As E0076's:
- **Splice.** Looks 0–2,880 equal E0070's sealed `ema_validation_curve.json` entries bitwise (seed 7 file `3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33`, seed 17 `d9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0`), and looks 2,881–4,320 equal all 1,440 entries of E0073's sealed `E0073/attempt-02/{seed}/fit/ema_validation_curve.json` bitwise (seed 7 `aa4d9f0e516ae413b3515f91fb2272eb4ca5f5aa6e5ca3ea406726c8b176d410`, seed 17 `ae918c709b69635e77470d1898374f632afc6cef33456628a9d18a881b5be8e6`), for the EMA NLLs (`validation_nll_by_look`), the raw NLLs (`raw_validation_nll_by_look`) and the raw hashes (`raw_state_sha256_by_look`). E0076's `spliced_curves.json` (seed 7 `99f5ca24a0cba65ecba3cf61f27299d279653b70a7deffbef8cf0ca27f9c5934`, seed 17 `c3f523fddb328acb51dc51cfa592aad6120e6d6310276f9556087f35fbabecd5`) holds the same values for looks 0–4,320 and is a cross-check.
- **Selections.** Selection restricted to looks 0–4,320 gives E0073's sealed selections: EMA looks 4,312 / 4,288 and raw looks 4,208 / 4,124, with the checkpoint digests above.
- **Re-scores (same host).** Re-scoring E0073's four archived selected states at their locked cutoffs gives grids bitwise equal to E0073's sealed attempt-02 grids (the control replay).

**Descriptive contrasts.** Never used for selection or promotion. All graph-paired, `default_rng(20261202)`, 10,000 resamples, reported with intervals and called resolved or unresolved, from sealed grids verified against their manifests:
- **E0077 EMA − E0076 EMA** (the matched rate contrast), each at its own look and cutoff; also at E0076's cutoffs (0.65 / 0.56). Report the per-seed deltas and whether both are positive (the batch-16 decision input above).
- **E0077 raw − E0076 raw**, each at its own look and cutoff.
- **Common-cutoff primary:** E0077's selected EMA state at E0073's cutoffs (0.62 / 0.60) minus E0073 EMA.
- **E0077 EMA − own raw**, against E0076's +0.000255 and E0073's +0.000985.
- **End-of-budget dynamics**, for both seeds: the EMA and raw development-NLL least-squares slopes over looks 5,520–5,760 (nats per 100,000 updates); the looks between each seed's EMA and raw minima and the end; the fixed-cutoff EMA and raw F1 slopes over the same looks per 10,000 updates at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58). Report E0076's values alongside from its sealed curves (EMA-NLL slopes −0.16 and −0.38, raw −0.01 and −0.57; EMA minima 111 and 36 looks before the end).
- **NLL step over the segment,** EMA and raw, per seed: the minimum over looks 4,321–5,760 with its look, minus the minimum over looks 0–4,320; the look-5,760 value minus the look-4,320 value; and the same quantities' differences from E0076's.
- **Fragility** (batch 16): the per-graph median delta of the primary, always; the full block if the primary lands within 1 SE of the margin.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0077/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. Their paths name the old checkout; the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0077/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0076's committed sources in `experiments/E0076/` (commit `e7b61c1`). They restore E0073's end state on this host, splice curves from E0070 and E0073, replay E0073 as the host control, write the dense archive and the four resumable states, run the truncation arm, use H0001's `historical-shim/`, and run the detached pipeline with the memory safeguard and the deadline.

  | Source (`experiments/E0076/`) | SHA-256 |
  | --- | --- |
  | `e0076_base.py` | `99f492a3d55339c622c8253cc06a1f9d9ab84df9ffbbf06f4185da054f30b70e` |
  | `build_runner.py` | `d1c514ea2eae8f02a4af3c43f2063078d9c8b36e7d4b8ac88027f3d1af14118c` |
  | `run_experiment.py` | `57a1625f450303c8b6a63a291d10c44f507884b41659a23b7905459def8e8b41` |
  | `e0076.py` | `94fe3395f1935a1e080faeeed32fbf60e511fd6cdafc0ff9487256decaedf058` |
  | `analysis_extra.py` | `ddd8d89e11bcf7bfcb6540c45f20ed9c1461fea0d0b120f7427bf0a4a768a4ef` |
  | `pipeline.py` | `2092b537933185fc71b83aaeac2aa55b3f768d1652025eb069c4e06d28410b1a` |
  | `seal.py` | `7f079c2c218df63d7d451e67fcacfaa844b10c441ab1c328a242122e7435e5c6` |
  | `verify_seal.py` | `d09407495e305a1fa0a6d683e829897891b06d629fa022bcc7ff497d9a4af12f` |

  E0073's committed attempt-02 sources are the reference for the single rate switch (`LR_NEW` in `build_runner.py`, `d7ce887461a5a0fdfd128f0f2cb33038e575423a9ce066de8869cc4102db0c9b`) and the rate-ratio gate (`rate_ratio_gate` in `e0073.py`, `5394c543a982245416bfb0717e635ca811b5f2676e3b8b770193a1bccdf0194e`).

  **Changes, relative to E0076:**
  - Add the single rate switch: after the loaded lr-0.0005 assertion, set the group's lr to 0.00025 once before the first step; states saved inside the segment carry 0.00025 (asserted at load).
  - Gate the per-update lr log at 0.00025 instead of 0.0005; the full-pool gate's lr log likewise.
  - Add the rate-ratio gate (below), adapted from E0073's to 0.00025 against 0.0005 at update 829,441.
  - Add the stream gate against E0076's archived `actual_update_trace.json` (in addition to the independent regeneration).
  - Add E0076 as the matched reference: its grid and checkpoint verification, the matched-reference replay and the descriptive contrasts above.
  - Use the archive `E0077/attempt-01/` and relabel `experiment_id` to E0077.

  Generate no data. Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the inherited runner consumes must be verified against its digest as listed in E0076's `manifest-digest-check.json` (`E0076/attempt-01/`, 32 rows). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0076/attempt-01/artifact-manifest.json` | `326747d574481f7ea9d981e92ffc490cb716f29357d8cfdde27b3d27e7a28e4b` |
  | `E0076/attempt-01/7/fit/actual_update_trace.json` | `52e8d739a6ad0bc4024138ddbf76f3c1e30024c766ea617a7f4d54d068b7b5e6` |
  | `E0076/attempt-01/17/fit/actual_update_trace.json` | `33b9e4ccd3b19a45b725094c765e92dc981daeb5a39f118129d571863c83f460` |
  | `E0076/attempt-01/7/fit/ema_validation_curve.json` | `3c69374636bf58498a1dd03c3e308b87fd090574903002b02625fea9e84b483b` |
  | `E0076/attempt-01/17/fit/ema_validation_curve.json` | `12987753ad633bbae1a84eef37ac8a44770a86f50891ae8bc31033400dd0693b` |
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

  E0076's grids, selected checkpoints, curves and end states are listed in E0076's manifest; E0073's in E0073's; E0070's curve files in E0070's. Confirm that every entry used matches.
- **Grid layout.** Grids are 64 × 99 (graphs × thresholds). Orient by shape, and save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process, with the two seeds as parallel processes. Use the same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 16](../../proposals/batch-16.md) and E0076's plan:
- **Gates are not relaxed.** Every check is implemented under a gating key. If any check cannot pass as written, stop before the fit with `preflight_failed` and report; the coordinator commits a plan amendment before any fit. Hard-coded `True` entries are moved out of gate dictionaries into a `notes` field.
- **Same-host references only.** E0070's curves (spliced data), E0073, E0075 and E0076 are same-host records or sealed curve files; no contrast crosses hosts.
- **Feasibility (coordinator).** Every gate is an integer or file equality, a same-host bitwise equality, a bitwise comparison against a sealed host-produced file named here, or the rate-ratio bound, which E0073 passed on this host for 0.0005 against 0.001 (the same power-of-two argument applies). The loaded-state NLL equality held bitwise in E0076's preflight for the same state.
- **Inherited gates, by name.**
  - *Optimizer gate, resumed form:* **kept** as in E0076 (`optimizer_gate` in `e0076.py`), with the loaded lr 0.0005 asserted before the switch and the group's lr 0.00025 after it.
  - *Full-pool gate:* **kept** as adapted in E0076 (768 updates, global passes 2,881 and 2,882, against the regeneration of stream passes 1,441 and 1,442), with the lr log constant at 0.00025, and its 768 batches also equal to the first 768 entries of E0076's archived trace.
  - *Cache-prefix gate:* **kept**.
  - *Frozen-tensor gate:* **kept**.
  - *Closure and input gate:* **kept**.
  - *Rate-ratio gate:* **added** (below). *First-update gate:* not applicable (no schedule).

  Any other gate the inherited runner executes stays as it runs in E0076, and the report lists it by key. A worker that finds a listed gate inapplicable stops with `preflight_failed`.
- **Global RNG.** Restored at load; the resume gate compares it bitwise as a gating key.
- **Repair scripts are archived before they run,** with any later edit under a new file name and its own `repair-log.json` entry.
- **Nothing is deleted.** Nothing under the attempt directory is deleted, inherited code and scratch files included; nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`. Write status updates in place or with a sealed-excluded scratch name that is never removed.
- **Means and missing values.** Means from exact per-seed values before rounding. Every "missing" claim is checked against the sealed keys.
- **Training-subset NLL.** Raw and EMA NLL on the first 64 pool rows in original orientation and on the first 64 train-extra-03 rows (pool rows 6,144–6,207), every 12th look and at the selected looks, with the presentation counts, alongside E0076's values at its selected looks.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0073's cutoffs (0.62, 0.60), paired against E0073 EMA, and at the selected cutoffs paired against E0076 EMA. Report the pooled taxonomy counts in `worker-report.md`.
- **Fragility.** Per-graph median delta always; the full block (jackknife minimum; leave-k-out for k = 1, 2, 3, 5 both ways and, for a promotion, the smallest k that drops the gain below the margin; per-seed intervals; both cross-fit conventions; the median-unbiased conditional estimate) if the primary lands within 1 SE of the margin.
- **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
- **Caps.** 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2), 1 GiB of run artifacts. Past the deadline the pipeline terminates its children and seals as `failed_sealed` with `last_error` "deadline".
- **Memory.** 64 GB of RAM (CYCLE.md safeguard): projection above 48 GiB fails preflight; above 56 GiB during the run the pipeline terminates its children and seals as `failed_sealed` with "memory cap". E0076 peaked at 17.1 GiB in total (about 9.0 GiB per fit process).

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0077/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside the attempt directory (kept).
   - Set every `experiment_id` to E0077.
   - Scan the copied sources for the following, and fix or report each:
     - stale E0076 labels, other than intended references (E0076 is the matched reference);
     - stale E0073 labels other than intended references (E0073 is the control, the start state and a curve source);
     - any clip value other than 1,000 in the candidate path;
     - any write to the optimizer's `lr` other than the single switch to 0.00025, any schedule hook, and any rate other than 0.0005 (loaded) and 0.00025 (trained);
     - any reseeding or discarding of the loaded stream generator;
     - any use of `tempfile` or the system temporary directory, or any `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path in `smoke-test/` at a tiny budget: 768 updates (two passes) from E0073's end state at 0.00025, including at least one dense-archive write (say which interval). This covers `pipeline.py`'s select, analyse, report and seal stages, **including the non-declared candidate path** (if the smoke's selections fall in looks 0–4,320, force the analyse stage through the own-segment path once on smoke data and say so; E0076's smoke did not exercise it). Mark it `"non_evidential": true`, and gate its stream against the regeneration of stream passes 1,441–1,442 and the first 768 entries of E0076's trace.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0073's end state.
     - The file hashes to the digest above, and its raw parameters hash to E0073's `raw_state_sha256_by_look` entry for look 4,320 (curve index 1,439): seed 7 `6cff5157c8bbaf53de6ea49b9159e7723c16da978c1470694c840053027cc6ff`, seed 17 `64c2007fe79afcdf4376496044ffbc2d1e19a87e3a6bfdfe279140b02979e78e`.
     - The counters, Adam state (829,440 steps on all 31 tensors, one group, lr 0.0005 as loaded, zero decay, betas (0.9, 0.999), eps 10⁻⁸) and clip 1,000 are as listed under State position. After loading, the global RNG, stream generator state, permutation, position, pass counter and next-batch indices equal the saved values bitwise.
     - **Gating:** the look-4,320 EMA and raw development NLLs evaluated from the loaded state equal E0073's curve values (index 1,439) bitwise: seed 7 EMA 26.37264060974121 and raw 28.15408706665039, seed 17 EMA 26.108692169189453 and raw 27.965150833129883. Gating key `loaded_state_nll_equals_E0073_look_4320_bitwise`.
   - **Stream (integer).**
     - An independent generator from `manual_seed(20261215 + seed)`, advanced 1,440 passes, matches the loaded `order_state` and `perm`; the first 32 entries of its pass 1,441 equal the saved `next_batch_indices`. Global pass 2,881 is original orientation and 2,882 dual.
     - The batch indices and orientations of updates 829,441–1,105,920 must equal both the regeneration of stream passes 1,441–2,160 and E0076's archived `actual_update_trace.json` (`first_update` 829,441, 276,480 batches), with duals exactly on even global passes. The preflight checks the first two passes; the post-fit check covers all 720.
   - **Rate.** The loaded group's `lr` is exactly 0.0005 before the switch and exactly 0.00025 after it, and `0.00025 == 0.0005/2` holds in double precision.
   - **Rate-ratio gate (same host).** From two independent loads of E0073's end state, run one update (829,441) on the same batch, one at lr 0.00025 and one at lr 0.0005. Gate on:
     - the Adam `exp_avg`, `exp_avg_sq` and step counts bitwise equal between the two;
     - the batch, global RNG and stream generator state equal between the two, and the frozen tensors unchanged;
     - for every element of the 31 raw tensors, with p₀ the loaded value, Δ_q = p(0.00025) − p₀ and Δ_h = p(0.0005) − p₀ computed in float64 from the float32 values: |Δ_q − 0.5 Δ_h| ≤ 10⁻⁵ |Δ_h| + ulp₃₂(p₀), with ulp₃₂(p₀) = `np.spacing(np.float32(|p₀|))`. Report the largest ratio of the left side to the bound and the Adam path in use.

     **Feasibility.** As registered for E0073: in torch 2.2.2's single-tensor CPU Adam path the step value is −lr/bias_correction1; halving the rate halves it exactly, so the two updates differ only in the float32 rounding of p₀ + step, below 0.75 ulp₃₂(p₀) + 2·10⁻⁷ |Δ_h|. E0073 passed this gate on this host for 0.0005 against 0.001.
   - **Resume equality (same host).** For each seed, compare 192 continuous updates at 0.00025 against 96 + save + reload + 96. The scratch state goes under `E0077/attempt-01/preflight/`. The lr, raw, EMA, Adam state, stream generator state, permutation, position, next-batch indices and **global RNG** must be bitwise equal, all under gating keys.
   - **Inherited gates.** As listed by name under Standing additions.
   - **Control replay and truncation re-scores (same host).** Replay E0073's EMA and raw selected checkpoints at their locked cutoffs; the grids must equal E0073's attempt-02 grids bitwise.
   - **Matched-reference replay (same host).** Replay E0076's EMA and raw selected checkpoints at their cutoffs; the grids must equal E0076's sealed grids bitwise (digests above).
   - **Time projection.** E0076's parallel fit ran at 0.259 and 0.260 s per update (72,370 s for the fit stage). At 0.260 s, 276,480 updates take 71,885 s, or 86,262 s (24.0 h) at ×1.2. Re-project from the smoke test and preflight and multiply by 1.2. If the result exceeds 258,600 s, stop and report.
   - **Memory projection.** Use the rule under Standing additions.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached. It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, polls memory, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Each seed runs once, continuously from the loaded state, for 276,480 Adam calls (updates 829,441–1,105,920) at 0.00025, with a validation every 192 updates (looks 4,321–5,760).
   - Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record and the report, seal, and set `stage: "failed_sealed"`. Do not retry.
   - Save the EMA and raw states at the segment's selected looks, the dense archive every 12 looks, the resumable states at 898,560, 967,680 and 1,036,800, and the end state at 1,105,920.
   - **Post-fit checks:**
     - the full stream gate over all 720 passes, against the regeneration and E0076's archived trace, each pass covering all 12,288 rows once, with duals exactly on even global passes 2,882–3,600;
     - every tensor at 1,105,920 Adam steps;
     - the per-update lr log equal to 0.00025 on all 276,480 updates, with zero decay and `max_norm` 1,000;
     - 120 dense-archive looks per arm per seed, each raw file's parameter hash equal to the curve's `raw_state_sha256_by_look` entry at that look;
     - the decoder bitwise frozen;
     - all values finite.
   - **Descriptive outputs:**
     - free F1 every 6th look, raw and EMA, at both curve cutoff pairs;
     - training loss and development NLL per look, with training loss split by original rows and train-extra-03 rows;
     - the training-subset NLLs;
     - the pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction;
     - the mean raw-to-EMA parameter distance per look;
     - the relative L2 distance of the end raw and EMA states from E0073's end state and from E0076's end state (`02a2725d7c4b77d2c6a0d481f3ee0186a7278915202f568932b6b2a61431674f`, `77f14e7517a03c8a0cc3eed416c26b1fccb03bdffec98295b6fd7721582e5804`).
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over the 5,761 spliced looks under the rules above, and run the truncation arm.
   - Calibrate the cutoff of each selected segment state on 0.01–0.99.
   - Score E0073 EMA and raw at their locked cutoffs (the control replay) and E0076 EMA and raw at theirs (the matched-reference replay). Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected segment state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly. Read the results as co-adaptation.
   - Run the diagnostics as under Standing additions.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0077 EMA minus E0073 EMA on host grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, bootstrap SE, the count of graphs favouring the candidate and the per-graph median delta.
   - **Secondaries.** Raw minus E0073 raw (registered), EMA minus own raw, and raw matched minus shuffled.
   - **Descriptive.** All contrasts and dynamics listed above, including E0077 − E0076 with the decision flag `E0077_minus_E0076_positive_both_seeds`, and the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top. It covers commands, paths, digests, runtime, bytes and peak memory, every gate by key, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest, and list the checkpoint, dense-archive and resumable-state SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception, write a failure record and the report, seal what exists, and set `stage: "failed_sealed"` with `last_error`. Never retry, and leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain over E0073 is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

A promotion resets the count to zero and makes E0077 the incumbent. Any other valid completion raises the count from three to four, a numerically unstable fit and the declared case of a minimum in looks 0–4,320 included. E0077 is batch 16's second counted record. No saturation trigger is registered for E0077; batch 16 continues with E0078 under the proposal's B16 rule.
