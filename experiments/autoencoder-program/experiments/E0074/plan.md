# E0074 the 6,144-graph lineage continued: E0068's end state resumed for updates 552,961–829,440 at Adam 0.001

## Question and control

This is batch 15's fourth follow-up ([proposal](../../proposals/batch-15.md), item 4, lowest priority). It runs on the Intel host under amendments 1 and 2. E0068 ran E0065's recipe for updates 276,481–552,960 on the 6,144-graph pool at constant Adam 0.001 and gained +0.002547 over E0066. E0071 continued the 12,288-graph lineage (E0070) for updates 552,961–829,440 at 0.001 and gained +0.004159; E0073, the same continuation at 0.0005, was promoted at +0.005440. Does continuing the 6,144-graph lineage (E0068's end state, its own stream) for the same 276,480 updates at 0.001 improve free ordered cover-link F1? Item 4 expected −0.002 to +0.001 against E0071. Against the new incumbent E0073 that is about −0.0035 to −0.0005. The chance of qualifying is below 0.05.

**Control.** E0073's EMA states, the incumbent since 2026-12-12 (batch 15's common basis: records re-base on any promotion). E0073 ran on this host, so its sealed grids are native host grids and need no re-scoring.

**Matched reference.** E0071 (arm64): a different start state and pool (E0070's end state, the 12,288-graph pool and its stream) at the same rate, budget and update range. E0074 − E0071 is descriptive. It contains the pool and lineage effect, a batch-stream redraw **and** the cross-host drift; report it next to H0001's host noise on a constant-rate tail (T − E0070 −0.000212 [−0.000524, 0.000019]). E0071's selected states re-score bitwise on this host at their cutoffs (H0001 S arm), so its grids are taken from H0001's host files.

**The change, relative to E0071.** The start state is E0068's end state instead of E0070's, and the pool and stream are E0068's (6,144 graphs, its own per-seed permutation stream continued) instead of E0071's 12,288-graph stream. The rate (constant 0.001), budget, update range, looks, recipe and scoring are E0071's.

**How it is run.**
- Load E0068's resumable end state (update 552,960, look 2,880) and restore **everything** in it:
  - raw and EMA parameters;
  - the Adam state (moments, step counts, `lr` 0.001);
  - the global RNG (`global_rng_state`) and the stream generator `order_state`;
  - the current permutation `perm`, the position `pos`, the pass counter `pass_idx` and `next_batch_indices`.

  The loaded stream generator is kept, never discarded or reseeded.
- Assert the loaded `lr` is 0.001 and keep it. No rate is set; there is no schedule.
- Run updates 552,961–829,440, with looks 2,881–4,320 every 192 updates.
- Everything else is E0065's recipe as E0068 and E0071 ran it:
  - the model and its 31 tensors;
  - Adam betas (0.9, 0.999), eps 10⁻⁸ and no decay;
  - clip `max_norm` 1,000;
  - the loss, EMA 0.99 and the scoring rules.
- Looks 0–2,880 are E0068's sealed curve, which already carries E0065's looks 0–1,440. It is referenced by digest and not recomputed.

**Pool, stream and arithmetic.**
- **Pool.** E0068's 6,144 rows: E0065's pool in its row order (pilot 384, train-extra-01, train-extra-02). These are exactly rows 0–6,143 of E0070's and E0071's 12,288-row pool. No train-extra-03 graph is trained on.
- **Stream.** E0068's per-seed generator continued: one `randperm(6144, generator=g)` per pass, cut into 192 batches of 32. The coordinator checked on this host that a fresh `torch.Generator().manual_seed(seed)` advanced 2,880 passes reproduces, for both seeds, the loaded `order_state` and `perm` bitwise, and that the first 32 entries of its pass 2,881 equal the saved `next_batch_indices`. E0074 consumes global passes 2,881–4,320.
- **Segment.** 276,480 updates × 32 / 6,144 = 1,440 passes. Each graph is presented 1,440 times in the segment, 720 per orientation. Duals go on even global passes (2,882, …, 4,320); global pass 2,881 is original orientation (E0068's pass 2,880 was dual).
- **Exposure at the end.** Each pool graph has 4,320 presentations (2,160 per orientation). At E0071's end the original pool graphs had 2,880 and each train-extra-03 graph 1,440; at equal updates E0074 spends all of them on half as many graphs.
- **Checkpoints.** Resumable states after updates 622,080 (global pass 3,240), 725,760 (pass 3,780), 760,320 (pass 3,960, the start of the last 69,120 updates) and the end state at 829,440 (pass 4,320). A pass is 192 updates, one look, so all fall on pass and look boundaries. They store `lr` 0.001.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at the earliest EMA development-NLL minimum over all 4,321 looks: E0068's sealed looks 0–2,880 and this record's looks 2,881–4,320. Calibrate its cutoff on 0.01–0.99, with ties going to the lowest. If the minimum lies in looks 0–2,880, the candidate is E0068's selected EMA state (looks 2,777 / 2,842), scored by this record's host re-scoring of it (truncation arm below), with its cutoff calibrated on that grid; say so. Such a selection is a valid non-improvement unless it qualifies.

**Control.** E0073 EMA, locked, on E0073's sealed host grids (`E0073/attempt-02/{seed}/ema/grid_f1_per_graph_99_thresholds.npy`):

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact) | Grid SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323` | 4312 | 0.62 | 0.9615831710398197 | `393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f` |
| 17 | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7` | 4288 | 0.60 | 0.9624798679724336 | `95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c` |

The mean is 0.9620315, rounded (0.96203151950612665 from the exact values). Assert the per-seed values exactly, and the mean only within 10⁻⁷.

**Registered secondary.** E0074 raw (the earliest raw-NLL minimum over 4,321 looks) minus E0073 raw at its locked values on E0073's sealed grids:

| Seed | Look | Cutoff | Checkpoint | F1 (exact) | Grid SHA-256 |
| --- | ---: | ---: | --- | ---: | --- |
| 7 | 4208 | 0.57 | `461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918` | 0.9602280724793673 | `21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3` |
| 17 | 4124 | 0.54 | `871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5` | 0.9618641920387745 | `7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b` |

**Truncation arm (validity gate).** The selection restricted to looks 0–2,880 must reproduce E0068's sealed selections (`selection_table` in E0068's `summary.json`):

| Seed | EMA look / cutoff / F1 / checkpoint | Raw look / cutoff / F1 / checkpoint |
| --- | --- | --- |
| 7 | 2,777 / 0.65 / 0.958536327816546 / `ff3416c980c38bd825b1b81ae2d562bbc8ce2df50210fa592b420fd6556dea6c` | 2,749 / 0.57 / 0.9559219814836979 / `109433cde41be28d5412278e2931b03b5ad4884a587272ed3a21817565dbb454` |
| 17 | 2,842 / 0.63 / 0.9597413558512926 / `f4994bf80360994ede599165531264a811d8e4d03aafeee7c8154605ebed0a86` | 2,789 / 0.52 / 0.9583793487399817 / `472d52bfe7d6c61dcd5b603c0354be8dea88e1fec3d387f1caba536fa27e7d75` |

- **Gates (integer and file equalities):** the spliced looks 0–2,880 equal E0068's sealed curve files bitwise (seed 7 `640466bd4b52efbed39b54328c526d1498b357845d94803d67ddaa5296a2eed8`, seed 17 `02a55448bd6c217df4af0b33e44f785526d63323b133f23a8e7e22bd4a39972a`; EMA, raw and `raw_state_sha256_by_epoch`); the restricted selections give the looks above; the selected checkpoints hash to the digests above.
- **Descriptive, not a gate:** H0001 did not re-score E0068, so this record re-scores E0068's four selected checkpoints on this host and reports their grids against E0068's arm64 grids (EMA seed 7 `e7392777…`, seed 17 `89ac7b54…`; raw seed 7 `a88fa1c6…`, seed 17 `3c933288…`): cells that differ, the host cutoffs and F1 against the sealed ones. H0001 found 9 of 16 such re-scorings differ in 1–3 of 6,336 cells, none at a locked cutoff. These host grids are this record's E0068 references.

**Matched reference: E0071** (manifest `73c0af6e…`), each seed's selected states:

| Seed | E0071 EMA look / cutoff / F1 / checkpoint | EMA host grid (H0001) | E0071 raw look / cutoff / F1 | Raw host grid (H0001) |
| --- | --- | --- | --- | --- |
| 7 | 3,883 / 0.61 / 0.9608681 / `f2cc11a0bec31c98594821c739c4dfcd1944706b3c52a9d4db01be4ba93e1392` | `3123ef677b1e15cfb3afeddcd9d6c81745359de9f423595c81f98111d3dc2c91` | 4,074 / 0.56 / 0.9585480 | `8483d27cf4d5d2485888bbfe7e259b51a815dbd21c4570715c35e09600a09fb1` |
| 17 | 4,243 / 0.61 / 0.9606333 / `dea5936596137992ee6871b2119a06634c88b00b1159be4ce885df4c0e76c502` | `04373bc874ec090f8315244376c39e5e9eb1e041f74d93a06aa06537e9b8dabc` | 4,257 / 0.56 / 0.9592964 | `918e4c9b95f72ad05c8aa809b16b178ec199ee51b5d9a4bd9c79682b87d03120` |

Take exact per-seed F1 values from E0071's sealed `summary.json`; the rounded values above are not equality targets. E0071's curve files are seed 7 `8812d19f21c28f6225b3b61b5a63f35e313119330157ab90bd62c6425a26d14d` and seed 17 `b4108316f6281dd571fff018d6e7907c883c354ed8fde60a82cc965e7d62c0e7`.

**Descriptive contrasts.** They are never used for selection or promotion. All are graph-paired, use `default_rng(20261202)` with 10,000 resamples, and are reported with intervals, called resolved or unresolved. Each uses sealed grids verified against their manifests, or this record's host re-scorings:
- **E0074 EMA − E0071 EMA** (matched; the 6,144 lineage against the 12,288 lineage at 0.001, including a batch-stream redraw and host drift): each at its own look and cutoff, and at E0071's cutoffs (0.61 / 0.61). Report H0001's T − E0070 alongside.
- **E0074 EMA − E0068 EMA** (the third segment against none on the 6,144 lineage), each at its own look and cutoff, with E0068 on this record's host re-scoring.
- **E0074 EMA − E0066 EMA** (the previous incumbent) on H0001's host grids at 0.61 / 0.59 (seed 7 `8c97a26e730e9441ac87d061e3f00640372c43d0198f2dab1d86254ae4e7dafc`, seed 17 `1db6966de0210d9342194c743879c8d72d61ad51b3bb9570858348c061bca4fb`), for continuity with batch 15's earlier records.
- **E0074 EMA − own raw**, against E0071's +0.001829 and E0073's +0.000985.
- **Common-cutoff primary:** E0074's selected EMA state at E0073's cutoffs (0.62 / 0.60) minus E0073 EMA.
- **End-of-budget dynamics**, for both seeds:
  - the EMA development-NLL least-squares slope over looks 4,080–4,320, in nats per 100,000 updates;
  - the number of looks between each seed's EMA-NLL minimum and the end;
  - the fixed-cutoff EMA F1 slopes over the same looks, per 10,000 updates, at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58).

  Report E0071's and E0073's values, recomputed from their sealed curves, alongside (E0071 −0.26 / −0.43, 437 / 77 looks; E0073 −0.33 / −0.31, 8 / 32 looks).
- **NLL against E0071 and E0073,** per look over looks 2,881–4,320, EMA and raw: mean, largest difference, last look, and the minimum of each curve with its look. E0074 − E0071 mixes the lineage effect with cross-host drift; E0074 − E0073 is same-host but differs in start state, pool, stream and rate. Say so.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0074/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. Their paths name the old checkout; the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0074/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0073's committed attempt-02 sources in `experiments/E0073/attempt-02/`, which already run on this host: they use `H0001/attempt-02/historical-shim/` for the five historical modules, splice a sealed 2,881-look curve with a 1,440-look segment into 4,321 looks, restore a full resumable end state, save the four resumable states, log the per-update lr, and run the detached pipeline with the memory safeguard and the deadline. Do not use the untracked `experiments/E0073/*.py` (attempt-01).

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

  E0068's committed sources (`experiments/E0068/`, digests in its result) are the reference for the 6,144-row pool loader and the 6,144-pool stream; E0071's committed sources (`experiments/E0071/`) for the constant-0.001 continuation.

  **Changes:**
  - Load E0068's end state instead of E0070's. Its loaded-state constants are update 552,960, `looks_done` 2,881, `ema_updates` 552,960, `pass_idx` 2,880, `pos` 192 (a full pass of 192 batches).
  - Restrict the pool to the 6,144 rows of E0068's pool (rows 0–6,143 of E0073's pool) with 192 batches per pass; drop train-extra-03 from training.
  - Keep the loaded rate 0.001 after the assertion; remove the switch to 0.0005 and the rate-ratio gate. Keep the per-update lr log.
  - Gate the stream against an independent regeneration (below) instead of E0071's archived trace.
  - Point the splice and the truncation arm at E0068's sealed curves and selections, with E0068's checkpoints re-scored on this host.
  - Replace the control and its replay with E0073 EMA and raw at their locked cutoffs, against E0073's sealed grids.
  - Replace E0073's matched-reference contrasts with this plan's.
  - Use the archive `E0074/attempt-01/`.

  Generate no data. Keep historical sources and archives read-only, and never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the inherited runner consumes must be verified against its digest as listed in E0073's `manifest-digest-check.json` (`E0073/attempt-02/`, 32 rows). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0068/attempt-01/artifact-manifest.json` | `2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b` |
  | `E0068/attempt-01/7/fit/resumable_end_state.pt` | `321ed60bfe9b704709e388bddb27cab4e2be21075af333fef34e7f67481fac68` |
  | `E0068/attempt-01/17/fit/resumable_end_state.pt` | `f228216fd570d7dec5d8e0d8b1cd015158984eb3e78396a5658227d9dcbdeaa3` |
  | `E0068/attempt-01/7/fit/actual_update_trace.json` | `0e34396b2a7baa273997994d4d2a559c76e62969ebc45067d1d0b76c99437664` |
  | `E0068/attempt-01/17/fit/actual_update_trace.json` | `cbfe3b55d048f7fbedfd47d91d3d543897b497fd5f01186a5301085c120ec225` |
  | `E0068/attempt-01/{7,17}/fit/per_pass_orientation.json` | `c0f0c657f5d1f758658a9697e079be25eb3e5256e2eb2370c2819c6b87dc2e02` (both seeds) |
  | `E0073/attempt-02/artifact-manifest.json` | `f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7` |
  | `E0071/attempt-01/artifact-manifest.json` | `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426` |
  | `H0001/attempt-02/artifact-manifest.json` | `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |

  E0068's selected checkpoints, curve files and grids are listed in E0068's manifest; E0073's in E0073's; E0071's in E0071's; the H0001 host grids in H0001's. Confirm that every entry used matches.
- **Grid layout.** Grids are 64 × 99 (graphs × thresholds). Orient by shape, and save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one intra-op thread per process, with the two seeds as parallel processes. Use the same 64 development recipients in exact order. Leave the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

These are as in [batch 15](../../proposals/batch-15.md) and its amendments:
- **Gates are not relaxed.** Every check in this plan is implemented under a gating key. If any check cannot pass as written, stop before the fit with `preflight_failed` and report; the coordinator commits a plan amendment before any fit. Cross-host floating-point equalities are descriptive (amendment 1 item 3); they are listed as such below and are never gates.
- **Feasibility (coordinator).** Every gate is an integer or file equality, a same-host bitwise equality, or a bitwise comparison against a sealed host-produced file named here (E0073's grids). The stream regeneration was checked on this host for the loaded state (above). No ratio test is registered.
- **Global RNG.** The runner restores the loaded global RNG, and the resume gate compares it bitwise as a gating key.
- **Nothing is deleted.** Nothing under the attempt directory is deleted, inherited code included. Probe files and resume-gate scratch states stay under `E0074/attempt-01/` and are sealed, and nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`.
- **Means and missing values.** Means are computed from exact per-seed values before rounding. Every "missing" or "not tabulated" claim is checked against the sealed keys.
- **Training-subset NLL.** Record raw and EMA NLL on the first 64 pool rows in original orientation every 12th look **and at the selected looks**. Descriptive: the same on the first 64 train-extra-03 graphs in E0054's order (E0071's pool rows 6,144–6,207), which E0074 never trains on; state that. Presentation counts at the selected looks are part of the table, since E0074's graphs have about twice E0071's exposure.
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
   - Create `E0074/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside the attempt directory (kept).
   - Set every `experiment_id` to E0074.
   - Scan the copied sources for the following, and fix or report each:
     - stale E0073 labels, other than intended references;
     - any clip value other than 1,000 in the candidate path;
     - any rate other than 0.001 in the training path, any switch to 0.0005 and any schedule left active;
     - any 12,288-row pool constant, train-extra-03 training row or 384-batch pass left in the training path;
     - any reseeding or discarding of the loaded stream generator;
     - any gate against E0071's archived trace, E0070's curves or H0001's E0070 host grids left in the path;
     - any use of `tempfile` or the system temporary directory, or any `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path in `smoke-test/` at a tiny budget: 384 updates (two passes) from E0068's end state at 0.001. This covers `pipeline.py`'s select, analyse, report and seal stages. Mark it `"non_evidential": true`, and gate its stream against the prefix of the independent regeneration.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0068's end state.
     - The file hashes to the digest above.
     - Its raw parameters hash to E0068's `raw_state_sha256_by_epoch[2880]`: seed 7 `a84b2323308f05d0c03c7cc927112ddf81eaea0f23ffc9207e35639bdfea4fd6`, seed 17 `758fee72343d37fb0c79b9e298f9e967d874a8c32c2b228514850afac4cd6865`. This is a hash of stored tensors, so it does not depend on the host.
     - The update counter is 552,960, `looks_done` 2,881, `ema_updates` 552,960, `pass_idx` 2,880, `pos` 192. Every one of the 31 tensors has 552,960 Adam steps. The single group has lr 0.001 as loaded, zero decay, betas (0.9, 0.999) and eps 10⁻⁸. Clip `max_norm` is 1,000.
     - After loading, the global RNG, the stream generator state, the permutation, the position, the pass counter and the next-batch indices equal the saved values bitwise.
     - **Descriptive, not a gate:** the host-evaluated look-2,880 NLLs minus E0068's curve. The sealed values are seed 7 EMA 29.367321014404297 and raw 30.82509422302246, seed 17 EMA 28.211904525756836 and raw 31.942052841186523.
   - **Pool.** Rows 0–6,143 equal E0068's pool as E0068's loader builds it (pilot 384, train-extra-01 and train-extra-02 files matching their manifests), in its row order; the dual of each row is its flipped, transposed original.
   - **Stream (integer).**
     - An independent generator, `torch.Generator().manual_seed(seed)` advanced by 2,880 calls of `randperm(6144)`, must equal the loaded `order_state`; its 2,880th permutation must equal the loaded `perm`; the first 32 entries of its pass 2,881 must equal the saved `next_batch_indices`.
     - Its passes 2,881–4,320, cut into 192 batches of 32 each, define the reference trace for updates 552,961–829,440. The last 192 batches of E0068's archived trace (updates 552,769–552,960) must equal its pass 2,880.
     - Global pass 2,881 is original orientation and 2,882 dual.
     - The preflight checks the first pass; the post-fit check covers all 1,440 passes.
   - **Rate.** The group's `lr` is exactly 0.001 before the first update and stays so.
   - **Resume equality (same host).** For each seed, compare 192 continuous updates against 96 + save + reload + 96. The scratch state goes under `E0074/attempt-01/preflight/`. The lr, raw, EMA, Adam state, stream generator state, permutation, position, next-batch indices and **global RNG** must be bitwise equal, all under gating keys.
   - **Inherited same-host checks.** Frozen tensors, closure and input gates, dual checks and the optimizer gate.
   - **Control replay (same host).** Replay E0073's EMA and raw selected checkpoints at their locked cutoffs. The grids must equal E0073's sealed grids bitwise (digests above).
   - **Truncation-arm checks.** The integer and file gates of the truncation arm, and the host re-scoring of E0068's four selected checkpoints (descriptive comparison with the arm64 grids).
   - **Time projection.** E0073's parallel fit ran at 0.235 and 0.241 s per update including looks. At 0.241 s, 276,480 updates take 66,632 s, or 79,958 s (22.2 h) at ×1.2. Re-project from the smoke test and preflight and multiply by 1.2. If the result exceeds 258,600 s, stop and report.
   - **Memory projection.** Use the rule under Standing additions.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached. It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, polls memory, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Each seed runs once, continuously from the loaded state, for 276,480 Adam calls (updates 552,961–829,440) at 0.001, with a validation every 192 updates (looks 2,881–4,320).
   - Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record and the report, seal, and set `stage: "failed_sealed"`. Do not retry.
   - Save the EMA and raw states at the segment's selected looks, the resumable states at 622,080, 725,760 and 760,320, and the end state at 829,440, and the actual update trace and per-pass orientation.
   - **Post-fit checks:**
     - the full stream gate above, over all 1,440 passes, each pass covering all 6,144 rows once, with duals exactly on even global passes 2,882–4,320;
     - every tensor at 829,440 Adam steps;
     - the per-update lr log equal to 0.001 on all 276,480 updates, with zero decay and `max_norm` 1,000;
     - the decoder bitwise frozen;
     - all values finite.
   - **Descriptive outputs:**
     - free F1 every 6th look, raw and EMA, at both curve cutoff pairs;
     - training loss and development NLL per look;
     - the training-subset NLLs;
     - the pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction;
     - the mean raw-to-EMA parameter distance per look;
     - the relative L2 distance of the end raw and EMA states from E0071's end state (`E0071/attempt-01/{seed}/fit/resumable_end_state.pt`: seed 7 `d3a895ba981b6bcf4b364cbf04aa0c10dacd8cabf37a7e2290e727b627299e3a`, seed 17 `c1eb42ecc1c2fab21e54a2da76be99331419c5d239443f073b44e825895cc1cf`) and from E0073's (`E0073/attempt-02/{seed}/fit/resumable_end_state.pt`: seed 7 `0c2138d1af73a1cea21ff98738f81753cf796b2e135640cfef81d61875ab782a`, seed 17 `fef16ae3c1f74731ec151fae7f3dbaef42b9709b1cad4af5af0df0950911891a`).
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over the 4,321 spliced looks under the rules above, and run the truncation arm.
   - Calibrate the cutoff of each selected state on 0.01–0.99.
   - Score E0073 EMA and raw at their locked cutoffs (the control replay). Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly. Read the results as co-adaptation.
   - Run the diagnostics as under Standing additions.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0074 EMA minus E0073 EMA on E0073's sealed grids: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, bootstrap SE, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0073 raw (registered), EMA minus own raw, and raw matched minus shuffled.
   - **Descriptive.** All contrasts and dynamics listed above, and the threshold diagnostics.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top. It covers commands, paths, digests, runtime, bytes and peak memory, every gate, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest, and list the checkpoint and resumable-state SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception, write a failure record and the report, seal what exists, and set `stage: "failed_sealed"` with `last_error`. Never retry, and leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain over E0073 is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

A promotion resets the count to zero and makes E0074 the incumbent. Any other valid completion raises the count from zero to one, a numerically unstable fit and a selection in looks 0–2,880 included. For batch 15's closing rule (item 5), the 6,144 lineage enters Q15 if E0074 is not promoted and E0074 − E0071 (the matched reference) has a positive mean with both seeds positive; the record states that this contrast includes a batch-stream redraw and cross-host drift. E0074 is batch 15's fourth counted record.
