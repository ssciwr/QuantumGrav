# H0001 host bridge: frozen-state re-scoring and E0070's last 69,120 updates rerun on the Intel host

## Question and status

Records up to E0071 ran on an arm64 Mac (`macOS-26.3.1-arm64`). From 2026-12-09 the program runs on an Intel Mac (i7-8700B, 6 cores / 12 threads, 64 GB RAM, CPU torch 2.2.2, numpy 1.26.4, Python 3.12 in `QuantumGravPy/.venv-intel`). On 2026-12-09 the user chose to continue on this host and to rerun important intermediate experiments as benchmarks ("we can also run here and just rerun some important intermediate experiments as benchmarks"). That message is the approval the standing rule requires for rerunning completed inference.

H0001 is a **benchmark record outside the count**, like B0000. It is not a candidate, it promotes nothing, and nothing in it selects a model. It answers three questions:

1. **Scoring (S arm).** Does scoring frozen checkpoints on this host reproduce the archived arm64 grids? This decides how later promotions are judged.
2. **Training (T arm).** How far does a training segment drift when it is rerun on this host? The segment is E0070's last 69,120 updates at constant Adam 0.001, from E0070's 87.5% state.
3. **Speed and memory.** What do this host's updates per second and peak memory imply for E0072–E0075 under the 12-hour cap and 64 GB of RAM?

The T arm is also E0072's same-host matched reference. E0072 is the linear cool-down over exactly these updates, from the same state, on the same stream.

## S arm: frozen-state re-scoring (no fitting)

The S arm re-scores the selected checkpoints of the four milestones of the current 31-tensor recipe on this host, at both seeds, EMA and raw. That makes 16 states:

| Record | Role | Seed 7 EMA / raw | Seed 17 EMA / raw |
| --- | --- | --- | --- |
| E0065 | Q combination at 276,480 updates; E0070's and E0071's lineage start | from E0065's manifest | from E0065's manifest |
| E0066 | incumbent (control) | `a14b38b6…` / `c19c9542…` | `d49f7eaa…` / `c5a3bb10…` |
| E0070 | E0072's lineage | `23e7ff2e…` / `8be0d488…` | `802f8c5d…` / `96d5e776…` |
| E0071 | best candidate | `f2cc11a0…` / `d2c92d3c…` | `dea59365…` / `7b05d43f…` |

Full digests are in each record's `result.md` and manifest. Verify every checkpoint file against its own record's manifest before loading it.

For each state:
- Score free ordered cover-link F1 on the 64 development graphs at the 99 thresholds 0.01–0.99, exactly as the E0071 runner's replay path does.
- Compare the 64 × 99 grid with that record's sealed `{seed}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy`. For E0065, use E0066's sealed `{seed}/{ema,raw}_trunc` grids, which are E0065's states (`2902710c…` / `e5e23c32…` EMA), or E0065's own sealed grids; name the file used.
- Report:
  - bitwise equality;
  - the number of differing cells;
  - the maximum absolute difference;
  - the per-seed F1 at the record's locked cutoff, host minus archive.

Descriptive host-grid contrasts, graph-paired with `default_rng(20261202)` and 10,000 resamples: E0071 EMA − E0066 EMA and E0070 EMA − E0066 EMA, each at the records' locked cutoffs, computed on host grids and on archived grids side by side.

**Rule this arm registers for E0072 onward:**
- **All 16 host grids equal the archive bitwise.** Scoring does not depend on the host. Later records keep the archived E0066 control values and the "control replay equals archive" gates unchanged.
- **Otherwise.** Later records score the control on this host:
  - The E0066 control values become H0001's host grids. Their per-seed F1 at cutoffs 0.61 / 0.59 is recorded exactly in H0001's result.
  - Control-replay gates compare against H0001's host grids bitwise.
  - Contrasts against records scored on arm64 (E0070, E0071) use host re-scores of their frozen states where H0001 provides them; the archived values are reported alongside.

## T arm: E0070's tail rerun on this host

**How it is run.**
- Load E0070's resumable state at update 483,840 (look 2,520):
  - seed 7: `55dd8567059ecdcdc38997a14135c14b7c3ba6230b2a811cefc8514c9380814b`;
  - seed 17: `1000199796412eb6df627a13e589c65a2ef963d7dcb56bc76e2379c0b203bd46`.
- Restore **everything** in it, as E0071 did from E0070's end state: raw and EMA parameters, the Adam state (moments, step counts, `lr` 0.001), the global RNG, the stream generator `order_state`, the current permutation, the position and the pass counter. Assert `lr` 0.001; do not set it.
- Run updates 483,841–552,960 at constant Adam 0.001, with looks 2,521–2,880 every 192 updates. Everything else is E0070's recipe:
  - 31 tensors, Adam betas (0.9, 0.999), eps 10⁻⁸, no decay;
  - clip `max_norm` 1,000;
  - loss, EMA 0.99 and scoring rules.

**Arithmetic.**
- 69,120 updates × 32 / 12,288 = 180 passes: E0070's segment passes 541–720, global passes 1,981–2,160.
- Each graph is presented 180 times, 90 per orientation. Duals go on even global passes (1,982, …, 2,160); global pass 1,981 is original orientation.
- The state falls at the end of segment pass 540: a pass is 384 updates, or two looks.

**Selection** (descriptive; mirrors E0070's rule):
- EMA: the earliest EMA development-NLL minimum over looks 0–2,880, with looks 0–2,520 from E0070's sealed `ema_validation_curve.json` (seed 7 `3d7c003d…`, seed 17 `d9fcdaad…`) and looks 2,521–2,880 from this run.
- Calibrate the cutoff on 0.01–0.99, ties toward the lowest.
- Raw: the same rule on the raw curve.
- If the minimum lies in looks 0–2,520, say so. That state is E0070's and is scored by the S rule above.

**Gates** (gating keys; integer and same-host checks are bitwise):
- **Inputs.** The two state files hash to the digests above. The loaded state equals the file, and `lr` is 0.001.
- **Stream (cross-host, integer).** The batch indices and orientations of updates 483,841–552,960 equal entries 207,361–276,480 of E0070's archived `actual_update_trace.json` (seed 7 `3263a1bf…`, seed 17 `2da6c72b…`) and the corresponding passes of `per_pass_orientation.json` (seed 7 `098e6b5a…`, seed 17 `f8d3ad5a…`), exactly.
  - Also regenerate the stream independently from `manual_seed(20261215 + seed)` and confirm the loaded `order_state`, `perm`, `pos` and `pass_idx` match regenerated pass 540.
- **Resume equality (same host).** 192 continuous updates against 96 + save + reload + 96 are bitwise equal on this host, with the global RNG as a gating key.
- **Inherited same-host checks.** Closure and input gate, dual checks, optimizer gate, post-fit identity checks, all values finite.
- **Not gates (descriptive, cross-host).**
  - The raw-state hash after update 483,841 and at each look, against E0070's `raw_state_sha256_by_epoch`, if present: report the first look that differs.
  - The per-look EMA and raw development NLL minus E0070's sealed curve over looks 2,521–2,880: mean, maximum absolute difference, and the value at look 2,880.
  - The relative L2 distance of the end raw and EMA parameters from E0070's end state (`6c76f5ea…`, `a506d69c…`).
  - The fixed-cutoff free-F1 curves against E0070's.

**Descriptive contrasts** (graph-paired, `default_rng(20261202)`, intervals, called resolved or unresolved):
- **T EMA − E0070 EMA** (archived; the host noise on a 69,120-update tail): each at its own selected look and cutoff, and at E0070's cutoffs.
- T EMA − E0066 EMA (control as given by the S-arm rule).
- T EMA − own raw.

## Speed, memory and projections

- Record seconds per update per seed for the parallel fit, the scoring time, and each process's peak RSS. The pipeline enforces CYCLE.md's memory safeguard: projected total ≤ 48 GiB at preflight, termination above 56 GiB.
- Project, at ×1.2, the run-stage time of a 69,120-update segment (E0072) and of a 276,480-update segment (E0073 and E0074 as registered) against the 42,600 s deadline.
- **Threads.** Choose `torch.set_num_threads` per process so the two parallel seeds do not oversubscribe the 6 physical cores (for example, 3 each). Use the same setting for both seeds and in the resume gate, and record it.
- **Feasibility.** If the T arm's own projection exceeds 42,600 s at ×1.2, stop at preflight (`preflight_failed`) with the measured speed. Launch nothing.

## Rules carried forward

- **Gates are not relaxed.** A gate that cannot pass as written ends the preflight as `preflight_failed`. Cross-host floating-point equalities are not gates in this record, by design; they are reported.
- **Nothing selects a model.** H0001's T state is never a candidate or a C0002 comparator.
- **Data.** Never read the pilot test payloads or metrics, or the A0001 cohort. Nothing under an attempt directory is deleted. Probe files and scratch states stay under the attempt directory and are sealed.
- **Every mean** is computed from exact per-seed values before rounding.

## Inputs and ownership

- **Checkout.** `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Python.** `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first and follow it. Install nothing without its constraints file.
- **Archive.** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/H0001/attempt-01/`.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`. Their paths name the old checkout; the same relative paths apply here.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/H0001/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0071's committed sources: `run_experiment.py` `a500c7d9…`, `pipeline.py` `7c35a69a…`, `launch.py` `74764277…`, `seal.py` `d676221e…`, `verify_seal.py` `082bdd11…`, `analysis_extra.py` `d63b80ae…`, `build_runner.py` `cce7d20b…`, `check_digests.py` `e180caed…`. These already restore a full resumable state and replay E0065, E0066 and E0070 grids. Change:
  - the start state;
  - the update range and look range;
  - the trace slice;
  - the selection range;
  - the S arm (add E0071's states);
  - the memory safeguard;
  - the descriptive outputs above.
- **Locked manifests.** Consumed and checked against their recorded digests:
  - E0065 (recorded in E0070's plan and result);
  - E0066 `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f`;
  - E0070 `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2`;
  - E0071 `73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426`;
  - and every manifest the inherited runner consumes, with digests as in E0071's `manifest-digest-check.json`.
- **Caps.** 12 hours; run-stage deadline 42,600 s; 1 GiB of run artifacts; 64 GB RAM (safeguard above).

## Smoke test, preflight and launch

Follow the worker brief in CYCLE.md:
1. **Smoke test.** Full pipeline at 768 updates, non-evidential, including the S arm on one state per seed.
2. **Preflight.** All gates above, plus the time and memory projections.
3. **Launch.** Start the detached `pipeline.py`. It runs the S arm and the T arm's two seeds in parallel, then select, score, analyse, report, seal and read-back.
