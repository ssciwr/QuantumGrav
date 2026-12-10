# H0001 host bridge: frozen-state re-scoring and E0070's last 69,120 updates rerun on the Intel host

**Decision: benchmark completed; outside the count, nothing promoted, nothing selected.** H0001 ran as attempt-02 under the registered [plan](plan.md) (SHA-256 `1cbcb79e…`, launch commit `324a719`) and sealed with all checks passed. Its three answers:

- **Scoring (S arm).** Re-scoring the 16 frozen states on this host does **not** reproduce every archived grid bitwise: 7 of 16 are bitwise equal, and 9 differ in 1–3 of 6,336 cells (maximum absolute difference 0.00401). No differing cell lies at a record's locked cutoff: every locked-cutoff F1 is identical to the archive, and the E0070 − E0066 and E0071 − E0066 contrasts reproduce exactly on host grids. Under the plan's rule, **from E0072 on the E0066 control is H0001's host grids**, and control-replay gates compare against them bitwise. The control's locked values are unchanged (0.9557088660076261 / 0.9574747271835804, mean 0.9565918).
- **Training (T arm).** Rerunning E0070's updates 483,841–552,960 at constant Adam 0.001 from its 483,840 state, on the identical stream, drifts from the arm64 run from the first look: no raw-state hash matches. But the drift is small. The EMA development NLL stays within 0.039 nats of E0070's at every look. The end states lie 0.28–0.32% (relative L2) from E0070's. The NLL-selected looks are the same as E0070's on both seeds and both arms. T EMA − E0070 EMA is −0.000212 [−0.000524, 0.000019] at E0070's cutoffs: unresolved, and about 1/24 of the margin.
- **Speed and memory.** 0.227 s per update per process in the parallel fit (arm64: 0.0576), with peaks of 8.6–8.9 GiB per process and 25.2 GiB in total. At ×1.2, a 69,120-update segment projects to 18,835 s and a 276,480-update segment to 75,339 s. Both fit the 72-hour run-stage deadline of 258,600 s (amendment 2), so E0072–E0075 keep their registered sizes.

The coordinator re-verified the seal (`verify_seal.py`: 169 artifacts, 59,504,373 bytes, read-back passed). From the sealed grids it recomputed T EMA − E0066 EMA (host) and the per-seed T − E0070 differences, with `default_rng(20261202)`; all reproduce the sealed values exactly.

## S arm: frozen-state re-scoring

| State | Bitwise | Differing cells | Max abs diff | Locked cutoff | F1 host − archive |
| --- | --- | ---: | ---: | ---: | ---: |
| E0065 EMA 7 / 17 | no / no | 2 / 1 | 0.00301 / 0.00227 | 0.61 / 0.60 | 0 / 0 |
| E0065 raw 7 / 17 | yes / no | 0 / 3 | 0 / 0.00296 | 0.54 / 0.57 | 0 / 0 |
| E0066 EMA 7 / 17 (control) | no / no | 2 / 1 | 0.00324 / 0.00272 | 0.61 / 0.59 | 0 / 0 |
| E0066 raw 7 / 17 | yes / no | 0 / 1 | 0 / 0.00289 | 0.54 / 0.57 | 0 / 0 |
| E0070 EMA 7 / 17 | yes / yes | 0 / 0 | 0 / 0 | 0.52 / 0.65 | 0 / 0 |
| E0070 raw 7 / 17 | yes / yes | 0 / 0 | 0 / 0 | 0.59 / 0.59 | 0 / 0 |
| E0071 EMA 7 / 17 | yes / yes | 0 / 0 | 0 / 0 | 0.61 / 0.61 | 0 / 0 |
| E0071 raw 7 / 17 | no / no | 1 / 1 | 0.00269 / 0.00401 | 0.56 / 0.56 | 0 / 0 |

Each record's archived grid is its own sealed `{seed}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (for E0065, `E0065/attempt-01/…`). Every checkpoint was verified against its record's manifest before it was loaded. Scoring used the inherited sequential `grid_seq` path.

| Descriptive contrast (graph-paired, locked cutoffs) | Host grids | Archived grids |
| --- | --- | --- |
| E0070 EMA − E0066 EMA | +0.002622 [0.000888, 0.004400], +0.003390 / +0.001854 | identical |
| E0071 EMA − E0066 EMA | +0.004159 [0.002322, 0.006029], +0.005159 / +0.003159 | identical |

**Control from E0072 on** (`H0001/attempt-02/sarm/`):

| Grid | SHA-256 |
| --- | --- |
| E0066 EMA seed 7 | `8c97a26e730e9441ac87d061e3f00640372c43d0198f2dab1d86254ae4e7dafc` |
| E0066 EMA seed 17 | `1db6966de0210d9342194c743879c8d72d61ad51b3bb9570858348c061bca4fb` |
| E0066 raw seed 7 (raw secondary) | `f6da3515c39187660ea250db2cc29b04fa1ea2f80c98da3feef07e5754847c66` |
| E0066 raw seed 17 (raw secondary) | `cdb02def9f716aa2dcb7f1636966392ee59272a853c2d28dc9263b52439bccc6` |

## T arm: E0070's tail on this host

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **T EMA** | 2,851 / 0.52 / 0.9590470 | 2,864 / 0.67 / 0.9589852 | 0.9590161 |
| T raw | 2,848 / 0.54 / 0.9570645 | 2,792 / 0.60 / 0.9559401 | 0.9565023 |
| E0070 EMA (arm64, sealed) | 2,851 / 0.52 / 0.9590985 | 2,864 / 0.65 / 0.9593289 | 0.9592137 |
| E0070 raw (arm64, sealed) | 2,848 / 0.59 / 0.9569852 | 2,792 / 0.59 / 0.9559845 | 0.9564848 |
| E0066 EMA (control, host grids) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |

All four selections lie in the rerun tail (looks 2,521–2,880, `in_E0070_looks_0_2520: false`). They are the earliest NLL minima over looks 0–2,880, with looks 0–2,520 taken from E0070's sealed curves. The selected looks coincide with E0070's on both seeds and both arms. Only the calibrated cutoffs move, on seed 17 EMA and on both raw arms.

| Contrast (descriptive) | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| T EMA − E0070 EMA, at E0070's cutoffs (host noise on the tail) | −0.000212 | [−0.000524, 0.000019] | −0.000051 / −0.000373 | unresolved |
| T EMA − E0070 EMA, each at its own look and cutoff | −0.000198 | [−0.000552, 0.000151] | −0.000051 / −0.000344 | unresolved |
| T EMA − E0066 EMA (host control) | +0.002424 | [0.000737, 0.004145] | +0.003338 / +0.001510 | resolved |
| T EMA − own raw | +0.002514 | [0.001068, 0.004013] | +0.001983 / +0.003045 | resolved |

| Drift against E0070 (cross-host, not gates) | Seed 7 | Seed 17 |
| --- | ---: | ---: |
| Loaded-state NLL, host − E0070, EMA / raw | −1.1e-5 / +1.9e-6 | +1.9e-6 / −7.6e-6 |
| First look whose raw-state hash differs (raw hash matching looks) | 2,521 (0) | 2,521 (0) |
| EMA dev NLL − E0070, looks 2,521–2,880: mean / max abs / at 2,880 | +0.00036 / 0.0389 / +0.0008 | +0.00043 / 0.0375 / +0.0133 |
| Raw dev NLL − E0070: mean / max abs / at 2,880 | +0.0083 / 0.741 / +0.0076 | +0.0033 / 0.362 / +0.0117 |
| End-state relative L2 from E0070, EMA / raw | 0.0028 / 0.0031 | 0.0032 / 0.0031 |
| Fixed-cutoff (E0055) free-F1 curve, EMA mean diff / max abs (60 points) | −0.0000046 / 0.00031 | −0.0000204 / 0.00042 |

## Reading

- **Scoring is host-independent where it matters.** The 9 non-identical grids differ in at most 3 of 6,336 cells, all away from the locked cutoffs. Locked F1 values and the archived contrasts therefore carry over unchanged. The rule still moves the control to host grids from E0072 on, so that cutoff calibration on a new candidate's grid and the control's grid use the same scorer. The archived and host control values agree at the locked cutoffs, so no earlier decision changes.
- **Training drifts at once but stays small.** Float differences start with the first update (no raw hash matches after look 2,520). The raw iterate wanders by up to 0.74 nats of development NLL at single looks. The EMA tracks E0070's within 0.04 nats, and both seeds pick E0070's looks. On the primary arm, the host noise on a 69,120-update tail is about −0.0002 ± 0.0002 (SE 0.00014). That is the scale against which E0072 − T (same host, same stream) will be read. Both seeds are negative but unresolved, so no host bias is claimed.
- **Cutoff calibration is the sensitive step.** Seed 17 EMA moved from 0.65 to 0.67 at the same look, and the raw cutoffs moved by 0.01–0.05. This is why the common-cutoff contrasts stay part of every record.
- **Cost.** The host is about 3.9 times slower per update than arm64. E0072 (69,120 updates) projects to about 5.2 h at ×1.2, and E0073 and E0074 (276,480 updates) to about 21 h each. Both are inside the 72-hour cap, so amendment 1 item 5 needs no question to the user. The worker's pre-launch note that a 276,480-update segment "does not fit" was written against the old 42,600 s deadline. Amendment 2 supersedes it.
- **Next.** E0072, the linear cool-down on E0070's 483,840 state. It is judged against E0066 EMA on H0001's host grids, with H0001's T arm as its matched reference.

## Checks

`all_checks_passed` is true; no gate failed.

- **Inputs.** The start states hash to `55dd8567…` (seed 7) and `10001997…` (seed 17). The loaded state equals the file. Adam is at one group with lr 0.001, as loaded. The global RNG, stream generator state, permutation, position, pass counter and `seen` all equal the loaded values.
- **Stream (integer, cross-host).** The batches and orientations of updates 483,841–552,960 equal E0070's archived trace entries 207,361–276,480 and its per-pass orientations. They also equal an independent regeneration from `manual_seed(20261215 + seed)`.
- **Same-host gates.** Resume equality (192 continuous updates against 96 + save + reload + 96) is bitwise, with the global RNG gating. The full-pool 768-update gate and the loaded-state gate pass, along with the inherited closure, input, dual and optimizer gates and the post-fit identity checks (decoder bitwise frozen, constant lr 0.001, clip 1,000). All values are finite.
- **Cross-host reference replays (recorded, not asserted).** Every locked reference replay (E0019 through E0070) is within 1e-6. The E0058 start-identity keys (look-0 state hash and NLL, host − archive −7.6e-6) are false, as expected across hosts. The plan makes them descriptive.
- **Memory.** Peak total RSS 25.20 GiB (cap 56 GiB; preflight projection about 27 GiB, below 48 GiB).
- **Test data.** The pilot test payloads and the A0001 cohort were not read.

## Run and deviations

The H0001 plan was registered under amendment 1, and attempt-02 was registered in the README at `324a719`. At the user's instruction ("run it yourself"), the coordinator session did the worker's part itself: implementation, smoke tests, preflight and launch. The detached `pipeline.py` (PID 23238) started at 2026-12-10T08:29:05Z.

| Stage | Time |
| --- | ---: |
| Parallel fits (2 seeds) and S arm | 16,052 s |
| Score, report, seal, read-back | 453 s |
| Fit wall time, seed 7 / 17 | 15,696 s / 15,552 s |

- **Runner.** `run_experiment.py` is built by `build_runner.py` from E0071's committed runner (`a500c7d9…`) by exact-once replacements. Cross-host float equalities against arm64 archives are recorded, not asserted, as the plan specifies.
- **`analysis/` is absent on this host.** `historical-shim/analysis/` holds copies of the five historical modules, each equal to B0000's recorded digest.
- **Failed attempts and smoke tests.** All are non-evidential, renamed rather than deleted, and listed in `repair-log.json`:
  - `probe-setup-failed-01`: the unmodified E0071 runner asserted the cross-host E0058 keys.
  - `smoke-test-failed-01`: the loaded-state gate counted a replaced inherited key.
  - `smoke-test-failed-02`: the S arm assumed a (99, 64) archived grid, but the archive stores (64, 99).

  The third smoke test passed end to end and sealed.
- **Changes after the smoke test.** `h0001.py` gained the `H0001_THREADS` hook (unset → 1), `--score-out` and an empty-overlap guard. `pipeline.py` passes the thread setting through. The report's digests are the launched ones.
- **Threads.** One intra-op thread per process. The benchmark (`bench-threads/`) found no gain from 1–3 threads.
- **Unsealed status files.** `pipeline-status.json` and `pipeline.log` are excluded from the seal, because they change after sealing.
- **Attempt-01.** The dead attempt-01 (nothing sealed or run) was moved to the Trash at the user's request on 2026-12-10.

## Archive

`H0001/attempt-02/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`:
- SHA-256 `1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810`;
- 169 artifacts, 59,504,373 bytes, all verified by the coordinator's read-back.

| T-arm checkpoint (descriptive; never a candidate) | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 2,851) | `d138c948374445d7a04d79f1b99a121de441c9d2150dd27ad2cbe15c36b8e1e9` |
| Seed 17 EMA (look 2,864) | `c4cca7ceb9fba22fd35d81c1dbb78970307e5ed74e893d7d4c894920806a7ce4` |
| Seed 7 raw (look 2,848) | `4510fa8987944165aea167375a3837445922cd0dd9be925b7687a76f62feb263` |
| Seed 17 raw (look 2,792) | `fb502082affffca9dd2dd7974abd5d2277c92c4c00cee3fccb5cb82019b35bf6` |

| Source (`experiments/H0001/attempt-02/`) | SHA-256 |
| --- | --- |
| `h0001_base.py` | `8bfbf122dddfb7493fe31e84ad7ef669498b26b003c9f268ce5a45ed612dfad1` |
| `build_runner.py` | `50fc9d76ec46c0a1d65ac8296207266d050d1b0e91efa076f99b0b870b5b2854` |
| `run_experiment.py` | `cb0c721079498276706748523434e818a0e0f440fe9190309419e633e51d31a6` |
| `h0001.py` | `de991a97c9be15634594e5d53ae323aa77fbe27f1842c7f6eb8b8e538e843f23` |
| `pipeline.py` | `abfc4ad2d1b12ba902f91f5625fde3d0e60091a533c5046cc85ee5173ab5e188` |
| `seal.py` | `8b5834e1536d6b537536dc1d5809938650850f5e0cf0bddf3e3ab568754ed6d9` |
| `verify_seal.py` | `e2c01bcda7b94b3e2852a7aecb7be36918108efed5c0523dc95960f13315057e` |
| `probe_setup.py` (setup probe) | `76342971a04acdb5b4feb7b575322f5e3dd5b9ebd098b37072501de048c3d2b4` |
| `bench_threads.py` (thread benchmark) | `0b70d64aac5cbc0442a50c04f0fdbadecaddf0f4f3ac496992d6e8567a4a3c9e` |
