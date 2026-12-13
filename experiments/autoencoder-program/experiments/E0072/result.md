# E0072 linear cool-down on E0070's 87.5% state: updates 483,841–552,960 with the rate decayed linearly to zero

**Decision: not promoted; valid completion.** Decaying the Adam rate linearly from 0.001 to zero over E0070's last 69,120 updates, from E0070's 483,840 state on the identical stream, changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9565918 (E0066, scored on this host) to 0.9601324.

- The paired gain was **+0.003541**, with a 95% interval of [0.001658, 0.005391]: positive and resolved, but below the margin.
- Both seeds were positive: +0.004547 for seed 7 and +0.002534 for seed 17.
- The gain is 1.53 bootstrap SE below the 0.005 margin, so E0072 is not promoted. The count of consecutive valid non-improvements rises from five to six.
- Against its matched reference, H0001's T arm (same host, start state and stream at constant 0.001), E0072 − T is +0.001116 [−0.000184, 0.002416], both seeds positive (+0.001209 / +0.001024): unresolved. Under batch 15's item 5 the cool-down **enters Q15** (positive mean, both seeds positive).

The declared rule did not trigger: over the 2,881 spliced looks the earliest EMA development-NLL minima are looks 2,851 (seed 7) and 2,872 (seed 17), both in this record's segment, so the primary rule applies. The pre-segment minima (looks 2,509 and 2,499, NLL 28.325 and 27.948) are above the segment minima (27.279 and 27.039).

The coordinator re-verified the manifest (142 artifacts, none bad). `tools/recompute_primary.py` scores the control from the arm64 archive, so the coordinator recomputed the primary independently from the sealed E0072 grids against H0001's host grids (`8c97a26e…`, `1db6966d…`) at 0.61 / 0.59, with the bootstrap `default_rng(20261202)`. It reproduced exactly (+0.003541 [0.001658, 0.005391], SE 0.000951). The replayed E0066 EMA grids equal H0001's host grids bitwise. The selections, the registered raw secondary, EMA − own raw, E0072 − T (own and at T's cutoffs) and E0072 − E0070 (arm64 grids) reproduce the sealed values.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0072 EMA (primary)** | 2,851 / 0.51 / 0.9602558 | 2,872 / 0.57 / 0.9600091 | 0.9601324 |
| E0072 raw | 2,861 / 0.66 / 0.9593822 | 2,872 / 0.62 / 0.9600079 | 0.9596951 |
| T EMA (H0001, matched reference) | 2,851 / 0.52 / 0.9590470 | 2,864 / 0.67 / 0.9589852 | 0.9590161 |
| T raw (H0001) | 2,848 / 0.54 / 0.9570645 | 2,792 / 0.60 / 0.9559401 | 0.9565023 |
| E0070 EMA (arm64) | 2,851 / 0.52 / 0.9590985 | 2,864 / 0.65 / 0.9593289 | 0.9592137 |
| E0066 EMA (control, locked, host grids) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |
| E0066 raw (locked, host grids) | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0066 EMA (primary)** | +0.003541 | [0.001658, 0.005391] | +0.004547 / +0.002534 |
| Primary at E0066's cutoffs (common-cutoff) | +0.002732 | [0.001056, 0.004385] | +0.003576 / +0.001888 |
| Primary, split-half, control re-calibrated | +0.004228 | [0.002208, 0.006210] | +0.006566 / +0.001891 |
| Primary, split-half, control locked | +0.002717 | [0.000671, 0.004641] | +0.004407 / +0.001026 |
| Primary, leave-one-out, control re-calibrated | +0.004115 | [0.002165, 0.006015] | +0.006204 / +0.002025 |
| Primary, leave-one-out, control locked | +0.002781 | [0.000804, 0.004708] | +0.004372 / +0.001191 |
| Raw − E0066 raw (registered) | +0.006853 | [0.004754, 0.008989] | +0.008211 / +0.005495 |
| EMA − own raw | +0.000437 | [−0.000745, 0.001606] | +0.000874 / +0.000001 |
| Raw matched − shuffled | +0.8285 | [0.8204, 0.8366] | +0.8285 / +0.8286 |

Graph-paired, the primary favours the candidate on 48 of 64 graphs (per seed 43 and 36 of 64). Removing the 1, 2, 3 or 5 most favourable graphs leaves +0.003241, +0.003010, +0.002788 and +0.002341; removing the least favourable raises it to +0.003888 … +0.004831.

**Descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| E0072 − T (matched; the cool-down effect), own looks and cutoffs | +0.001116 | [−0.000184, 0.002416] | +0.001209 / +0.001024 | unresolved |
| E0072 − T at T's cutoffs (0.52 / 0.67) | +0.000636 | [−0.000515, 0.001827] | +0.001140 / +0.000133 | unresolved |
| E0072 − E0070 (arm64), own looks and cutoffs | +0.000919 | [−0.000376, 0.002213] | +0.001157 / +0.000680 | unresolved |
| E0072 − E0070 at E0070's cutoffs (0.52 / 0.65) | +0.000531 | [−0.000624, 0.001731] | +0.001089 / −0.000027 | unresolved |
| T − E0070 (host noise), own looks and cutoffs | −0.000198 | [−0.000552, 0.000151] | −0.000051 / −0.000344 | unresolved |
| T − E0070 (host noise), at E0070's cutoffs (H0001) | −0.000212 | [−0.000524, 0.000019] | −0.000051 / −0.000373 | unresolved |

Both T − E0070 rows equal H0001's sealed values (its result tabulates the own-cutoff and E0070-cutoff versions). E0072 − E0070 (+0.0009, SE 0.00066, unresolved) is larger than, and opposite in sign to, H0001's host-noise estimate on this tail (−0.0002, SE 0.00014); the comparison is not a test.

**Fragility.** The primary is 1.53 SE below the margin, outside the registered 1-SE window, so the fragility block does not apply; it was computed and is in the sealed summary. The control-locked conventions give +0.0027 and +0.0028, the re-calibrated ones +0.0042 and +0.0041; none reaches 0.005.

## Reading

- **The cool-down's effect was positive on both seeds but unresolved, in the planned range.** The plan expected 0 to +0.0015 over the constant-rate tail; E0072 − T is +0.0011 (+0.0006 at T's cutoffs), both seeds positive but unresolved. Against E0066 the gain, +0.0035, sits inside the planned +0.0026 to +0.0041. E0072's mean is below E0071's 0.9607507 (descriptive only; different budgets).
- **NLL.** The cool-down lowered the EMA development NLL well below the constant-rate tail: segment minima 27.28 and 27.04 against E0070's 27.77 and 27.33. Against T, per look over 2,521–2,880, EMA NLL was lower by 0.45 and 0.39 nats on average (largest 0.92 on both seeds; −0.53 and −0.60 at the last look); raw NLL was lower by 1.86 and 1.76 on average and 3.95 and 2.63 at the last look. The first-look differences are 0.0006 and −0.0002 nats (EMA); E0072 and T share host, start state and stream, so these reflect the schedule's first 192 updates (H0001 measured cross-host, not same-host, drift).
- **End-of-budget dynamics.** Over looks 2,640–2,880 the EMA-NLL slopes were −1.54 and −1.33 nats per 100,000 updates (T −0.73 and −0.69; E0070 −0.73 and −0.69). The minima lie 29 and 8 looks before the end (T 29 and 16). Fixed-cutoff EMA F1 slopes per 10,000 updates were +0.00037 (0.52 / 0.58) and +0.00025 (0.54 / 0.64) for seed 7 and +0.00026 and +0.00017 for seed 17, against T's +0.00017, +0.00017 and +0.00002, +0.00009. The NLL and F1 still improved at the end of the decay, as a cool-down to near-zero rate predicts; the end states are 2.8% and 3.5% (relative L2) from T's.
- **Iterate noise.** EMA − own raw fell to +0.0004 (unresolved; T +0.0025, E0070 +0.0027): with the rate near zero the raw iterate converges toward the EMA, as expected. The raw secondary, +0.0069 [0.0048, 0.0090], clears the margin on its own mean but does not qualify a record.
- **Gradients.** No pre-clip gradient norm exceeded 10⁴ (maxima 1,555 and 2,683); the clip at 1,000 acted on 183 and 492 of 69,120 updates (0.26% and 0.71%). All values were finite.
- **Errors.** The free versus true-prefix gap was 0.005839 against E0066's 0.005864; the paired difference, −0.000025 [−0.000827, 0.000786], is unresolved, and at E0066's cutoffs it is −0.000561 [−0.001301, 0.000171]. The full error taxonomy is in the sealed `score_seed.json` diagnostics.
- **Co-adaptation.** Zeroing `branch_out`, `branch2_out`, `second_glob` or `second_glob2` at the selected states lowered F1 on all 64 graphs for both seeds (by 0.17 to 0.78). These measure co-adaptation, not attribution.
- **Next.** E0073, rate 0.0005 for updates 552,961–829,440 (as E0071), with E0071 as matched reference. Q15 now contains the cool-down.

## Checks

All gates passed for both seeds; `all_gates_passed` and `all_checks_passed` are true and `qualifies` is false.

- **Loaded state.** E0070's 483,840 states (`55dd8567…`, `10001997…`) hash to the plan digests and their raw parameters to E0070's look-2,520 hashes; 483,840 Adam steps, lr 0.001, global RNG, stream generator, permutation, position and pass counter restored; the stream generator equals an independent regeneration. The gate's key names are inherited from E0071 (552,960 / 2,880) with E0072's constants substituted. The keys it records as false are the cross-host NLL equalities (look-2,520 differences −1.1 × 10⁻⁵ and +1.9 × 10⁻⁶ nats for EMA, descriptive under amendment 1 item 3) and the renamed placeholder key; none is a gating key.
- **Schedule and first update.** lr(483,841) is exactly 0.001, the schedule strictly decreases and its last value equals `0.001*(1/69120)`; the per-update lr log equals the schedule on all 69,120 updates. One scheduled update equals one constant-rate update bitwise from two loads.
- **Stream and resume.** All 180 passes equal E0070's archived trace and H0001's T-arm trace, each pass covering all 12,288 rows. Resume equality (192 continuous against 96 + save + reload + 96) is bitwise, with the global RNG gated.
- **Truncation arm.** The spliced looks 0–2,520 equal E0070's sealed curves bitwise, and the restricted selection gives EMA looks 2,509 / 2,499 and raw looks 2,366 / 2,392, as registered.
- **Control replay.** E0066's EMA and raw grids replayed on this host equal H0001's host grids bitwise.
- **Consumed manifests.** All 32 consumed manifest digests equal the runner constants and are recorded (`manifest-digest-check.json`).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `ad52308` (SHA-256 `a9e104193d59b9f5db575e1ffe3d08be38c5aca539f50e7bd388a199da0600fe`). A fresh Claude Sonnet worker at low effort implemented it on the Intel host, ran the smoke test and preflight, and launched the detached `pipeline.py`.

| Stage | Time |
| --- | ---: |
| Preflight | 873 s |
| Parallel fits | 19,470 s |
| Select and score | 245 s |
| Analyse | 5 s |
| Sum of pipeline stage seconds | 19,720 s |

The fits ran at 0.258 and 0.278 s per update per process; the padded projection was 19,979 s. Peak total RSS was 17.5 GiB (projection 18.2 GiB; cap 56 GiB).

Deviations, all non-evidential:
- The run is built on H0001 attempt-02's committed sources; cross-host float equalities are recorded, not asserted.
- `analysis/` is absent on this host; H0001's `historical-shim/` (digests asserted) supplies the five historical modules.
- The optimizer gate is reduced to the properties that apply to a resumed trained state; E0071's cache-prefix gate is not in the plan and was not run.
- The inherited full-pool gate runs at constant 0.001; the schedule is exercised by the first-update, resume and fit gates.
- Training-subset NLLs are sealed every 12th look in `{seed}/fit/training_subset_nll.json`; the selected looks (2,851, 2,872) are not on that grid and no selected-look value is tabulated.
- `pipeline-status.json` and `pipeline.log` are excluded from the seal because they change after sealing.

## Archive

The coordinator re-verified `E0072/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `4efdd95eebf3e29ed0eed7d9c94aeb5cee8115a5725deac17f481953fbfefa74`.
- It covers 142 artifacts totalling 63,882,975 bytes, all verified; `verify_seal.py` read-back passed.
- Its base and launch commits are both `ad52308a14847b268a909b23e3e89bf18c66e305`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 2,851) | `0f65ed466a43c69f7f202b58b5793c353e3c9f76afb2a4357cd2e34abdf80972` |
| Seed 17 EMA (look 2,872) | `a20f9316f06ba3198978ecb92064df0aa552c38113e29b02006f0222b3f510ac` |
| Seed 7 raw (look 2,861) | `3fe3aaf2933293f7b8f666984358e6c44196e56f6cd6f32bad49b7f35a9e4309` |
| Seed 17 raw (look 2,872) | `0f88416a27d6d2d66ec9ce5986582b2b7accec3d4e1a94595b6418cb4e97babe` |
| Seed 7 EMA, internal selection copy | `b74aa63da3178729963a24a760c4ddcba0d3ff4b2eeb9a37ff4ab49d92d0ff0c` |
| Seed 17 EMA, internal selection copy | `0ae0f697ca1469829f2ffc9037bcd8e3889d07e6afc95293c3930457bf829726` |
| Seed 7 resumable end state (552,960) | `b436d4eb61deb43ddbf11b52a780ac951bbae820be82c6553196ffe9db1704b9` |
| Seed 17 resumable end state (552,960) | `91b5b78a86b0d2442ac0e65080e09a78660a0946e2b3b3d3cbd447dfe801bd12` |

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
