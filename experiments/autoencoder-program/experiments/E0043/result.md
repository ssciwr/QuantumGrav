# E0043 linear learning-rate decay over the second half of E0038's budget

**Decision: not promoted.** Decaying Adam's rate linearly from 0.001 to zero over updates 17,281–34,560 left mean development free ordered cover-link F1 unchanged. It went from 0.9029020 to 0.9027181.

- The paired gain was **−0.000184**, 95% interval [−0.002373, 0.001925].
- The seeds split: +0.000201 for seed 7 and −0.000569 for seed 17.
- E0038 remains the incumbent.
- This valid null raises the count of consecutive valid non-improvements from four to five.

| Seed | E0038 raw F1 | E0043 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9002168 | 0.900418 | +0.000201 | 1,377 / 0.56 | 0.900170 / 1,421 / 0.61 |
| 17 | 0.9055872 | 0.905018 | −0.000569 | 1,383 / 0.52 | 0.905584 / 1,384 / 0.57 |

The decay removed the EMA advantage seen in earlier runs. EMA − own raw was +0.000159 [−0.001358, 0.001730]. That fits the decay acting as an averaging mechanism. It did not raise the selected free F1.

Over looks 1,320–1,440, the tail lowered median raw development NLL by about 1 nat. The minimum barely moved:

| Seed | E0043 minimum NLL (look) | E0038 minimum NLL (look) |
| --- | --- | --- |
| 7 | 68.651 (1,377) | 68.292 (1,428) |
| 17 | 66.659 (1,383) | 66.858 (1,383) |

The descriptive F1 curves at E0038's locked cutoffs peaked at 0.89979–0.90538 for raw states. They rose by about 0.006–0.009 across the tail. At matched updates the raw curves ran about 0.002 above E0038's constant-rate raw states (E0041 looks 360–720), and the EMA curves ran slightly below.

This result joins E0034 (weight decay) and E0035 (tail decay on the 3,072-graph pool). On these recipes, optimizer schedules have yielded no qualifying gain.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0038 raw | −0.000025 | [−0.002123, 0.002035] |
| Raw matched − shuffled | +0.7704 | [0.7620, 0.7790] |
| Raw − E0038 raw, split-half cutoff cross-fit | +0.000998 | [−0.001211, 0.003133] |
| Raw − E0038 raw, leave-one-out cutoffs | −0.001984 | [−0.004123, 0.000060] |

## Checks

All gates passed in the evidential launch.

**Prefix gate at look 720, logged as separate sub-checks before asserting:**
- the trace equals E0038's;
- the per-pass orientation equals E0038's archived O/D string;
- all 15 parameters stand at Adam step 17,280;
- the raw state hashes and the raw and EMA NLL equal E0038's at every look 0–720.

**Post-fit:**
- the full 34,560-batch trace equals E0038's;
- every pre-step rate equals the schedule;
- the final Adam step count is 34,560, with a final rate of zero;
- the decoder stayed bitwise frozen.

**Schedule probe, inherited checks and scoring:**
- The schedule probe on a scalar parameter passed.
- The frozen-tensor, perturb-and-restore, E0038 replay, callback-equivalence, free-target-substitution and cover-validity checks passed.
- The pilot test payloads stayed unused.

## Launch failures and repairs

The worker's harness failed three times before the evidential fit. None of these failures involved model divergence. All are recorded in the sealed `deviations.json` and `repair-log.json`, and all failed logs are preserved.

1. **First preflight.** A length assertion, broken by the worker's own edit, failed before any fit. It was fixed and preflight passed on relaunch.
2. **First fit, stopped at look 720.** The prefix gate compared `fit_pool`'s placeholder source labels (`M`) with E0038's O/D string. With the coordinator's authorization, the gate was split into logged sub-checks and the orientation was taken from the actual per-row dual flags.
3. **Second fit, failed after all 34,560 updates.** A post-fit assertion left over from E0038 still required a constant rate. Before it fired, the log had printed EMA development NLL every 120 looks through look 1,440, and `fit_pool` had written `fit/ema_selected_internal/` (the EMA-selected checkpoint and the per-look learning curve). Retry-03 overwrote those files at the same paths, so the retry-02 copies are not preserved. No F1 was printed or written.

   With the coordinator's authorization, the repairs were:
   - the assertion was replaced by a per-update schedule check;
   - every post-fit assertion now runs after all fit outputs are saved;
   - the sources were scanned for other constant-rate assumptions;
   - a non-evidential 384-update smoke test of the full path ran first, archived in `smoke-test/`.

The third fit, `fit-seed-{7,17}-retry-03`, is the evidential run. No F1 was observed before it. Retry-03 reproduced retry-02's printed development NLL exactly at all 13 logged looks per seed, so the deterministic retries could not select on outcomes.

## Run and archive

**Plan.** The [plan](plan.md) was pushed at launch commit `4e84f86`, with SHA-256 `14a9f13f07fa8959b8bbc6a1a03f0f4cad77bee474bd2aa59ac9580006a8a5ec`.

**Execution.** A fresh Claude Sonnet 5.5 worker at low effort ran it. The worker was paused once by an API rate limit after the evidential fit and resumed for scoring. The evidential fits took about 731 s per seed. Scoring ended at 7,166 s on the run clock, inside the five-hour cap.

**Verification.** The coordinator re-verified `E0043/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `f184892c90e0ae896afaaf2c127b51c56d9df02b19a55f1485e7adb798daee53`. It covers 252 artifacts totalling 42,022,788 bytes, all verified.

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` (final) | `2bd615713ff0bafce6cd77d6262c4e6139c41b757717f9ee276becdc14a3ba13` |
| `launch.py` | `25f146e26f3f0d388f6155259ec077943443fe12aa7b50e72e8c20b56f1e1a6b` |
| `seal.py` | `0d668342beade3f10ecbd58d4120a65c5089d15dcb9649dd953b9b1a46c8c574` |
| `verify_seal.py` | `2beaa902b21e3a3db2eb1fd10ccdccaf66cf7b493763f37f9b0a0be62c605342` |
