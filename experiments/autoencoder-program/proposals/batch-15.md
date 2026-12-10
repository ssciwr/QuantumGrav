# Batch 15 (E0071–E0075), registered after the batch-14 review

Registered before E0071's plan, from the [batch-14 review](../reviews/batch-14.md). Incumbent: E0066 EMA (0.9565918; seed 7 look 2,817 cutoff 0.61, seed 17 look 2,837 cutoff 0.59). Raw secondary: E0066 raw (0.9528416). Count: 4 after E0070.

**Common basis.** Promotion is always judged against the incumbent's EMA states, with the incumbent's raw states as the registered raw secondary. Records re-base on any promotion. The recipe is E0065's (E0058's with a second pair-scorer branch, a second global block and clip 1,000; 31 tensors). The margin rule is unchanged: promote only if the primary EMA gain is ≥ 0.005, both seeds are positive and the bootstrap lower bound is > 0. The margin applies to the candidate state against the incumbent, so a chained resume that carries several sub-margin steps is promotable.

**Cost basis.** E0070's second half took 15,932 s for 276,480 updates per seed, seeds in parallel. A 276,480-update resume takes about 4.5 h and a 69,120-update cool-down about 1.2 h. Caps: 12 hours, a run-stage deadline of 42,600 s, and 1 GiB.

**Standing additions** (batch 14's, plus the review's):
- all of batch 14's standing additions remain in force;
- **gates are not relaxed:** every registered check is implemented under a gating key, not an informational one. A check that cannot pass as written ends the preflight as `preflight_failed`, and the coordinator commits a plan amendment before any fit;
- the coordinator's plan-arithmetic check also covers feasibility: every equality or tolerance must be achievable (state the float32 rounding expected for any ratio test); every reference must be archived, or the in-memory rebuild that produces it named; every constant is given at full precision, and rounded means are never equality targets;
- resume runners restore the global RNG, and the resume gate gates on it;
- nothing under an attempt directory is deleted, inherited code included. Probe files and resume-gate scratch states stay under the attempt directory and are sealed; nothing goes to the system temporary directory;
- every mean is computed from exact per-seed values before rounding; every "not tabulated" or "missing" claim is checked against the sealed keys;
- any training-subset NLL comparison states the presentation counts and reports the train-extra-03 subset alongside; a change in the subset-to-development gap is called over-fitting only at equal exposure;
- every result reports the common-cutoff primary (candidate at the control's cutoffs), the end-of-budget EMA-NLL slope and the fixed-cutoff F1 slopes for both seeds; any pool contrast states that it includes a batch-stream redraw.

## Order

Why the budget axis at rate 0.001: only the rate and budget axes gave resolved gains in batch 14 (E0066's budget step +0.0027, E0068's rate +0.0025, E0070 − E0065 +0.0053). E0070 is the only state whose EMA NLL still falls on both seeds at the end (−0.73 and −0.69 nats per 100,000 updates), with minima 29 and 16 looks before the end.

1. **E0071 — the rate-0.001 lineage continued:** E0070's end state (`E0070/attempt-01/{7,17}/fit/resumable_end_state.pt`, `6c76f5ea…`, `a506d69c…`) resumed for updates 552,961–829,440 at Adam 0.001.
   - Gates: raw hash equals E0070's `raw_state_sha256_by_epoch[2880]` and the look-2,880 raw and EMA NLLs equal E0070's bitwise; Adam has 552,960 steps at lr 0.001; global RNG, stream generator, permutation and position restored; resume equality (192 continuous updates against 96 + save + reload + 96) bitwise with the global RNG as a gating key; batches of updates 552,961–829,440 equal passes 721–1,440 of `randperm(12288)` from `manual_seed(20261215 + seed)`, regenerated independently, with duals on even global passes 2,162–2,880; the truncation arm (looks 0–2,880) reproduces E0070's EMA and raw selections and grids bitwise.
   - Run: looks 2,881–4,320. Select at the earliest EMA-NLL minimum over 4,321 looks (E0065's 0–1,440, E0070's 1,441–2,880 and its own); calibrate the cutoff on 0.01–0.99, ties toward the lowest. Save resumable states at 622,080, 725,760, 760,320 and 829,440.
   - Comparisons: promotion against E0066 EMA. Matched reference E0070; E0071 − E0070 is descriptive with its interval.
   - Descriptive: per-graph development NLL and NLL per cover link on the first 64 pilot rows, the first 64 train-extra-03 rows and the development graphs, at E0065's end state and at the selected state.
   - Expected +0.001 to +0.003 over E0070 (+0.0035 to +0.0055 over E0066), qualifying chance about 0.2–0.35. About 4.5 h.
2. **E0072 — linear cool-down on E0070's 87.5% state** (`resumable_state_483840.pt`, `55dd8567…`, `10001997…`): continue E0070's stream with lr(u) = 0.001 × (552,961 − u) / 69,120 for u = 483,841–552,960.
   - Gates: raw hash equals E0070's look-2,520 hash; the first update, at lr exactly 0.001, is bitwise equal to the constant-rate update; batches equal E0070's archived updates 483,841–552,960; the truncation arm over looks 0–2,520 reproduces the selection E0070's curves give over the same looks. Declared in advance: E0070's own selections (looks 2,851 and 2,864) lie in the replaced tail and cannot be reproduced.
   - Selection over 2,881 looks. Matched reference E0070; promotion against E0066. Expected 0 to +0.0015 over E0070. About 1.2 h.
3. **E0073 — the continuation at 0.0005:** as E0071, at rate 0.0005 for updates 552,961–829,440. Gates: the first-update ratio against 0.001 is 0.5 within the registered element-wise bound (relative 10⁻⁵ of the reference change plus one float32 ulp of the parameter); batches equal E0071's archived trace exactly. Matched reference E0071. Expected −0.001 to +0.002 over E0071. About 4.5 h.
4. **E0074 — the 6,144-graph lineage continued:** E0068's end state (`321ed60b…`, `f228216f…`) resumed for updates 552,961–829,440 at 0.001, continuing E0066's and E0068's stream for global passes 2,881–4,320. Gates as E0071's, with the stream gated against an independent regeneration from the saved generator state. Matched reference E0071 (the pool, with its stream, at 829,440 updates). Expected −0.002 to +0.001 against E0071. About 4.5 h. Lowest priority.
5. **E0075 — the closing rule, registered now.** Q15 is the set of factors among E0072–E0074 that were not promoted and whose contrast against their matched reference had a positive mean with both seeds positive: the cool-down (E0072 against E0070), rate 0.0005 (E0073 against E0071) and the 6,144 lineage (E0074 against E0071).
   - **If the continuation did not help** (E0071 − E0070 is not positive with both seeds positive), E0075 is batch 14's fallback cool-down on the incumbent, from E0066's 483,840 state (about 1.2 h); the coordinator puts the early-stop question to the user before it.
   - **Otherwise** the base B is E0071's lineage, or the incumbent if any of E0071–E0074 was promoted.
     - Q15 = {cool-down}: resume B's state at the start of its last 69,120 updates and decay linearly to zero (about 1.2 h).
     - Q15 contains a segment factor (rate 0.0005 or the 6,144 lineage): rerun B's last segment (updates 552,961–829,440) from its start state (E0070's end state, or E0068's for the 6,144 lineage) with those factors, and with the cool-down over its last 69,120 updates if Q15 contains it (about 4.5 h).
     - Q15 empty: continue B for another 276,480 updates at 0.001, to 1,105,920, if B's EMA-NLL minimum lies in its last 144 looks (about 4.5 h); otherwise run the cool-down on B (about 1.2 h).
   - Gates: start-state digests; stream identity against the archived or an independently regenerated trace; the truncation arm reproduces B's selections up to the branch point. Promotion against the incumbent.

**Conditional branches.** (a) If E0071 is promoted, E0072 runs the cool-down on E0071's 760,320 state with E0071 as matched reference, and E0073 and E0074 stay as written; all are judged against E0071. (b) If E0071 − E0070 is negative on both seeds, E0073 and E0074 are dropped, E0072 runs, and the coordinator puts the early-stop question to the user before E0075.

**Not recommended now:** exposure-bias training (gap 0.0055); further warm starts (E0069 null); more pool at 552,960 updates; a third branch or global block; EMA variants; batch-size increases (revisit if E0073 is positive); a stream-redraw replicate; the latent-bottleneck track, which the user deferred.

After E0075, the batch-15 review runs before any further experiment.

## Open items for the user (from the review; not blocking)

- The 0.005 margin: the review recommends keeping it; any change (for example 0.003 with a lower bound above 0.001) would be registered prospectively at a batch boundary and would not re-adjudicate E0068 or E0070.
- Optional descriptive C0002 comparators: recommended E0058 EMA and the best sub-margin state at freeze time (currently E0070 or E0068 EMA); optional E0055 EMA; E0059 and E0065 EMA not recommended. C0002 must also be checked against train-extra-03.
- Early stop after batch 15 if E0071's continuation does not beat E0070.

## Amendment 1 (2026-12-09): host change, H0001 bridge

Registered after E0071's record and before any E0072 plan. Records up to E0071 ran on an arm64 Mac. From now on the program runs on an Intel Mac: i7-8700B, 64 GB RAM, CPU torch 2.2.2 in `QuantumGravPy/.venv-intel`, set up as `QuantumGravPy/use_on_this_machine.md` describes. Batch 15's bitwise gates against arm64 floating-point artifacts cannot be expected to hold here. The user chose to continue on this host and to rerun important intermediate experiments as benchmarks.

1. **H0001, the host bridge** ([plan](../experiments/H0001/plan.md)), runs next. It is outside the count and not a candidate. It has two arms:
   - **S arm.** Re-score the selected EMA and raw states of E0065, E0066, E0070 and E0071 on this host, and compare them with the archived grids.
   - **T arm.** Rerun E0070's last 69,120 updates at constant 0.001 from its 483,840 state.
2. **Promotion basis from E0072 on.** If the S arm reproduces every archived grid bitwise, nothing changes. Otherwise:
   - the control is E0066 re-scored on this host (H0001's grids);
   - control-replay gates compare against those grids;
   - arm64 references are re-scored on this host where H0001 provides them.

   The margin rule is unchanged.
3. **Gates.** Integer artifacts (streams, traces, orientations, permutations, file digests) and same-host equalities (resume equality, replays on this host) stay bitwise gates. Cross-host floating-point equalities become descriptive, reported with their differences. No other gate is relaxed.
4. **E0072** keeps its design: the linear cool-down on E0070's 483,840 state. Its matched reference becomes H0001's T arm: same host, same start state and same stream, constant rate. E0072 − E0070 (arm64) is reported as well, with the host noise from H0001.
5. **E0073–E0075.** They are re-checked against H0001's measured speed before their plans are written. If a 276,480-update segment cannot finish within 42,600 s at ×1.2 on this host, the coordinator puts the question to the user rather than splitting or shortening the segment.
6. **Memory.** Every record from H0001 on carries the 64 GB safeguard in CYCLE.md.
7. **Review.** The batch-15 review also covers H0001 and this amendment.

## Amendment 2 (2026-12-10): 72-hour cap

Registered before H0001 attempt-02's launch. On 2026-12-10 the user raised the per-experiment time cap from 12 hours to **72 hours** ("ok turn the deadline into 72hrs"). This followed H0001's smoke test, which measured about 0.25 s per update per process on the Intel host, against about 0.058 on arm64, with no gain from 1–3 intra-op threads.

1. **Cap and deadline.** The cap is 72 hours per experiment. The run-stage deadline is **258,600 s (71 h 50 min)**, keeping the earlier 10-minute margin. It replaces 42,600 s wherever a plan or this proposal names it, from H0001 attempt-02 on, including item 5 of amendment 1. Time projections are still checked at ×1.2 against it.
2. **Enforcement.** Every pipeline terminates its children when the run stage passes the deadline and seals as `failed_sealed` with `last_error` "deadline".
3. **Unchanged.** Everything else is unchanged: the 1 GiB artifact cap, the 64 GB memory safeguard, the margin and the counting rule.

