# Batch 13 (E0061–E0065), registered after the batch-12 review

Registered before E0061's plan, from the [batch-12 review](../reviews/batch-12.md). Incumbent: E0058 EMA (0.9503455). Count: 2 after E0060.

**Common basis.** Every record applies its factor to E0058's recipe: 276,480 updates (1,440 passes of 192 batches of 32, a look every 192 updates, 1,441 looks), constant Adam at 0.002, clip 10, EMA 0.99, 25 tensors. The control is the incumbent's EMA states and the raw secondary the incumbent's raw states. Records re-base on any promotion, as in batch 12. E0059's archive is only a descriptive matched-budget reference.

**Cost basis.** E0058's recipe costs 0.0376 s per update per seed; one pair-scorer branch adds about 0.0143 s; the 48-unit global block about 0.0036 s. Seeds run in parallel. Caps: 12 hours, a run-stage deadline of 42,600 s, and 1 GiB.

**Standing additions** (from batch 12, plus the review's):
- the training-subset NLL every 12th look, the resumable end state and the resume-equality gate;
- the coordinator's plan-arithmetic check (presentations = updates × 32 / pool, half per orientation);
- when a promotion lands within 1 SE of the margin: the jackknife minimum, leave-k-out (k = 1, 2, 3, 5), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate;
- the coordinator checks any "missing" claim against the sealed summary keys before publishing;
- every plan lists every locked manifest its runner consumes; a worker that finds a gap stops and reports.

## Order

1. **E0061 — a second pair-scorer branch.** Is the pair readout still capacity-limited at the incumbent's budget and rate? `branch2_in` nn.Linear(48, 32) with tanh from a generator seeded `20261213 + seed` (uniform ±1/√48, weight then bias), and a zero bias-free `branch2_out` 1×32 added to the scorer output beside `branch_out`; 27 tensors. Gates: bitwise start identity against E0058; at update 1 the 25 existing tensors' gradients are bitwise equal, `branch2_out`'s is nonzero and `branch2_in`'s exactly zero; the trace equals E0058's; resume gate. Expected 0 to +0.005. About 4.2 h.
2. **E0062 — a second global block.** Is the global path capacity-limited? `first_glob2` nn.Linear(21, 48) with tanh from a generator seeded `20261214 + seed` (uniform ±1/√21), and a zero bias-free `second_glob2` 16×144 on `cat(h_g2, parents@h_g2, children@h_g2)`, added to z0. Gates as in E0050 and E0051. Expected 0 to +0.004. About 3.3 h.
3. **E0063 — clip as an outlier guard (maximum norm 10 → 1,000).** The value comes from E0058's training traces, not development scores. Gates: start identity with update-1 pre-clip gradients bitwise equal, divergence declared, update-1 step ratio reported, clip-active fraction per look, a non-finite value is a valid failure. Expected −0.004 to +0.004. About 3.1 h.
4. **E0064 — constant rate 0.004.** Gates as in E0058 (update-1 gradients equal, step ratio 2, numerical-failure writer). Expected −0.004 to +0.003. About 3.1 h.
5. **E0065 — the closing rule, registered now.** Q is the set of factors from E0061–E0064 that were not promoted but had a positive primary mean and both seeds positive.
   - **If Q has two or more factors,** apply them all to the incumbent recipe at 276,480 updates. Start identity against the incumbent applies; there is no archive prefix gate. About 3–4.5 h.
   - **If Q has one factor and its record ran on the current incumbent's recipe,** take it to 552,960 updates by resuming that record's saved end state for 276,480 more updates. Resume equality is gated and that record's selection is the truncation arm. Descriptive: the result minus E0059 EMA, and the factor × budget interaction. Promotion is judged against the incumbent EMA. If the incumbent changed after that record, apply the factor to the incumbent recipe at 276,480 updates instead.
   - **If Q is empty,** run a linear cool-down at 276,480 updates: constant rate for updates 1–207,360, then linear decay to zero over the last 69,120. Looks 0–1,080 must equal the incumbent's bitwise; the incumbent's tail selections cannot be reproduced, which is declared in advance. Expected −0.002 to +0.003. About 3.1 h.

After E0065, the batch-13 review runs before any further experiment.
