# Batch 14 (E0066–E0070), registered after the batch-13 review

Registered before E0066's plan, from the [batch-13 review](../reviews/batch-13.md). Incumbent: E0058 EMA (0.9503455). Count: 7 after E0065.

**Common basis.** Promotion is always judged against the incumbent's EMA states, with the incumbent's raw states as the registered raw secondary. Records re-base on any promotion. E0065's recipe is E0058's with E0061's second pair-scorer branch, E0062's second global block and E0063's clip at 1,000 (31 tensors, constant Adam 0.002).

**Cost basis.** E0058's recipe runs at 0.0376 s per update per seed and E0065's at 0.0534; seeds run in parallel. A 276,480-update resume of E0065's recipe takes about 4.3 h; a fresh 552,960-update run about 8.2 h. Caps: 12 hours, a run-stage deadline of 42,600 s, and 1 GiB.

**Standing additions** (batch 13's, plus the review's):
- the training-subset NLL every 12th look, the resumable end state and the resume-equality gate;
- resumable states also at 75% and 87.5% of each record's budget;
- the pre-fit projection is multiplied by 1.2 in the deadline gate;
- the error taxonomy and the free versus true-prefix gap are computed at the selected cutoffs **and** at the control's cutoffs;
- interactions are reported with their intervals and called resolved or unresolved;
- the fragility block when a promotion lands within 1 SE of the margin;
- the coordinator checks every "missing" claim against sealed summary keys and every superlative against the ledger and sealed references before publishing;
- the coordinator's plan-arithmetic check, and every plan lists every locked manifest its runner consumes;
- workers never delete anything under an attempt directory: a failed smoke directory is renamed, and the coordinator compares the smoke clock start with the plan commit time.

## Order

1. **E0066 — E0065's recipe at 552,960 updates, resumed from E0065's sealed end state.** E0065 alone gave +0.0036 and E0059's budget doubling of E0058 alone +0.0031; together they are untested and additively predict about +0.0067, and every measured capacity × budget interaction has been positive. Updates 276,481–552,960 continue E0065's stream; looks 1,441–2,880. Gates: loaded raw state equals E0065's look-1,440 hashes; resume equality from the loaded state; the trace for updates 276,481–552,960 equals E0059's archived trace; looks 0–1,440 are E0065's sealed curves and the truncation arm reproduces E0065's selections; 552,960 steps per tensor at 0.002 with clip 1,000. Selection over all 2,881 looks. Descriptive: E0066 − E0059, E0066 − E0065, and the interaction E0066 − E0065 − E0059 + E0058. Expected +0.004 to +0.009. About 4.3 h.
2. **E0067 — second-half pool of 12,288 graphs**, branched from E0065's end state: updates 276,481–552,960 draw from the 6,144-graph pool plus train-extra-03 with a registered fresh per-seed permutation stream. Matched reference E0066. Expected 0 to +0.003 over E0066. About 4.3 h.
3. **E0068 — second-half rate 0.001**, branched from E0065's end state with E0066's stream; step ratio to E0066 at update 276,481 is 0.5. Matched reference E0066. Expected −0.002 to +0.002. About 4.3 h.
4. **E0069 — rate warm start**: 0.004 for updates 1–69,120, then 0.002, on the incumbent recipe (2.9 h on E0058's; about 9.5 h fresh on E0066's). Matched reference the incumbent. Expected −0.001 to +0.003. If E0066's interaction resolves above +0.003, a third pair-scorer branch at 552,960 updates (about 9.5 h, fresh) replaces it.
5. **E0070 — the closing rule, registered now.** Q14 is the set of factors among E0067–E0069 that were not promoted and whose paired contrast against their matched reference had a positive mean with both seeds positive.
   - **If Q14 has two or more factors,** apply them together on the incumbent recipe: one second-half branch from E0065's end state if every factor acts only after update 276,480, otherwise a fresh run at the incumbent's budget. Gate start identity or end-state identity.
   - **If Q14 has at most one factor,** run a linear cool-down on the incumbent: constant rate, then linear decay to zero over the last 69,120 updates. If the incumbent is E0066, branch from its saved state at update 483,840 (about 1 h); if it is E0058, run fresh with looks 0–1,080 equal to E0058's bitwise (about 2.9 h). The incumbent's tail selections cannot be reproduced; this is declared in advance.

**Conditional branch.** If E0066 is not promoted and its primary mean is below +0.0035, E0067 and E0068 are replaced by E0069 and the cool-down, both on E0058's recipe, and the coordinator puts the early-stop question to the user before continuing.

After E0070, the batch-14 review runs before any further experiment.

## Open items for the user (from the review; not blocking)

- The 0.005 margin makes stacked small gains hard to promote (about 18% chance at a true +0.0035). No change mid-run.
- Early stop and C0002 if E0066 fails clearly.
- Optional descriptive C0002 comparators: E0055, E0059 and E0065 EMA.
