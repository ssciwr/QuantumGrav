# Proposal for batches 11 and 12 (E0051–E0060)

The coordinator wrote this on 2026-12-04 at the user's request, after the [batch-10 review](../reviews/batch-10.md) and the EMA-primary amendment. It is a proposal, not a registration. Each plan is still written, committed and pushed before its own launch, and may be refined then.

## Rules that apply to every record

- **Primary arm.** EMA states, per the amendment. The candidate is the EMA state at its earliest EMA development-NLL minimum, with its cutoff calibrated on 0.01–0.99, ties going to the lowest cutoff.
- **Control.** The incumbent's EMA states. For E0048 these are look 1427 at cutoff 0.58 for seed 7, and look 1415 at cutoff 0.55 for seed 17, at F1 0.9225319.
- **Promotion.** Unchanged. Raw minus raw is a registered secondary.
- **Re-basing.** Each record applies its single factor to the incumbent recipe at its own registration. If E0051 is promoted, E0052–E0054 apply their factor to E0051's recipe and compare against E0051's EMA states.
- **Standard gates**, as in E0047–E0050:
  - function-preserving start identity, or a declared divergence;
  - batch trace and orientation against the control;
  - the update-1 gradient pattern;
  - perturb-and-restore on every trainable tensor;
  - a frozen decoder;
  - replay of the control's raw and EMA grids;
  - callback equivalence, target substitution, cyclic shuffle and cover validity;
  - a smoke test, with sidecar `non_evidential` markers and no in-place edits;
  - save-before-assert, with launch-specific paths;
  - halt and escalate on any plan inconsistency before launch.
- **Descriptive outputs in every training record.** Training loss against development NLL per look block, which tracks the train–development gap seen in E0050. F1 curves at the control's locked EMA cutoffs.

## Batch 11

### E0051 — a global causal-order input block (lead experiment)

**Rationale.**
- The encoder sees only local cover-graph information: in-degree, out-degree, longest-chain depths to the past and future, and position. It aggregates by mean over cover parents and children, over five hops in all.
- At true prefixes, the decoder only has to tell, for each candidate parent i of atom t that no accepted later parent has blocked, whether i precedes t or is spacelike to it. Accept-and-block then removes implied links.
- In 1+1D that relation is a comparison of light-cone coordinates (u, v). For a sprinkle into a diamond, the sizes of an atom's causal past and future are about N·u·v and N·(1−u)(1−v). Together these fix (u, v) up to the left–right swap, which neighbours can resolve.
- Those sizes are not encoder inputs, because the existing "past" and "future" are longest-chain depths, a much coarser and noisier estimate. Local message passing has to infer them, and probably imperfectly.
- This experiment tests whether giving the encoder global order information helps, where E0050 found that extra local capacity did not.

**Construction.** E0050's architecture, with the second block reading global inputs instead of local ones.
- **Causal matrix.** For each graph, compute the causal matrix C, the transitive closure of the input cover. This is a deterministic function of the encoder's own input, so no target reaches the decoder or the rollout.
- **Features.** `g = cat(the five existing features, |past|/63, |future|/63)`.
- **Global input.** `x_g = cat(g, P̄@g, F̄@g)`, where P̄ and F̄ are the row-normalized causal past and causal future of C. This gives 21 dimensions.
- **First layer.** `h_g = tanh(first_glob(x_g))`, with `first_glob` an `nn.Linear(21, 48)` built with `skip_init` from a generator seeded `20261207 + seed`, uniform on ±1/√21, weight then bias.
- **Second layer.** `H_g = cat(h_g, parents@h_g, children@h_g)`, followed by a zero, bias-free `second_glob` of shape (16 × 144), added to `z0` beside E0048's `second_wide` term.
- Everything else is E0048's recipe: 138,240 updates, 96-update looks, the 6,144 pool, duals on even passes, and constant Adam at 0.001 with clip 10.

**Comparisons.**
- **Primary:** E0051 EMA minus E0048 EMA.
- **Descriptive:**
  - E0051 minus E0050, both EMA. This is the information effect at matched added capacity: the same 48 units and the same 16 × 144 projection.
  - E0051 raw minus E0048 raw.

**Extra gates.**
- The transitive reduction of C must equal the input cover for every pool and development graph.
- The new features must be computed from the input cover only.
- `first_wide` must equal E0048's draw.

**Diagnostics on the control's frozen EMA states**, written in the scoring stage, descriptive, and never used for selection:
1. A cross-fitted ridge probe (two folds over the 64 development graphs) of |past| and |future| from E0048's 16-dimensional codes. If the codes already encode them almost perfectly, a null in E0051 is expected.
2. True-prefix F1 against free-rollout F1 on E0048. The gap was last measured on E0038 and E0041.
3. An error taxonomy at the locked cutoffs:
   - missed cover links;
   - false proposals of spacelike atoms;
   - false proposals that blocked a true parent.

   For each, report the margin |s| at the wrong decision. This settles the question the batch-10 review left open about E0049.

**Expected gain and cost.** Expected gain is +0.003 to +0.015, the largest variance and the best prior. Cost is about 65–75 minutes.

### E0052 — a parallel pair-scorer branch (readout capacity)

**Rationale.** The pair scorer is small: `cat(child, parent, child·parent)` of 48 dimensions, through 32 tanh units, to one output. The encoder's hidden width has stopped paying off (E0050), so the readout may now limit how well pairs are told apart.

**Construction.** Add a separate branch to `residual`, so that the start is bitwise exact. Widening the existing MLP would reorder summations. The branch is:
- the same 48-dimensional pair input;
- an `nn.Linear(48, 32)` with tanh, from a generator seeded `20261208 + seed` with `skip_init`, uniform on ±1/√48;
- a zero, bias-free `Linear(32, 1)`.

The rest is the incumbent recipe.

**Gates.** The residual matrix is bitwise equal at the start. The zero output layer receives a nonzero gradient at update 1, and the branch's first layer receives exactly zero.

**Expected gain and cost.** Expected gain is 0 to +0.004. Cost is about 70 minutes, because the scorer runs on all 2,016 pairs per graph.

### E0053 — constant learning rate 0.002

**Rationale.**
- Budget has been the most reliable lever: E0027, E0029, E0038, E0044 and E0048 all gained from more updates.
- Lower or decaying rates trailed the constant rate (E0014, E0026, E0035, E0043).
- The clip is active at every update, so Adam effectively steps on normalized gradients, and progress per update scales with the rate.
- The EMA primary arm absorbs the extra iterate noise.

**Single factor.** Adam's rate goes from 0.001 to 0.002. Everything else is the incumbent recipe.

**Gates.** Start identity and the batch trace are as for the control. Divergence from update 1 is declared. The rate must be constant at 0.002 in one group.

**Expected gain and cost.** Expected gain is −0.003 to +0.005. Cost is about 55 minutes.

### E0054 — the 12,288-graph pool at a fixed budget

This is the batch-10 review's follow-up 1.

**Rationale.** E0050's second block lowered training loss while development NLL worsened late in the run, a widening train–development gap.

**Counter-evidence.** On the narrow model, doubling the pool at a fixed budget was neutral to slightly negative: E0039 against E0041 is about −0.001.

**Single factor.** The pool: pilot 384 plus train-extra-01, -02 and -03, which is 180/180 presentations per graph. Everything else is the incumbent recipe at 138,240 updates.

**Gates.**
- train-extra-03 must match its E0039 manifest.
- The first 48 updates' batches and orientation must equal E0039's stream for this pool and seed.
- Each pass must cover all 12,288 rows once.

**Expected gain and cost.** Expected gain is −0.002 to +0.003. Cost is about 60 minutes. C0002 must be checked against train-extra-03.

### E0055 — the pre-registered combination or budget step

This rule is registered now, before any of E0051–E0054 has run.

**Q** is the set of factors from E0051–E0054 that were not promoted, but whose primary EMA contrast had a positive mean and positive deltas in both seeds.

- **If Q has two or more factors,** E0055 applies all of them together to the incumbent recipe at 138,240 updates. The control is the incumbent's EMA states.
- **Otherwise,** E0055 doubles the incumbent's budget to 276,480 updates, plus Q's single factor if there is one. Looks are every 192 updates, 1,441 in all.
  - The prefix gate requires looks 0–720 to equal the incumbent's even looks.
  - The truncation arm uses the earliest EMA-NLL minimum over the incumbent's even looks. It does not try to reproduce the incumbent's selection: E0048's EMA looks, 1427 and 1415, are odd and unreachable. This avoids E0048's pre-launch amendment.

**Cost.** About 1–2 hours.

The batch-11 review runs after E0055.

## Batch 12 (provisional, to be re-ranked after the batch-11 review)

- **E0056 — EMA horizon.** Replay the incumbent bit for bit with a second EMA tracker at decay 0.999. This is the single factor on the primary arm, and it is the batch-10 review's follow-up 3. Expected 0 to +0.002, about 60 minutes.
- **E0057 — the global follow-up.**
  - **If E0051 favored the candidate in both seeds,** make one neighbor-residual pass aggregate over the causal past and future (P̄, F̄) instead of cover neighbours. This adds global message passing at the code level.
  - **Otherwise,** run a gradient-clip ablation. The clip rescales every update by about 0.02–0.03, which down-weights hard batches. Set the clip to a value that is never active.
- **E0058 — data scale.** Run this only if E0054 favored data. Generate train-extra-04 with 6,144 graphs, using new seeds after 111904, the local CausalSets.jl `SparseLinksCauset` worktree, and the Silo drive. Test an 18,432-graph pool.
- **E0059 — exposure bias.** Run this only if E0051's diagnostic shows a free versus true-prefix gap of at least 0.01 on the incumbent, with misses or blocking errors at small margins. Train with noisy prefixes: decoder states built from covers with a small, fixed fraction of parent links dropped or added. Generated-prefix training was null in E0008, but on a much weaker model.
- **E0060 — selection optimism.** No new weights. Cross-fit checkpoint and cutoff selection for the incumbent's EMA arm, as E0031 did for raw. This measures the selection optimism before any freeze decision.

## Batch 12, re-ranked after the batch-11 review (registered 2026-12-04, before any batch-12 plan)

E0055 is the incumbent (EMA 0.9448721; 276,480 updates; about 2.9 hours per seed). The user raised the per-experiment cap to 12 hours (run-stage deadline 11 h 50 min). The [batch-11 review](../reviews/batch-11.md) re-ranked the candidates above. This section replaces the provisional list; nothing in it has run.

**Order.**
- **E0056 — global message passing in the third residual pass.** The third pass's messages become `cat(P̄@z, F̄@z)` instead of `cat(incoming@z, outgoing@z)`, from the closure the global block already computes, with the same zero 16×32 parameter. The start is bitwise E0055's. Control: E0055 EMA. About 3.0–3.3 h.
- **E0057 — the branch-removal corner.** E0051's recipe at 276,480 updates, looks every 192 updates. Control: E0055 EMA. This completes the branch × budget 2×2 on shared streams. Its looks 0–720 must equal E0051's even looks bitwise. The truncation arm cannot reproduce E0051's odd-look selections (1419, 1417). About 2.0 h.
- **E0058 — constant rate 0.002 on E0055's recipe.** Control: E0055 EMA. About 3.0 h.
- **E0059 — the closing budget step.** The current incumbent's recipe at 552,960 updates (2,880 passes, a look every 192 updates, 2,881 looks), plus Q. About 6–7 h.
- **E0060 — EMA horizon 0.999,** read from a second tracker inside E0059's fit and registered as its own record before E0059 launches.

**E0059's rule, registered now.** Q is the set of factors from E0056–E0058 that were not promoted but whose primary EMA contrast had a positive mean and positive deltas in both seeds. For E0057, the factor is "remove the branch".
- **The base.** It is the incumbent after E0058, which may be E0055 or a promoted E0056–E0058 record. All of these run 276,480 updates with looks every 192 updates.
- **If Q is empty,** E0059 is the base recipe at 552,960 updates. Its looks 0–1,440 must equal the base's looks bitwise: NLL, raw-state hashes, trace and orientation log. The truncation arm, the earliest EMA-NLL minimum over looks 0–1,440, must reproduce the base's selection, cutoffs, grids and F1 exactly.
- **If Q has one factor,** add it. Looks 0–1,440 must then equal that factor's record bitwise, and the truncation arm must reproduce that record's selection.
- **If Q has more than one factor,** add them all. There is no archive prefix gate; start identity against the base applies. The truncation arm is reported descriptively.
- **Promotion** uses the ordinary rule against the incumbent's EMA states.

**E0060's rule.** It is a valid single-factor record only if E0059's looks 0–1,440 replay the incumbent bitwise, which is the case when Q is empty. The candidate is the 0.999 tracker at its earliest 0.999-EMA NLL minimum over looks 0–1,440, calibrated as usual. The control is the incumbent's EMA states. If the replay condition fails, E0060 runs separately as a bitwise replay of the incumbent with the second tracker.

**Standing additions to every training plan from E0056.**
- A frozen-state NLL, raw and EMA, on a fixed 64-graph subset of the training pool in original orientation, every 12th look. The subset is the first 64 pool rows in row order. It is descriptive and is never used for selection.
- A saved resumable end state per seed: raw and EMA tensors, Adam moments and step counts, the stream generator state and position, and the look index. A resume-equality gate in preflight shows that a run of N updates saved and resumed for M more equals a continuous N + M run bitwise.
- The coordinator checks plan arithmetic before registration: presentations per graph = updates × 32 / pool, and each orientation gets half. Workers stop on any inconsistency.

**Not now.** Data scale (E0054 did not favor data) and exposure-bias training (E0055's gap is +0.0075, below 0.01). The audit cohort the review suggested is put to the user; it is not a batch-12 record and never enters selection.

## Excluded, with reasons

- **Already tested:**
  - lower or decaying rates (E0014, E0026, E0035, E0043);
  - weight decay (E0034) and dropout (E0020);
  - soft-F1 penalty (E0013);
  - reachability supervision (E0018);
  - learned neighbour weighting (E0015);
  - birth-dependent cutoffs (E0010);
  - code-predicted count caps (E0005);
  - generated-prefix mixtures (E0008);
  - within-batch interleaving (E0036);
  - more linear residual passes (E0045);
  - more local width (E0050);
  - beam search (E0049).
- **Outside the ordinary track until the user decides:**
  - changing the 16-dimensional latent or adding a bottleneck. The user deferred this on 2026-12-04. The E0051 probe gives the first data on what the codes contain.
  - unfreezing the decoder, which would change the research question.
  - code-level ensembles, which would double the latent.

## Budget

Batch 11 is about 5–6 hours of runs plus the review. With the count at 2, the 15-record stop rule leaves room for both batches.
