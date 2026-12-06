# Coordinator cycle procedure

A scheduled task starts a fresh coordinator session every hour. Each session reads [STATE.md](STATE.md) and either exits at once or runs **one** experiment cycle. The ledger ([README.md](README.md)), the current batch proposal and the latest result files hold everything else. Do not read old transcripts.

Repository root: `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav`, branch `autoencoder-audit-fixes`. Program folder: `experiments/autoencoder-program/`. Archive: `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Python: `.venv/bin/python`.

## User constraints (verbatim, always in force)

- The untracked `analysis/` may be read but "never stage, move or delete it".
- "Do not create a worktree or switch branches."
- "Never redraw the cohort or rerun completed inference without the user's approval."
- "Keep confirmation results out of any model selection. Honor a user stop immediately."
- Delegate implementation and runs to a fresh Sonnet subagent (model `sonnet`, effort `low`, type `general-purpose`, background). Reviews go to a fresh Opus subagent (model `opus`, effort `xhigh`, type `Plan`, read-only). Never fork. Wait for the notification; never poll.
- Never start other sessions, and never create, change or delete scheduled tasks.

## 1. Gate (always; keep it cheap)

1. Read `STATE.md` only.
2. If `status` is `STOPPED` or `WAITING_FOR_USER`, end the session at once with a one-line note. Do nothing else.
3. If `lock` is held and its `since` is less than 13 hours ago, end the session at once.
4. If `lock` is held and older than 13 hours, the previous cycle died. Check the in-flight record's archive:
   - sealed (`artifact-manifest.json` exists and its read-back passes): continue at step 3 (record it);
   - otherwise: set `status: WAITING_FOR_USER` with the question "E00NN's cycle died before sealing; how to proceed?", commit and push `STATE.md`, and end. Never relaunch a fit on your own.
5. Check the archive mount (`df` on the archive path). If it is missing, end without changing anything.
6. Take the lock: set `lock` to this session with the current UTC time, commit `STATE.md` alone ("Take coordinator lock") and push. Then continue.

## 2. Register and dispatch (when `next_action` is to run an experiment)

1. Read the current batch proposal, the previous record's `plan.md` and `result.md`, and any review corrections named in `STATE.md`.
2. Write `experiments/E00NN/plan.md`, following the previous plan's structure and the batch proposal. Before committing: check every number against sealed files (cutoffs, digests, `cutoff_source` keys, curve layouts), check the plan arithmetic (presentations = updates × 32 / pool, half per orientation), and list every locked manifest.
3. Add the registration sentence to the README narrative, commit the plan and README ("Register E00NN …"), and push. Record the commit and the plan's SHA-256.
4. Dispatch the worker with the template below. Update `STATE.md` (`in_flight`, `next_action: record E00NN`) and commit it with the lock still held.
5. Wait for the worker's notification. Do not poll and do not read its output file.

## 3. Record (when the worker reports, or a sealed record is unrecorded)

1. Run `tools/recompute_primary.py E00NN --control <incumbent> --control-cutoffs <c7> <c17>` (add `--extra` for descriptive contrasts). It verifies the manifest and recomputes the primary. For a resumed record whose selection spans another record's looks, check the selection in the sealed `summary.json` instead of the script's own-curve line.
2. If anything fails to reproduce, or the worker reports a gate failure or an unresolved failure, do not promote: record what is known, set `WAITING_FOR_USER` with the question, and stop after step 5.
3. Before claiming anything is missing, check the sealed summary keys. Check every superlative ("lowest", "first", "every") against the ledger and sealed references.
4. Write `result.md` in the structure of the latest result (decision, table, contrasts, fragility if applicable, reading, checks, run and deviations, archive with checkpoint and source digests). Report interactions with intervals as resolved or unresolved; read zero-ablations as co-adaptation; note when diagnostics compare different cutoffs.
5. Update the README: add the ledger row (review column `Pending (batch NN)`), the candidates list, the incumbent and count line, and one narrative sentence.
6. Apply the counting rule from the plan: promote only if the primary EMA gain is ≥ 0.005, both seeds are positive and the bootstrap lower bound is > 0. A promotion resets the count to zero and makes the record the incumbent; any other valid completion adds one.
7. Commit the five worker source files, `result.md` and README by name ("Record E00NN …"), and push.

## 4. Review (after the fifth record of a batch)

Dispatch the Opus reviewer with a brief like the batch-13 one (read-only; leakage, unfair comparisons, recomputation, unsupported conclusions, coordinator errors, ranked follow-ups with a registered closing rule, items for the user). Spot-check its new claims against sealed files, publish it as `reviews/batch-NN.md`, apply its required corrections with exact-once replacements, set the five rows' review column, write `proposals/batch-(NN+1).md` from its follow-ups, and commit and push ("Publish batch-NN review …"). If the review raises a decision for the user that the proposal makes blocking, set `WAITING_FOR_USER`.

## 5. Hand over (always the last step of a cycle)

Rewrite `STATE.md` completely (replace it; keep it short), release the lock (`lock: free`), commit `STATE.md` alone ("Update coordinator state …") and push. End the session.

Stop rules, checked when writing the new state:
- the count reaches 15 → `STOPPED`, with the next action "close the partial batch, freeze C0002 per the ledger's procedure — needs the user";
- a registered question for the user is pending (for example batch 14's early-stop question) → `WAITING_FOR_USER`;
- the user recorded a stop → `STOPPED`.

## Worker brief template

> You are the coding and evaluation worker for experiment E00NN in the QuantumGrav autoencoder research program. Working directory: the repository root above (branch `autoencoder-audit-fixes`). Use `.venv/bin/python`. Read `AGENTS_claude.md` and `guidelines_claude.md`, then the plan `experiments/autoencoder-program/experiments/E00NN/plan.md`. Plan SHA-256 `…`; launch commit `…`; verify both first. Execute the plan exactly, in order: storage checks, smoke test, preflight, fit, select and score, analyse, seal, read back. Archive root `…/E00NN/attempt-01/`. Write new source only under `experiments/autoencoder-program/experiments/E00NN/`. [One paragraph naming the base runner and the key implementation notes.]
>
> Rules: no state-changing git commands; never stage, move or delete `analysis/`; never read the pilot test payloads or metrics or the A0001 cohort; never delete anything under the attempt directory (rename a failed smoke directory and name it in `repair-log.json`); if the plan is inconsistent or a consumed manifest has no recorded digest, stop before the real fit and report; halt on any failed gate; a non-finite value is a valid failure (seal and report, no retry); run the two seeds as parallel background processes and wait with blocking loops `n=0; while kill -0 PID 2>/dev/null && [ $n -lt 3 ]; do sleep 58; n=$((n+1)); done; date`, each call under 10 minutes; check sealed summary keys before calling anything missing; leave no background processes (stale PID 35211 is not yours).
>
> **Report.** Write the full report (commands, digests, runtime, every gate, selection table, all contrasts, diagnostics, deviations, first unresolved failure) to `E00NN/attempt-01/worker-report.md` **before sealing**, so it is in the manifest. Your final message must be a summary of at most 40 lines: verdict, sealed manifest SHA-256, source file SHA-256s, checkpoint SHA-256s, selected looks and cutoffs, primary mean, interval and seed deltas, raw secondary, any failed gate, every deviation in one line each, and decisions for the coordinator.
