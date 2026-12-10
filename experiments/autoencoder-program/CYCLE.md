# Coordinator cycle procedure

A scheduled task starts a fresh coordinator session every three hours (user instruction, 2026-12-10; hourly before). Each session reads [STATE.md](STATE.md) and either exits at once or does **one** short piece of coordinator work:
- dispatch an experiment;
- record a sealed experiment;
- dispatch a batch review;
- publish a finished review.

It then hands over and ends. **Exception (user instruction, 2026-12-08):** a session that records an experiment (§3) continues straight into the next dispatch, the next experiment (§2) or the batch review (§4.1), and hands over once at the end, so a new worker or reviewer is already running when it ends. It never chains further: no session records the experiment it dispatched. No session waits for a long-running worker or reviewer. Each writes its outcome to files that a later session reads. The ledger ([README.md](README.md)), the current batch proposal and the latest result files hold everything else. Do not read old transcripts.

Repository root: `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/QuantumGrav`, branch `autoencoder-audit-fixes` (until 2026-12-09 the program ran on an arm64 host at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav`; records E0071 and earlier were produced there). Program folder: `experiments/autoencoder-program/`. Archive: `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Python: `QuantumGravPy/.venv-intel/bin/python` (Intel x86_64, CPU torch 2.2.2, numpy < 2), set up as described in `QuantumGravPy/use_on_this_machine.md`. The coordinator's numpy-only tools (`tools/recompute_primary.py`) also run under it.

## User constraints (verbatim, always in force)

- The untracked `analysis/` may be read but "never stage, move or delete it".
- "Do not create a worktree or switch branches."
- "Never redraw the cohort or rerun completed inference without the user's approval."
- "Keep confirmation results out of any model selection. Honor a user stop immediately."
- Delegate implementation and runs to a fresh Sonnet subagent (model `sonnet`, effort `low`, type `general-purpose`, background). Reviews go to a fresh Opus subagent (model `opus`, effort `xhigh`, type `general-purpose`, background), read-only except for its one draft file. Never fork.
- **Never wait for a worker or reviewer.** After dispatching, hand over and end the session. If a worker or reviewer notification later arrives in a session that has already handed over, reply with one line and do nothing else: read nothing, record nothing. A later scheduled session acts on the files.
- Never start other sessions, and never create, change or delete scheduled tasks.
- **This machine (user instruction, 2026-12-09).** It has compatibility issues: always read `QuantumGravPy/use_on_this_machine.md` (local, untracked) before running anything, and follow it. Install packages only with its constraints file.
- **Memory (user instruction, 2026-12-09).** The machine has 64 GB of RAM, and no run may exceed it. Every plan and pipeline carries a memory safeguard: the preflight measures each child process's peak RSS and projects the total for all processes that run in parallel; a projection above 48 GiB is a preflight failure. During the run the pipeline polls the total RSS of itself and its children at least every 30 s, and if it exceeds 56 GiB it terminates the children and seals as `failed_sealed` with `last_error` naming the memory cap. Reduce parallelism (for example, run seeds sequentially) only through a registered plan amendment.

## 1. Gate (always; keep it cheap)

1. Read `STATE.md` only.
2. If `status` is `STOPPED` or `WAITING_FOR_USER`, end the session at once with a one-line note. Do nothing else.
3. If `lock` is held and its `since` is less than 13 hours ago, end the session at once.
4. If `lock` is held and older than 13 hours, the previous session died. Set `lock: free` in your working copy and continue with step 5. The in-flight check below decides what happens next.
5. Check the archive mount (`df` on the archive path). If it is missing, end without changing anything.
6. **In-flight check.** If `in_flight` names an experiment or a review, read only its status file (below) and act on its state. Otherwise go to step 7.

   | State | Action |
   | --- | --- |
   | still running (worker or pipeline active, heartbeat fresh) | end the session at once without changes |
   | sealed success | take the lock, go to §3 |
   | sealed failure | take the lock, go to §3 (step 3.2 decides) |
   | preflight failure (worker stopped before the fit) | take the lock, record what is known, set `WAITING_FOR_USER` with the question, hand over |
   | dead (no seal; PID gone or heartbeat stale) | take the lock, set `WAITING_FOR_USER` with "E00NN's pipeline died before sealing; how to proceed?", hand over. Never relaunch on your own. |
   | review draft complete | take the lock, go to §4 step 2 |
   | review draft missing more than 6 hours after dispatch | take the lock, set `WAITING_FOR_USER` with "batch-NN review produced no draft; how to proceed?", hand over |

7. Take the lock: set `lock` to this session with the current UTC time, commit `STATE.md` alone ("Take coordinator lock") and push. Then continue with `next_action`.

### Experiment status

The status file is `E00NN/attempt-01/pipeline-status.json` in the archive. It has these fields:
- `stage`: one of `worker`, `preflight_failed`, `pipeline`, `sealed`, `failed_sealed`;
- `pid`;
- `started_utc`;
- `heartbeat_utc`;
- `last_error`.

| Condition | State |
| --- | --- |
| `artifact-manifest.json` exists and `verify_seal.py` reads it back | sealed (`stage` says success or failure) |
| `stage` is `worker` and dispatch was less than 3 h ago | still running (the worker is in implementation or preflight) |
| `stage` is `pipeline`, `kill -0 pid` succeeds and `heartbeat_utc` is less than 1 h old | still running |
| `stage` is `preflight_failed` | preflight failure; the reason is in `worker-report.md` |
| anything else, including no status file 3 h after dispatch | dead |

### Review status

The draft is `reviews/batch-NN/review-draft.md` in the archive. It is complete when its last line is `<!-- review complete -->`.

## 2. Register and dispatch (when `next_action` is to run an experiment)

1. Read the current batch proposal, the previous record's `plan.md` and `result.md`, and any review corrections named in `STATE.md`.
2. Write `experiments/E00NN/plan.md`, following the previous plan's structure and the batch proposal. Before committing:
   - check every number against sealed files (cutoffs, digests, `cutoff_source` keys, curve layouts);
   - check the plan arithmetic (presentations = updates × 32 / pool, half per orientation);
   - list every locked manifest.
3. Add the registration sentence to the README narrative, commit the plan and README ("Register E00NN …"), and push. Record the commit and the plan's SHA-256.
4. Dispatch the worker with the template below.
5. **Hand over at once (§5)** (if this session also recorded an experiment, this is its single hand-over). In the new state:
   - set `in_flight` to E00NN with the dispatch time (UTC);
   - set `next_action` to "record E00NN once sealed";
   - release the lock.

   Then end. Do not wait for the worker.

## 3. Record (when the in-flight check finds a sealed record)

1. Read the sealed `worker-report.md`, then run `tools/recompute_primary.py E00NN --control <incumbent> --control-cutoffs <c7> <c17>` (add `--extra` for descriptive contrasts). It verifies the manifest and recomputes the primary. For a resumed record whose selection spans another record's looks, check the selection in the sealed `summary.json` instead of the script's own-curve line.
2. Decide whether the record can be promoted:
   - If anything fails to reproduce, or the record is a sealed gate failure or an unresolved failure, do not promote. Record what is known, set `WAITING_FOR_USER` with the question, and stop after step 5.
   - A sealed numerical failure (a non-finite value) is a valid completion. Record it and count it.
3. Before claiming anything is missing, check the sealed summary keys. Check every superlative ("lowest", "first", "every") against the ledger and sealed references.
4. Write `result.md` in the structure of the latest result:
   - sections: decision, table, contrasts, fragility if applicable, reading, checks, run and deviations, and archive with checkpoint and source digests;
   - report interactions with intervals, as resolved or unresolved;
   - read zero-ablations as co-adaptation;
   - note when diagnostics compare different cutoffs.
5. Update the README:
   - add the ledger row, with review column `Pending (batch NN)`;
   - update the candidates list and the incumbent and count line;
   - add one narrative sentence.
6. Apply the counting rule from the plan: promote only if the primary EMA gain is ≥ 0.005, both seeds are positive and the bootstrap lower bound is > 0. A promotion resets the count to zero and makes the record the incumbent; any other valid completion adds one.
7. Commit the worker's source files, `result.md` and README by name ("Record E00NN …"), and push.
8. Continue in the same session, keeping the lock, without re-reading files already read:
   - First check the stop rules of §5 and the record's own decision. If the count reached 15, the record is unresolved, or a user question is pending, skip the dispatch and hand over (§5) with that state.
   - If this was a batch's fifth record, dispatch that batch's review (§4.1).
   - Otherwise register and dispatch the next experiment (§2), with the README registration sentence in its own "Register E00NN …" commit.
   - Then hand over once (§5): `in_flight` names the newly dispatched worker or review. Do not wait for it; the experiment itself runs outside this session and a later session records it.

## 4. Review (after the fifth record of a batch)

1. **Dispatch** (when `next_action` is to dispatch the review):
   - Send the Opus reviewer a brief like the batch-13 one. It is read-only and covers leakage, unfair comparisons, recomputation, unsupported conclusions, coordinator errors, ranked follow-ups with a registered closing rule, and items for the user.
   - Tell it to write its full review to `reviews/batch-NN/review-draft.md` in the archive, the only file it may write, and to end the file with the line `<!-- review complete -->`.
   - Hand over at once (§5). Set `in_flight` to the batch-NN review with the dispatch time (UTC) and `next_action` to "publish batch-NN review once the draft is complete". Then end.
2. **Publish** (when the in-flight check finds the draft complete):
   - Spot-check the review's new claims against sealed files, and publish it as `reviews/batch-NN.md`.
   - Apply its required corrections with exact-once replacements.
   - Set the five rows' review column.
   - Write `proposals/batch-(NN+1).md` from its follow-ups.
   - Commit and push ("Publish batch-NN review …").
   - If the review raises a decision for the user that the proposal makes blocking, set `WAITING_FOR_USER`.
   - Hand over (§5).

## 5. Hand over (always the last step of a session that took the lock)

Rewrite `STATE.md` completely (replace it; keep it short) and release the lock (`lock: free`). Set `in_flight` to whatever is still running, or `none`. Commit `STATE.md` alone ("Update coordinator state …"), push, and end the session.

Stop rules, checked when writing the new state:
- the count reaches 15 → `STOPPED`, with the next action "close the partial batch, freeze C0002 per the ledger's procedure — needs the user";
- a registered question for the user is pending (for example batch 14's early-stop question) → `WAITING_FOR_USER`;
- the user recorded a stop → `STOPPED`.

## Worker brief template

> You are the coding and evaluation worker for experiment E00NN in the QuantumGrav autoencoder research program. Working directory: the repository root above (branch `autoencoder-audit-fixes`). Use `QuantumGravPy/.venv-intel/bin/python`. Read `QuantumGravPy/use_on_this_machine.md` first (this Intel Mac has compatibility constraints; follow it), then `AGENTS_claude.md` and `guidelines_claude.md`, then the plan `experiments/autoencoder-program/experiments/E00NN/plan.md`. Plan SHA-256 `…`; launch commit `…`; verify both first. Archive root `…/E00NN/attempt-01/`. Write new source only under `experiments/autoencoder-program/experiments/E00NN/`. [One paragraph naming the base runner and the key implementation notes.]
>
> **Status file.** First create the attempt directory and write `pipeline-status.json` with `stage: "worker"` and `started_utc`.
>
> **Your part (interactive).** Do the storage checks, implementation, smoke test, preflight, time projection and memory projection (the machine has 64 GB of RAM: measure each child's peak RSS in the smoke test or preflight and project the parallel total; above 48 GiB is a preflight failure). If any of them fails, or the plan is inconsistent, or a consumed manifest has no recorded digest:
> 1. Write the reason to `worker-report.md`.
> 2. Set `stage: "preflight_failed"` with `last_error`.
> 3. Stop. Launch nothing.
>
> **The detached pipeline.** Write `pipeline.py` under the experiment's source folder. It runs fit → select and score → analyse → write `worker-report.md` → seal → read back, unattended. It must:
> - run the two seeds' fits as parallel child processes and wait for both;
> - enforce the memory safeguard: poll the total RSS of the pipeline and its children at least every 30 s, record the peak in `pipeline-status.json`, and above 56 GiB terminate the children and seal as `failed_sealed` with `last_error` "memory cap";
> - update `pipeline-status.json` (`stage: "pipeline"`, `pid`, `heartbeat_utc`, current step) at least every 10 minutes and at every stage change;
> - generate the full `worker-report.md` itself before sealing. It covers commands, digests, runtime, every gate, the selection table, all contrasts, diagnostics, deviations and the first unresolved failure. Put the worker's pre-launch notes at its top;
> - on any failed gate, exception or non-finite value: write a failure record and the report, seal what exists, and set `stage: "failed_sealed"` with `last_error`. Never retry. A non-finite value is a valid failure;
> - on success, set `stage: "sealed"` after the read-back passes.
>
> Launch it detached: `nohup QuantumGravPy/.venv-intel/bin/python …/pipeline.py … > …/attempt-01/pipeline.log 2>&1 &`. Record the PID, confirm the first heartbeat and that both fits have started, then end. Do not wait for the fit.
>
> **Rules.**
> - No state-changing git commands.
> - Never stage, move or delete `analysis/`.
> - Never read the pilot test payloads or metrics or the A0001 cohort.
> - Never delete anything under the attempt directory. Rename a failed smoke directory and name it in `repair-log.json`.
> - Halt on any failed gate.
> - Check sealed summary keys before calling anything missing.
> - Leave no background processes other than the pipeline. Stale PID 35211 is not yours.
>
> **Final message.** At most 20 lines:
> - the verdict so far (launched, or preflight failed);
> - the pipeline PID and start time;
> - the source file SHA-256s, including `pipeline.py`;
> - the preflight gate results;
> - the time projection;
> - every deviation, one line each.

## Reviewer brief additions

> Your assignment is read-only: write nothing except `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/reviews/batch-NN/review-draft.md` (create the folder). Write the complete review there, and end the file with the line `<!-- review complete -->` only when it is finished. Your final message is one line confirming the path.
