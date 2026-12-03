# Continuous autoencoder research (Claude Code)

## 1. Start or resume

Open a Claude Code session in the `autoencoder-audit-fixes` worktree, either in the desktop app's Code tab with that folder or by running `claude` from it. Select **Claude Opus 5.5, Medium effort**: use the model picker in the app, or `/model opus` and `/effort medium` in the CLI (equivalently `claude --model opus --effort medium`). Start the supplied prompt with `/loop` and no interval. Claude then chooses its own wakeup delay, so the same session continues when idle. Background subagents wake the coordinator when they finish, so the loop's wakeups act only as a fallback. To pause, stop the session. To resume, reopen it from the app's session list or run `claude --continue` (most recent session in this directory) or `claude --resume` (choose from a list), then restart the `/loop` with the same prompt if it is no longer running. A loop is tied to its session and client. [Run prompts on a schedule](https://code.claude.com/docs/en/scheduled-tasks) · [Common workflows](https://code.claude.com/docs/en/common-workflows)

The program runs in the main checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` with `autoencoder-audit-fixes` checked out. The earlier audit worktree `/private/tmp/quantumgrav-autoencoder-audit-fixes` no longer exists, and paths given under it mean the same relative paths here. Verify the branch, working tree, active agents, `origin`, and the external archive before dispatch. The intended remote is `https://github.com/ssciwr/QuantumGrav`. Preserve existing local changes, including the untracked `analysis/` helpers, which are never staged. Keep one active coordinator and this single checkout for the serial program. Run Claude Code directly in this checkout: do not start the coordinator with `claude --worktree` and do not spawn workers with `isolation: "worktree"`, because both create another worktree and branch. [Common workflows](https://code.claude.com/docs/en/common-workflows)

The latest historical incumbent is the per-atom link encoder with a nonlinear parent-score residual and validation-calibrated greedy decoding. Its reported free ordered cover-link F1 was **0.7534** on the repeatedly observed 64-graph pilot test fold. The historical runner and report are in `analysis/atom_tables/autoencoder/` in the main QuantumGrav checkout. The pilot data, birth-position decoder patch, and early runs are in the audit worktree. Treat these as inputs with provenance. The first coding handoff should reproduce the incumbent on the program's development cohort, identify the necessary files and artifact hashes, and prepare a reproducible baseline in the audit worktree. Inspect and integrate that scoped work separately from the first counted experiment.

## 2. Run one experiment at a time

Use explicit model and effort settings. Dispatch **Claude Sonnet 5.5 (`sonnet`), `low`** for all implementation and empirical work. Dispatch a different **Claude Opus 5.5 (`opus`), `xhigh`** for independent review. Give each a fresh, self-contained assignment with the exact worktree and relevant paths. Spawn each coder and reviewer as a new subagent with the Agent tool's `model` and `effort` set, or from a `.claude/agents/` definition whose frontmatter fixes `model` and `effort`. A `fork` inherits the coordinator's context and model and ignores a model override, so it cannot fill either role. Use Claude Code's native delegation: run subagents in the background and wait for their completion notification. If the required role settings are unavailable, record the runtime blocker and preserve state. [Create custom subagents](https://code.claude.com/docs/en/sub-agents) · [Model configuration](https://code.claude.com/docs/en/model-config)

The coordinator writes the hypothesis, chooses the control and success criterion, and saves the exact handoff before the coder begins. The coordinator owns decisions, documentation, Git, and reporting. The coder owns code changes, commands, tests, training, evaluation, and artifacts. After sending a handoff, the coordinator waits for that agent's report without polling. A fallback wakeup without a report is a reason to check on the pending task and wait again. Resume an existing subagent with `SendMessage` to its agent ID, or continue a recovered run, before launching a replacement. Dispatch genuine scientific changes sequentially so each result can inform the next one.

Use `experiments/autoencoder-program/` for the program ledger and result records. Use a monotonically increasing ID such as `E0001`. Record the original plan, control and candidate, base commit and any input diffs, paths owned by the worker, split and code hashes, configuration, commands, budgets, seeds, measures, report, and outcome. Reference a result's publication commit from the Git history or in a subsequent ledger update. On restart, recover the pending experiment ID, last published result, incumbent, review position, and no-improvement count before assigning work. Keep resumes and retries on the same ID.

### Prompt Sonnet for one verifiable assignment

Use Sonnet for a bounded comparison, reproduction, or repair with a clear output. At `low` effort the coder plans little on its own, so the coordinator resolves the scientific design and ambiguities before dispatch. Start with the requested action, the exact files and functions to reuse or edit, and the measurements that decide completion. Put recurring safeguards here and experiment-specific values in the registered handoff. [Choosing the right model](https://platform.claude.com/docs/en/about-claude/models/choosing-a-model) · [Prompting best practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-4-best-practices) · [Create custom subagents](https://code.claude.com/docs/en/sub-agents)

- **Reproduction and verification.** Name the existing command or entry point, input and expected output hashes, and the seed-level values that must replay. Name the tolerance and its reason. Report a mismatch with the observed value, source evidence, and last completed phase.
- **New experiment.** Name the single scientific change and the equal-budget control. Identify the existing executable harness and the callbacks that may change. Specify the values or tensors that flow through fitting, checkpoint selection, and free inference. Name the checkpoint and threshold tie rules, the primary contrast, and the gain that qualifies.
- **Repair and rerun.** Identify the failed assertion and affected stages, the artifacts that remain usable, the exact fix authorized, and the smallest allowed rerun. Before each launch or resume, save the exact runner bytes or an immutable Git revision, source digests, and the actual command in the external attempt. Preserve the earlier fit traces and logs before changing code. Preserve completed fits if their training and selection remain valid. Reserve a new external attempt for a replacement fit and keep the same experiment ID. The coordinator decides whether to rerun an invalid fit.

Give the worker an execution order with observable checks. A passing phase proceeds to the next registered phase without waiting for routine approval.

```text
Assignment: experiment ID, phase, audit worktree, plan commit and SHA-256.
Inputs and scope: locked artifacts and expected digests, allowed folds, files to read/edit.
Implementation: existing entry point and callbacks to reuse, the one change and its control.
Preflight: verify external write access, record exact commands and code hashes, run the named
  type/shape and equality or tolerance checks before fitting. Check that per-seed, per-arm
  and per-condition output paths are distinct. State which failure stops the run.
Run: exact seeds, budget, calibration and tie rules, output paths and stop conditions.
Verify: independent reference check, expected output fields and artifact read-back.
Return: completed phases, commands, seed scores and paired delta, manifest path and digest,
  actual versus reconstructed evidence, deviations, and the first unresolved failure.
```

For a new encoder or fitting path, verify before optimization that validation encodes with the **current model**. Perturb an encoder parameter in memory, confirm the callback agrees with the original uncached calculation on the same batch and distinguishes the starting codes, then restore and verify exact starting weights. Keep the true-prefix cache limited to frozen parts. Use equality for discrete invariants and explicit tolerances for floating-point comparisons. Exercise the selected-checkpoint diagnostic on the epoch-0 state before fitting. Check the per-graph vector against the reference vector and the scalar mean against the checkpoint scalar. Persist actual fit traces, timing and checkpoint-selection evidence before scoring.

On failure, retain the attempt directory and report the last completed phase, exact error, completed optimizer updates, and artifact paths. The worker may fix routine implementation errors before fitting while preserving startup evidence. Once fitting has begun, reuse verified saved outputs where the registered budget permits. Request a coordinator decision for replacement fits or changes to factors, budgets, or acceptance checks. Leave staging, commits, and pushes to the coordinator.

## 3. Protect evaluation

**Use the original 384 training graphs and 64 development graphs for iteration.** Treat all metrics obtained during model, checkpoint, and threshold selection as development evidence. The 64 pilot test graphs have already influenced this program and are historical. Keep them out of new automatic sweeps and promotion decisions. An adaptive sequence can overfit a repeatedly consulted evaluation fold, even when its labels never enter the optimizer. [Adaptive holdout reuse](https://proceedings.neurips.cc/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html)

**Record exactly what information reaches each stage.** In graph reconstruction, the observed cover graph and declared features computed from it are legitimate encoder inputs. During free decoding use the frozen encoding, announced atom count, and generated prefix. Keep target links, target-derived decoder masks, future truth, graph IDs used as lookups, and test-time fitting out of the free-decoding path. An encoder that forwards link bits or graph-sized information through an undisclosed skip changes the task. Record the latent representation and its size so any reconstruction gain can be interpreted. Memorization with fitted per-graph tables and true-prefix scoring are separate diagnostics.

**Make split integrity inspectable.** Persist graph IDs, generator seeds or independent source groups, generator and split versions, ordered-cover fingerprints, and artifact hashes. Keep draws from the same source graph or transformed copies in a single fold. Check exact duplicates and provenance across folds and report the treatment of isomorphic duplicates when it matters. Fit any preprocessing statistics on training data. Track cache keys and checkpoint provenance so an old checkpoint or code array cannot silently switch folds. [Leakage in machine-learning-based science](https://arxiv.org/abs/2207.07048)

Require direct checks where the experiment changes a data path. For example, assert split and source-group disjointness. Hold codes, size, weights, and randomness fixed and change any scoring targets in the evaluation harness. The generated cover must stay identical. When a claim depends on graph-specific codes, include a matched versus shuffled code control with equal recipient sets.

**Run fresh confirmation once at the end of the program.** Before generating or viewing confirmation graphs, freeze the initial reference and final incumbent, their weights, thresholds, generator and sample size, metric, seeds for inference as needed, and analysis in a committed manifest. The default confirmation cohort is 256 fresh independent 64-atom, 1+1D Minkowski diamond sprinklings. A fresh Claude Sonnet 5.5 `low` evaluation handoff draws an independent generator seed from the operating system after the freeze, records that seed for reproduction, checks overlap against the development data, and evaluates the locked candidates once. Commit the results whatever the outcome. Keep confirmation results out of additional model selection. A subsequent campaign requires a new confirmation cohort. Honor a user stop immediately, including when confirmation is pending.

## 4. Compare and count

The primary metric is **mean per-graph ordered cover-link F1 under free reconstruction** with a validation-calibrated greedy rule. Use the same graph IDs, order convention, model seeds, and budgets for the incumbent and candidate wherever the hypothesis permits. Default training seeds are 7 and 17. Select checkpoints and thresholds on development data, using the predeclared grid and tie rules. Record precision, recall, exact ordered matches, cover validity, teacher-forced link NLL, and runtime as secondary checks where available. Average scores for each graph before aggregation. For a paired interval, average paired differences across seeds within each graph, then bootstrap the paired graph observations, using source groups as the unit when graphs are dependent. Treat intervals on repeatedly used development data as promotion checks.

A default qualifying improvement has all of the following.

1. The mean paired development F1 gain over the current incumbent reaches **0.005 absolute F1**.
2. Both training seeds favor the candidate and the lower endpoint of the paired 95% bootstrap interval exceeds zero.
3. Required correctness checks pass, generated covers remain valid, and the comparison meets the declared input and computation constraints.

Use these defaults for the whole campaign. Record evidence for any new benchmark regime in advance and keep its scores separate. A diagnostic may advance understanding. Promotion and the counter reset require a qualifying primary comparison.

Advance the counter after every valid completed experiment without a qualifying improvement. Reset it on a qualifying improvement. Infrastructure retries and incomplete runs keep their original ID and have no effect on the counter. Record invalid results and repair or invalidate them with evidence. Recompute the counter and incumbent when a review overturns a previous verdict. At **15 consecutive valid experiments without a qualifying improvement**, close the current partial review batch if needed, perform the locked confirmation if the user has not stopped the run, publish the closing report, and stop the `/loop`. An explicit user stop supersedes this procedure. Pause further work when the runtime, permissions, or an external dependency leaves no authorized path.

## 5. Review every five results

After every five completed experiment records, including completed records later judged invalid, stop dispatching new experiments and send the batch to a fresh independent Opus `xhigh` reviewer. Retries with the same ID enter the batch once. Give the reviewer the frozen plans, Git and artifact identifiers, data and metric definitions, and the actual scores. Ask it to reconstruct the relevant data flow in the code and challenge the strongest claimed improvement. The reviewer examines records and code without editing or running new experiments. Send any requested reproductions to Sonnet `low`. A read-only assignment is an instruction. Subagents inherit the coordinator's tools and permissions unless restricted, so prefer a `.claude/agents/` reviewer definition with `model: opus`, `effort: xhigh` and a `tools` list limited to read tools such as `Read, Grep, Glob`, or use immutable snapshots. Bash can change files, so leave it out of a strictly read-only reviewer and supply the needed Git output or exported revisions in the handoff. [Create custom subagents](https://code.claude.com/docs/en/sub-agents)

Use this structure for the reviewer handoff.

```text
Independently audit these experiment IDs and the attached plans, commits, and artifacts.
Trace graph sources, split grouping and duplicates, preprocessing, caches,
checkpoint and threshold selection, code generation, and free decoding.
Look for target information that could disclose which links to emit.
Verify fairness of the paired comparisons and the metric and uncertainty calculations.
Distinguish validated improvements, development-only signals, invalid claims, and unknowns.
Return a verdict for each experiment with evidence references, blocking findings
and their remediation, plus up to three prioritized next experiments.
Use read-only inspection. Request reruns through the coordinator.
Do not modify, commit, or push.
```

Record the review and the coordinator's disposition. Resolve blocking findings through a Sonnet `low` handoff and have the reviewer inspect the resulting evidence before advancing. Record an explicit invalidation when the original claim cannot be salvaged. Preserve the earlier record and amend its interpretation with a new record. The reviewer runs again at each review gate as the campaign continues.

## 6. Write run artifacts to the external disk

Use **`/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`** as the run output root. Assign each experiment ID its own directory, with distinct attempt subdirectories for retries. Before running anything that produces artifacts, the worker verifies that `/Volumes/Causal Set Silo` is mounted at that exact path, that the resolved destination is on that volume, that its filesystem differs from the internal worktree's, and that available space covers the expected run. The same worker performs a small write and read-back probe using its actual permissions. A directory existing beneath `/Volumes` is insufficient evidence of a mount.

Point checkpoints, generated data, learning curves, per-graph and per-draw results, run logs, and run-owned caches and temporary files directly at the external run directory. Use explicit output and temporary paths for the experiment tools. Keep the existing software environment in place. Apply the same rule to the baseline, null results, reruns, and the fresh confirmation set. The repository holds source, configs, compact reports, and archive references.

The worker verifies the completed archive with file sizes and SHA-256 checksums in an artifact manifest. Return its path and digest, plus the small result summary. The coordinator records these in the ledger before publishing. Keep a disconnected, full, or unwritable archive pending and resume with the same experiment ID when access returns. Pause new artifact-producing work during that gap. Keep the internal worktree and system temporary directory out of the fallback path.

## 7. Publish and preserve branch history

The coordinator stages and commits each completed result with a compact report and the scoped code, configs, and manifests needed to reproduce it. Include the verified external archive path and manifest digest. Record null results and regressions with the same care as improvements. Mark records as pending independent review where the five-result gate has not yet occurred, then publish the review disposition as a follow-up commit. Audit staged paths and inspect result artifacts for credentials, private data, and unrelated changes before pushing.

Verify `git branch --show-current` and `git remote get-url --push origin` before publication. Publish only to `origin/autoencoder-audit-fixes`. If an upstream needs establishing, use `git push -u origin HEAD:refs/heads/autoencoder-audit-fixes`. Use a normal fast-forward push thereafter. Record the commit and confirmed push. For a rejected push, retain the scoped local commit, inspect the remote state or approval error, and retry only through the supported path. Preserve the remote's existing history. Treat an unresolved publication failure as a blocker to the next published experiment.
