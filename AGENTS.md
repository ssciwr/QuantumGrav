# QuantumGrav autoencoder research

These instructions govern the continuous autoencoder program on `autoencoder-audit-fixes`. Open [guidelines.md](guidelines.md) for the experiment, review, and publication procedure.

## Roles

- The coordinator uses GPT-6.2 Sol with `high` or Claude Opus 5.5 (`claude-opus-5-5`) with `high`. It plans, specifies one bounded experiment at a time, interprets returned evidence, keeps the research ledger, and commits and pushes results. Delegate implementation, tests, training, reruns, and evaluation.
- The coding and evaluation agent uses GPT-6 Luna (`gpt-6-luna`) with `high` or Claude Sonnet 5.5 (`claude-sonnet-5-5`) with `high`. It implements and runs the assigned experiment, verifies its outputs, and reports files, commands, results, and failures. The coordinator handles Git publication.
- The independent adversarial reviewer uses GPT-6.2 Sol with `xhigh` or Claude Opus 5.5 (`claude-opus-5-5`) with `xhigh`. After each five completed experiment records, it audits the batch for leakage, unfair comparisons, and unsupported conclusions, then proposes follow-ups. Its assignment is read-only. Send any requested reruns or fixes to a coding and evaluation agent.
- Under Codex, use the GPT models; under Claude Code, use the Claude models, spawned via the Agent tool with explicit `model` and `effort`. Record which family ran each role.
- Only one worker may write experiment files at a time. Specify model and effort when spawning. After dispatch, use the runtime's agent wait mechanism until a report or genuine blocker arrives. Handle routine decisions without asking the user.

## Evidence and publication

- Reconstruct directed cover links. Use free ordered cover-link F1 for the primary comparison. Keep teacher forcing and true-prefix diagnostics out of the free rollout.
- Fit on training data and use development data for iteration. The pilot's previously reported test scores are historical. Run fresh independent confirmation only after freezing the final candidates and protocol.
- Record every completed result, including regressions and null results. Reject leakage or irreproducible measurements as evidence for promotion. Apply the review gate before beginning the next group of experiments.
- Write generated run artifacts directly to `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify the mount and worker write access before starting. Pause if the archive is unavailable. Keep Git records compact.
- The coordinator publishes each result to `origin/autoencoder-audit-fixes` using ordinary fast-forward pushes. Stage only named program files. Preserve existing work and branch history.
- Stop new experiments on the user's instruction or after 15 consecutive valid experiments without a qualifying improvement. The ledger defines the current state across sessions.
