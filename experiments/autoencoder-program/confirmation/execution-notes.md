# C0001 execution notes

These notes record deviations from [freeze.md](freeze.md) and their handling. They were committed before any seed draw. freeze.md itself is unchanged since the freeze commit `c7e13a0`.

## State at handover (2026-12-03)

The Codex/GPT coordinator stopped after the freeze and before any draw. A Claude Code coordinator (Claude Opus 5.5, medium effort) took over at the user's instruction. Before writing these notes it verified the following.

- Branch `autoencoder-audit-fixes`, HEAD `3c7034a` level with `origin/autoencoder-audit-fixes`. `c7e13a0` is an ancestor of origin and `git diff c7e13a0 HEAD -- freeze.md` is empty.
- No confirmation runner or generator process was running. Running Julia processes were unrelated IJulia kernels, an editor language server and a REPL started on 2026-12-01.
- `/Volumes/Causal Set Silo` is mounted from `/dev/disk5s1` (APFS) with 178 GiB free.

## Deviations

1. **Worktree relocation.** The freeze's audit worktree `/private/tmp/quantumgrav-autoencoder-audit-fixes` no longer exists. The branch is checked out in the main checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav`. Every frozen path under the old worktree means the same relative path here. Frozen sources are identified by SHA-256, which the runner checks before inference. The committed `QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py` hashes to the frozen `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`. Commit `3c7034a` followed the freeze. It added the Claude Code instructions, committed this previously uncommitted decoder at its frozen digest, and added the draft runner. The historical helpers in the untracked `analysis/atom_tables/autoencoder/` are read in place and never staged.
2. **Evaluation worker.** At the user's instruction, the runner is completed and executed by fresh Claude Sonnet 5.5 subagents at low effort instead of the frozen GPT-6 Luna at high. Pre-draw and post-run audits use fresh read-only Claude Opus 5.5 subagents at xhigh. The protocol, policies, thresholds, generator, sample size, analysis and caps are unchanged.
3. **Pre-existing empty attempt directory.** `C0001/attempt-01/` already existed, created 2026-12-03 08:23, one minute after the freeze commit, most likely as the previous worker's write probe. `ls -A` showed it empty: no seed, graph or log was recorded. The run uses this directory as the frozen unused attempt and repeats the mount, device, capacity and write/fsync/read-back probe before any output.
4. **Pre-draw replay check.** Before the draw, a no-draw preflight verifies every frozen digest, strictly loads all four checkpoints and replays both locked policies on the 64 development graphs. Each seed must reproduce its recorded development F1 within 1e-6: B0000 `mlp_residual` from `baseline/results/summary.json`, and E0019 0.8562337 (seed 7) and 0.8488895 (seed 17). This tests the inference path only. It involves no fitting, threshold change or selection, and its scores are not confirmation evidence. A mismatch blocks the draw.
