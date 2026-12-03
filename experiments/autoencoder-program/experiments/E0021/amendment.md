# E0021 execution amendment

This amendment changes only how [plan.md](plan.md) is executed. The science, references, digests, budgets, selection rules, qualifying rule and caps are unchanged. plan.md is not edited.

- **Worker.** Claude Sonnet 5.5 at low effort, spawned fresh by the Claude Opus 5.5 coordinator, replaces GPT-6 Luna at high reasoning. It reads [AGENTS_claude.md](../../../../AGENTS_claude.md) and [guidelines_claude.md](../../../../guidelines_claude.md) in place of AGENTS.md and guidelines.md.
- **Checkout.** The worker runs in the main checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The audit worktree `/private/tmp/quantumgrav-autoencoder-audit-fixes` no longer exists. Every "audit" path in plan.md means the same relative path in this checkout, identified by the same SHA-256. It reads the untracked historical helpers in `analysis/atom_tables/autoencoder/` in place and never stages, moves or deletes them.
- **Launch revision.** The launch HEAD is the first commit adding this amendment, which follows the plan commit `3c7034a` and the C0001 withdrawal. The worker records both the plan and amendment SHA-256 in the attempt.
- **Context.** E0021 follows the user's resumption of the loop after E0020. See [the ledger](../../README.md) and [the C0001 withdrawal](../../confirmation/withdrawn.md).
