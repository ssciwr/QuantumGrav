# C0002 execution notes

These notes record decisions and deviations made after the [freeze](freeze.md) (`c271029`). `freeze.md` itself is unchanged. The user gave the go-ahead for C0002 on 2026-12-18.

## Roles (recorded for the audit's N-items)

- **Coordinator.** Claude Opus 5.5, in a live session.
- **Runner completion, preflight-01 and smoke-01.** A fresh Claude Sonnet 5.5 subagent at `low` effort, following `CYCLE.md`. The user has not yet said whether `AGENTS.md` (`high`) governs instead.
- **Pre-draw audit.** A fresh read-only Claude Opus 5.5 subagent at `xhigh`.
- **Fixes for the audit's blocking findings.** A fresh Claude Sonnet 5.5 subagent at `low`.

## Pre-draw audit 1: NOT CLEARED

The audit is `C0002/pre-draw-audit/audit.md` in the archive. It reproduced the development replay independently, found the freeze, the scientific path and the leakage controls sound, and raised three blocking findings in failure, resume and redraw handling:
- **B1:** a failure seal took the final seal name;
- **B2:** `--execute` was not bound to a preflight of the same code;
- **B3:** a silent redraw was possible if `seed.json` was lost.

The coordinator confirmed B1 in the code. Fixes go to a worker, then preflight-02, smoke-02 (base seed 300100) and a fresh re-audit. No seed in the confirmation range has been drawn.

## Ratified deviations

1. **Shuffled-control threshold.** The freeze says only "large and positive". The coordinator ratifies matched minus shuffled ≥ 0.3 as a reported flag, not a stop; smoke-01 gave +0.83.
2. **Julia.** The run uses Julia 1.13.2, the host's version and the one E0079 used, pinned in `gen.sh`. E0039 used 1.13.4 on arm64.
3. **CausalSets.jl export.** It is a `git archive` export of `67c21ae` (tree `803a3824`), identical to E0079's extracted tree. The clone stays on `main`.
4. **Overlap against pilot test duals.** This is checked as "new graph's dual equals a pilot ordered fingerprint". Because the dual of a dual is the original graph, the check is complete, and it reads no test payload.
5. **Teacher-forced NLL** is not computed. The freeze makes it optional.
6. **Scoring is sequential,** so the parallel memory figure is a projection (10 × whole-process peak of about 0.55 GiB).
7. **Smoke seeds** 300,001–300,008 (smoke-01) and 300,101–300,108 (smoke-02) are non-evidential and never reused. Scratch resume tests use 300,200–300,299, also outside every reserved range.

## Pre-draw audit 2: CLEARED FOR DRAW

`C0002/pre-draw-audit-2/audit.md` verified the fixes for B1–B3, including negative tests for B2, and found no regression. Its findings R1–R13 are non-blocking. The coordinator ran §8's read-only pre-launch checklist and every item matched. It then launched `--execute --go-ahead --preflight-label preflight-02` once, at 12:19Z. The run sealed complete on the first launch, so the operating rules for a stop were not needed. Base seed 236,036,634 was read from `seed.json` into the coordinator's transcript, per R7. The result is in [result.md](result.md).
