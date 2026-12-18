# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** STOPPED. The program is closed. The user stopped it on 2026-12-18 ("Stop, freeze C0002") and gave the go-ahead for C0002, which ran the same day.
- **lock:** free
- **final candidate:** E0073 EMA. Development F1 0.9620315 (seed 7 look 4312 cutoff 0.62 `49ad3382…`, seed 17 look 4288 cutoff 0.60 `1ff96745…`).
- **C0002:** complete; see [confirmation/C0002/result.md](confirmation/C0002/result.md).
  - E0073 EMA scored 0.961861 [0.959561, 0.964093] on 256 fresh graphs.
  - The primary, E0073 − B0000, is +0.213792 [0.209586, 0.217975].
  - Base seed 236,036,634 is spent. Seal `C0002/attempt-01/artifact-manifest.json` `8627b2c5…`.
  - Never redraw or rescore C0002.
- **count:** 7 (E0074–E0080) at the stop. All batches are reviewed through batch 16.
- **in_flight:** none.
- **next_action:** none. Any new work, such as the deferred latent-bottleneck track or a new campaign, needs a new instruction from the user and a new registration. It must not reuse C0002 for selection.
- **open items for the user (not blocking):**
  - Which role file governs model effort: `AGENTS.md` (`high`) or `CYCLE.md` / `AGENTS_claude.md` (Sonnet `low`, Opus `xhigh`). C0002's workers ran at `low` and its auditors at `xhigh`.
- **notes:**
  - The scheduled task (every 3 hours) is unchanged and exits on STOPPED. Only the user changes or removes it.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
