# E0032 amendment: complete seed 17 in attempt-02

## What happened in attempt-01

Attempt-01 launched at HEAD `7a80453`, with plan SHA-256 `1d61fff6…c1ac` and runner SHA-256 `467fde3f07fbe893d78ce7d2a58296cab8141c4af539e2df9360b785e2c8e85a`. The launch script's 1,740 s kill timer stopped it at seed 17's epoch 1,420 of 1,440.

The host was heavily loaded. Its load average was about 12–30, and three unrelated Julia processes were each using about 88% of a CPU. Epochs took 0.5–0.7 s, against about 0.26 s in E0029.

Seed 7 is complete:
- its fit, identity checks and scoring all passed;
- the preflight and dual checks 1–3 passed;
- its outputs are in the attempt.

Seed 17 has no result. No manifest was written.

**Validity.** The cap governs resources, not evidence. Seed 7's outputs were produced under the registered plan and passed every check, so they remain valid evidence. The continuation below is decided by the cap failure alone. It would be the same whatever seed 7 showed.

## Procedure

Rerunning seed 7 would repeat completed inference. So attempt-02 completes only seed 17, and the analysis combines the two attempts.

1. **Seal attempt-01 as aborted.**
   - Write `artifact-manifest.json` in `E0032/attempt-01/` with ID E0032, attempt `attempt-01` and status `aborted-at-cap-seed-17`. Use a sealer variant that skips the elapsed-time assertion, and record that change in the manifest.
   - List every existing file, including seed 17's partial files, and read them all back.
   - Add nothing else to attempt-01.
2. **Attempt-02 fits and scores seed 17 only.**
   - Use the same runner logic, restricted to seed 17, in a new and unused `E0032/attempt-02/`.
   - Save the new runner as `run_experiment_attempt02.py`, the launch script as `run_attempt_02.sh`, and the seal script as `seal_02.py`, all in this folder. Make only the changes needed for this restriction and for loading seed 7's results.
   - Keep the attempt-01 sources byte-unchanged.
   - Rerun the preflight for seed 17, including the dual checks and the labelling check.
3. **Prove that attempt-02 continues attempt-01.**
   - Seed 17's batch trace equals E0029's.
   - The raw-state hashes at epochs 0 and 1 equal E0029's, and epoch 2 differs.
   - Every row of the partial `17/fit/ema_selected_internal/learning_curve.csv` from attempt-01 equals the corresponding row of attempt-02's curve.
   - The dual and split files equal attempt-01's: `dual_checks.json` minus its timing fields, and `split.json`.
4. **Load seed 7 from the sealed attempt-01.** Before loading anything, verify every file against its digest in the attempt-01 manifest. Load:
   - seed 7's per-graph rows;
   - the 99-threshold grids;
   - the selected checkpoints.

   Re-score seed 7's raw and EMA candidates at their locked thresholds without refitting, and require agreement with attempt-01's F1 to within 1e-6.
5. **Run E0032's full analysis.** This means the primary and secondary contrasts, the standard-rule verdict, the cross-fitted and leave-one-out estimates and the block medians. Run it on seed 7 from attempt-01 and seed 17 from attempt-02, and write it to attempt-02.
6. **Caps and seal.**
   - The cap for attempt-02 alone is 30 minutes and 500 MiB.
   - The kill timer stays at 1,740 s.
   - The sealer's own output goes to a file outside the manifested set.
   - Seal attempt-02 and read back every artifact.

Nothing else changes: the single change, the references, the selection rules, the contrasts and the counting policy are as registered.
