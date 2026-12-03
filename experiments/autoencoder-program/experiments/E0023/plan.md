# E0023 weight averaging over the E0022 continuation

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0023/`. The coordinator owns Git and the ledger.

## Question and the single change

Standard continuation has plateaued. E0022's block added only +0.0003354 [−0.0017544, 0.0024133] over its E0021 start, and its selected epochs moved between nearby states. Can an exponential moving average of the weights over the same optimizer trajectory lift E0019's margin above 0.005?

**Candidate.** Rerun E0022's fit exactly: same E0021 candidate start, seeds, data order, Adam 0.001, clip 10, batch 32, 60 epochs and loss. Additionally keep an EMA copy of every trainable parameter.

- Use decay 0.99, an effective horizon of about 100 updates, initialized to the start state.
- After each optimizer step, update `ema ← 0.99·ema + 0.01·param`.
- Copy frozen parameters and buffers unchanged.
- The EMA never feeds the optimizer or gradients. The raw trajectory must stay bit-identical to E0022.
- At epoch 0 and after each epoch, evaluate the original eligible development NLL on the **EMA weights**. Select the earliest minimum, including epoch 0, where the EMA equals the start state.
- Calibrate the threshold of the selected EMA state on the grid 0.01–0.99 in steps of 0.01. Keep the highest development mean F1, breaking ties to the lowest threshold.

Make no other change. The EMA epoch-end evaluation replaces the raw-weight validation only for this arm's selection.

**Equal-budget control.** Use E0022's archived standard candidate, the identical trajectory without averaging. Do not refit it. Strictly verify the raw trajectory by checking both of the following:

1. The per-update trace of this fit equals E0022's `actual_update_trace.json` exactly: losses, gradient norms and order.
2. The raw state at E0022's selected epoch, saved in memory or to the attempt at that epoch, equals E0022's selected checkpoint tensors exactly.

If either check fails, stop before scoring and report.

**Comparisons.**

- **Primary:** EMA candidate − E0019, for promotion under the standard rule.
- **Secondary:** EMA candidate − E0022 candidate (equal budget), and E0022 candidate − E0019 (replay of +0.0049031).
- Matched − shuffled for the EMA candidate.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

- **E0021 start:**
  - `E0021/attempt-01/artifact-manifest.json` `ada393e381fd2f8ed6093b4e703b85c473ab70f9efec9bbeff16a983c5e08b8d`.
  - `7/candidate/checkpoint.pt` `f625d25ddcbd167bbdc273f080b3a195543a3efe472f6116a29fa36047f12984` (epoch 48).
  - `17/candidate/checkpoint.pt` `4c4bf63f2720006d9fb07df56f4626a3c4c8c6b8d90ef45b60e0e048c2452d80` (epoch 59).
- **E0022 control:**
  - `E0022/attempt-01/artifact-manifest.json` `bb6549954342852d3654e052ebd4924df6c1efb4b21ccb445e36c536cdf3796a`.
  - `7/candidate/checkpoint.pt` `11c082da5ac13c26ad0cf674477ee79840f6e4812a1ab5dbd97eed796caaaf60`, epoch 37, locked 0.53 / 0.8621796360239387. Trace `2828c580b9d6786a40ce3f14875cdade04159d469ba87b099fe1cc4887abe8d6`.
  - `17/candidate/checkpoint.pt` `c21792488fdf661080777c6feee0b552506ab786f01b002b15fed424c859e0a0`, epoch 56, locked 0.54 / 0.8527497230097651. Trace `5c169e06212ddb2e19dbe14948646ab2af6d4e20562b1c7ec59d2e6b8fd7c8e6`.
- **E0019 incumbent:**
  - `E0019/attempt-01/artifact-manifest.json` `0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4`.
  - `7/candidate/checkpoint.pt` `a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c`, locked 0.60 / 0.8562337234616280.
  - `17/candidate/checkpoint.pt` `50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a`, locked 0.57 / 0.8488894598558545.
- **Frozen sources:**
  - E0019/run_experiment.py `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`, imported unchanged.
  - Decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`, with B0000 `results/<seed>/decoder.yaml`.
  - B0000 `artifact-manifest.json` `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`, and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
  - Split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` and the identical ordered cohort.
- **Data access:** read only the allowlisted original 384 training and 64 development payloads. Never touch the pilot test fold or any confirmation data.

## Ordered execution

1. **Archive setup.** Start from a copy of E0022's `run_experiment.py`, `run_attempt.sh` and `seal.py` (`58a55415…44aa`, `e6fcea4e…a04e`, `ee9e7d2a…6bdd`).
   - Probe the mount, device, capacity and write/fsync/read-back in the unused `E0023/attempt-01/`. Send all outputs, scratch, temporary files and caches there, with `python -B`.
   - Archive the launch bytes, commands, environment and the plan hash.
2. **Preflight, then proceed autonomously on success.**
   - Replay E0019 and E0022 at their locked thresholds to 1e-6.
   - Run the epoch-zero diagnostic on the EMA evaluation path: the EMA model at epoch 0 equals the start state exactly, and its callback NLL vector matches the original per-graph vector and saved scalar (rtol 1.3e-6, atol 1e-5).
   - Run the encoder perturbation and restore.
3. **Fit.** Run one 60-epoch fit per seed with deterministic CPU and one thread.
   - Before scoring, save the raw per-update trace, the EMA validation curve, fit time and the selected EMA checkpoint.
   - Verify the raw-trajectory identity checks above.
   - Repeat the vector and scalar diagnostic on the selected EMA state.
4. **Score.** Follow E0022's scoring protocol: matched and donor `(i−1) mod 64` covers, per-graph F1, precision, recall, exact match, validity, teacher-forced NLL and timing.
   - Check strict reload, 64×16 float32 codes, sequential likelihood, target-substitution invariance and ordered validity.
   - Report the contrasts above with per-graph seed averaging and a 10,000-resample bootstrap at seed 20261202 over the 64 graphs.
   - The standard qualifying rule applies: at least +0.005 over E0019, both seeds favoring the candidate, a lower endpoint above zero and every check passing.
5. **Caps and seal.** Stay within 30 minutes and 500 MiB, with no other fits or searches.
   - Seal `artifact-manifest.json` with ID E0023 and read back every artifact.
   - Report everything that E0022 reported, plus the raw-trajectory identity results and the EMA selected epochs.
   - Stop on failure with the evidence saved. Ask the coordinator before any replacement fit.
   - Do not stage, commit, push or edit the ledger.
