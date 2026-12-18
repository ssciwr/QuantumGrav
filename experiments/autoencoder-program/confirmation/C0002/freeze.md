# C0002 frozen fresh confirmation

## Status

On 2026-12-18 the user answered the batch-16 review's stop question with "Stop, freeze C0002". Development experimentation has stopped at E0080 (count 7; nothing promoted since E0073). This file freezes C0002. The freeze commit is the first commit adding it. **C0002 has not been drawn or run.** Running it needs the user's go-ahead. Between the freeze and the draw, the only permitted work is completing the draft runner and auditing it (below). No seed in the confirmation range has been drawn and no confirmation graph exists. C0001 ([freeze.md](../freeze.md), [withdrawn.md](../withdrawn.md)) stays withdrawn and unexecuted.

C0002 is scored once. It is never used for selection. **No C0002 outcome can replace E0073 EMA as the final candidate.** It is published whatever its direction.

## Frozen policies

Archive root: `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Verify every manifest and checkpoint digest before loading. Each policy uses seeds 7 and 17 at its locked development checkpoint and cutoff. Build each model with its own sealed runner's model construction and free greedy rollout, identified by the source digests in its manifest (B0000: `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`).

| Role | Policy | Manifest SHA-256 | Seed 7: checkpoint, look, cutoff, development F1 | Seed 17: checkpoint, look, cutoff, development F1 | Development mean |
| --- | --- | --- | --- | --- | ---: |
| **Final candidate** | E0073 EMA (`E0073/attempt-02/{seed}/fit/segment_best_ema.pt`) | `f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7` | `49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323`, 4,312, 0.62, 0.9615831710398197 | `1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7`, 4,288, 0.60, 0.9624798679724336 | 0.9620315 |
| **Initial reference** | B0000 nonlinear (`B0000/attempt-01/results/{seed}/mlp_residual/checkpoint.pt`) | `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036` | `a237244e34761f6c4e958fed4818fc3ec6c5f6ac0b3c48d0b6de28cb76451fc5`, —, 0.44 | `336a1dd6007301beb612d12d618b995cac7a54303087695db59de0d05213a546`, —, 0.50 | 0.7568212 |
| Comparator (descriptive) | E0066 EMA, previous incumbent (`E0066/attempt-01/{seed}/ema/checkpoint.pt`) | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed`, 2,817, 0.61, 0.9557088660076261 | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe`, 2,837, 0.59, 0.9574747271835804 | 0.9565918 |
| Comparator (descriptive) | E0058 EMA (`E0058/attempt-01/{seed}/ema/checkpoint.pt`) | `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94` | `512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b`, 1,439, 0.52, 0.9501421209424734 | `2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0`, 1,376, 0.58, 0.9505489272996783 | 0.9503455 |
| Comparator (descriptive) | E0080 EMA, closing state of the incumbent lineage (`E0080/attempt-01/{seed}/fit/segment_best_ema.pt`) | `5a28996fd95d6884fbfa7bed86ae61bf91f743b09f796f2f3cf585411098687b` | `62af53ad7f2fa9615b64cb088a841cc90a0135030384237a35d223bc895bd72d`, 6,929, 0.59, 0.9635673025622964 | `f207f5ca4d320e001ff331895c46a294f1d659193616990475d5bb72c230a562`, 7,156, 0.47, 0.9636045414954424 | 0.9635859 |

The coordinator re-hashed every manifest and checkpoint above at the freeze. Comparators are the batch-16 review's recommended set (E0066, E0058 and E0080). The optional E0071 EMA and E0055 EMA are not included.

All policies: complete observed cover only in the encoder, the 64 × 16 float32 code, known N, fixed weights, newest-first free greedy rollout with strict probability > cutoff, generated history only. No fitting, weight change, cutoff calibration, policy selection or true prefixes during free decoding. Teacher-forced link NLL may be reported separately and never enters the free rollout.

## Host and environment

Intel i7-8700B Mac (64 GB RAM), `QuantumGravPy/.venv-intel/bin/python -B` (CPU torch 2.2.2, numpy < 2), deterministic, one torch thread, following `QuantumGravPy/use_on_this_machine.md`. Historical helpers come from `H0001/attempt-02/historical-shim/` because `analysis/` is absent on this host. H0001 found every locked-cutoff score host-independent, but some off-cutoff cells differ across hosts; C0002 scores only at locked cutoffs.

## Frozen generator and sample

- **Generator.** It is the recipe that generated A0001 and train-extra-01 to -05: `experiments/E0039/generate.jl` (SHA-256 `d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3`) with the user's CausalSets.jl `sparse_links_causets` commit `67c21ae2f462326e6a27aa8470f06c466da59cbe`. Set it up as E0079 did on this host:
  - export the commit with `git archive` from the local clone `/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/CausalSets.jl`. The clone stays on `main`: no branch switch and no worktree;
  - use the host's Julia (record its version) with `--startup-file=no`;
  - put the environment and `TMPDIR` under `~/.cache/quantumgrav-c0002-julia/`.

  This replaces C0001's CausalSetZoology pilot generator, which is not set up on this host. The KS gate below checks that the distribution matches the pilot.
- **Draw.** Exactly 256 graphs of 64 atoms, 1+1D Minkowski causal diamond. After the runner audit and the user's go-ahead, verify the freeze commit and draw one base seed with `secrets.randbelow(1999000001) + 1000000`. Archive the seed before generating. Sample k uses `Xoshiro(base + k)`, k = 1…256. These seeds are disjoint by construction from the pilot (64,001–64,512), train-extra-01 to -05 (100,001–124,192) and A0001 (200,001–200,256).
- **Data checks.** Stop and report on any failure. Never redraw silently; a redraw needs the user.
  1. Thread invariance on the first 64 samples.
  2. Validity: 256 graphs of 64 atoms with valid ordered covers.
  3. Overlap, by ordered-cover fingerprint and by dual fingerprint:
     - against all 512 pilot graphs, using the fingerprints recorded in the split file. Read no test payload, code or metric;
     - against train-extra-01 to -05 (data manifests `b4598dd4…`, `4a63f7e4…`, `0c1b6da9…`, `fcd3e730…`, `8bc58cec…`);
     - against the 256 A0001 graphs (`data/audit-01/`, manifest `b8b332b52691b8a3da2e0a5c2134a8dd3269f1a1e1efa00e091556504ff882b7`).

     Report duplicates and self-duals inside the cohort.
  4. KS tests against the 384 pilot training graphs on link count, maximum in-degree, maximum out-degree and longest chain. Stop if any p < 0.001.
- **Output.** Write only `data/confirmation-02/`, sealed separately and read back.

## Ordered execution

1. **Complete the runner (no draw).** A fresh worker re-targets the unreviewed draft `confirmation/run_confirmation.py` (`2d98a5c6fd639901f20a5ee42fc17e619fd96f00c0b553b24947faa663f80723`) to this freeze. The result is `confirmation/C0002/run_confirmation.py` plus its generator script. All new source goes under `confirmation/C0002/`. It must close the gaps listed for C0001 and include:
   - a `--preflight` mode that draws nothing;
   - the memory safeguard (projected parallel peak ≤ 48 GiB; terminate and seal above 56 GiB).
2. **Pre-draw replay gate (no draw).** For each of the 10 policy-seed pairs, replay free F1 on the 64 development graphs at the locked cutoff. Per graph, the result must equal the archived values within 1e-6:
   - E0073: its attempt-02 grids;
   - E0066: H0001's host grids;
   - E0080: its own sealed grids;
   - E0058 and B0000: their archived per-graph rows.

   A mismatch blocks the draw and goes to the user. These replays are inference checks, not evidence.
3. **Pre-draw audit.** A fresh read-only reviewer audits the completed runner, the preflight output and this freeze before any draw. Its findings are fixed and re-audited before the draw.
4. **Draw, check and seal the cohort** (above), only after the user's go-ahead.
5. **Score once.** Each policy and seed runs free greedy rollout on the 256 graphs at its locked cutoff. Archive per-graph rows (seed, graph index, generator seed, F1, precision, recall, exact ordered match, cover validity, predicted and true link counts) and the generated cover tensors, then rescore independently from them. Control: E0073 EMA with codes cyclically shuffled by one graph; matched minus shuffled must be large and positive.
6. **Analyse.** Average the two seeds within each graph, then bootstrap the 256 graphs with `default_rng(20261202)`, 10,000 paired resamples, `integers(0, 256, 256)`, 95% percentile interval.
   - **Primary: E0073 EMA − B0000**, mean per-graph free ordered cover-link F1. Report seed deltas and whether the lower endpoint exceeds zero.
   - **Descriptive:**
     - every policy's absolute level on the cohort beside its development mean;
     - E0073 − E0066, testing E0073's narrow promotion (development +0.005440; conditional estimate +0.0040);
     - E0066 − E0058, testing E0066's promotion (development +0.006246);
     - E0080 − E0073, testing whether the lineage's sub-margin continuation gains (development +0.001554) survive on fresh graphs;
     - validity and exact matches, error counts and runtime.
7. **Seal and report.** Seal `C0002/attempt-01/` with `artifact-manifest.json`, including the freeze commit and launch commit, and read it back. Then the coordinator publishes `confirmation/C0002/result.md` and the closing report, and the loop stops.

## Rules and caps

- Worker roles: a fresh coding and evaluation subagent runs steps 1–2 and 4–7. A fresh read-only reviewer runs step 3. The model and effort follow the user's answer to the batch-16 review's item 5 (open at the freeze); until then they follow `CYCLE.md`: Sonnet at `low`, Opus at `xhigh`. Record what ran.
- Before any output, verify the mount, the distinct device, capacity (≥ 1 GiB) and a write, fsync and read-back probe in `C0002/attempt-01/`.
- No state-changing git commands by workers. Never stage, move or delete `analysis/`. Never delete under the attempt directory. Preserve failed launches.
- Caps: 2 hours of execution after the draw and 1 GiB of outputs, with no extra draws or evaluations. If interrupted, resume from the recorded seed and the same verified cohort. Ask before replacing a draw or rerunning a completed inference.
