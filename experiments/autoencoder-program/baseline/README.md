# B0000 development baseline

The four fits reproduced the predeclared epoch, threshold, and free ordered cover-link F1 selections. The scorer refits and threshold sweeps used the original 384 training graphs and 64 development graphs. The reader retained their saved ordering. B0000 establishes the local nonlinear reference and is outside the experiment count.

| Seed | Scorer | Epoch | Threshold | Free F1 | Precision | Recall | Mean summed link NLL | Fit seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | Dot product | 106 | 0.39 | 0.7095332080 | 0.718321 | 0.703099 | 193.42682 | 1.69 |
| 7 | Nonlinear | 120 | 0.44 | 0.7600283753 | 0.766320 | 0.755080 | 162.56497 | 10.66 |
| 17 | Dot product | 97 | 0.46 | 0.6880024988 | 0.712184 | 0.667817 | 202.70464 | 1.55 |
| 17 | Nonlinear | 118 | 0.50 | 0.7536140904 | 0.781488 | 0.729263 | 163.44191 | 10.81 |

Every selected matched-code and shuffled-code rollout produced a valid ordered cover. Each condition had zero exact ordered matches. Each matched rollout batch of 64 graphs took approximately 0.030 s. The four fits, checks, and threshold sweeps took 39.18 s after cohort preparation.

The nonlinear mean F1 over the two seeds was 0.7568212. The dot-product mean was 0.6987679. The paired nonlinear gain was 0.0580534 (95% percentile bootstrap interval [0.0528397, 0.0634930]). The seed gains were 0.0504952 and 0.0656116. Rolling the donor codes by one position gave shuffled F1 of 0.1335883 and 0.1260120 at the nonlinear matched thresholds. The paired matched-minus-shuffled gain was 0.6270211 (95% interval [0.6162044, 0.6376609]), with seed gains of 0.6264401 and 0.6276021. Both intervals average paired differences across seeds within each graph before resampling the 64 independent sprinkling seed groups. The bootstrap used 10,000 resamples and seed 20261202. These are development results.

## Verification

The historical fitting and threshold-selection functions are imported without running their CLIs. The restricted reader uses positioned reads on the generator's binary edge stream. It reads excluded records' length headers to advance to the next record, and reads only the allowlisted edge payloads. The audit script traces and checks every read. All 448 decoded covers match the original ordered fingerprints, have distinct source seeds and fingerprints, and pass the ordered transitive reduction check. The isomorphism scope is exact ordered covers. The binary's full SHA256 comes from the generator provenance, and the per-graph payload SHA256 values are calculated directly. The generator provenance records Julia 1.13.4, CausalSets 1.0.1 and CausalSetZoology 0.1.0.

Both arms start with equal residual scores on train and development, and the regenerated TRAIN codes equal the archived tensors exactly. The historical fitter seeds each arm's minibatch generator identically within its pair. The scorer tests compare the cached likelihood to the original batched likelihood, with a maximum per-graph difference of zero for each selected fit, and compare the first three development graphs to the decoder's original score function using the historical tolerance. Each arm preserves the frozen parameters, and its regenerated development codes equal the original development codes. Substituting different scoring targets changes F1 and leaves generated covers identical.

The existing decoder patch supplies parent birth position to the parent-logit MLP. The historical initialization pads the old parent-logit input weights to accept that extra coordinate. The checkpoint uses the 34-feature parent-logit input. Original likelihood verification uses the patched decoder's score method. The fast likelihood and greedy rollout use the historical helper functions, which construct the corresponding child and parent position coordinates and use the patched decoder's frozen layers. The newest-first free rollout receives the model, scores derived from the float32 64 × 16 code, and the scalar threshold. Its state updates use generated parents.

## Verified archive

The baseline completed before the external storage rule took effect. The worker copied 24 files to the external volume and verified their sizes and SHA-256 digests by reading them back. The archive includes the four frozen checkpoints, ordered cohort and source fingerprints, per-graph results, settings, learning curves, threshold sweeps, the environment manifest and a backup of the historical inputs. The attempt directory is `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/B0000/attempt-01/`. Its `artifact-manifest.json` has SHA-256 `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`.

The nonlinear checkpoint SHA-256 values are `a237244e34761f6c4e958fed4818fc3ec6c5f6ac0b3c48d0b6de28cb76451fc5` for seed 7 and `336a1dd6007301beb612d12d618b995cac7a54303087695db59de0d05213a546` for seed 17. Each lives at `results/<seed>/mlp_residual/checkpoint.pt` within the archive. The backup `b0000-local.tar.gz` has SHA-256 `d290e8cf1de25597e0d06bbe025416693c7f0cf7a3e78c63b7bb36c906ed058e` and contains the historical Python and checkpoint inputs and the patched decoder. The original pilot binary and metadata remain inputs at `experiments/minkowski64-pilot/` in the audit checkout.

## Verify or reproduce

Run from the audit worktree with the main checkout's Python environment. The first command verifies the saved selections and checkpoint digests without reopening the pilot. For a reproduction, check the exact mount, external filesystem, capacity and write access before creating a new external attempt. Use the original local historical inputs or extract the verified backup to the new external attempt and pass its `historical/` directory as `--main-checkout`. The decoder source must match the recorded digest in the results manifest.

```bash
baseline_dir=experiments/autoencoder-program/baseline
main_checkout='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive_root='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
"$main_checkout/.venv/bin/python" -B "$baseline_dir/verify.py" \
  --results "$archive_root/B0000/attempt-01/results" --artifacts-only

replay_dir="$archive_root/B0000/attempt-02"
mkdir "$replay_dir"
mkdir "$replay_dir/tmp"
TMPDIR="$replay_dir/tmp" PYTHONPATH="$PWD/QuantumGravPy/src" \
  "$main_checkout/.venv/bin/python" -B "$baseline_dir/run.py" \
  --main-checkout "$main_checkout" --output "$replay_dir/results"
```
