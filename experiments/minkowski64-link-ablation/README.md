# Minkowski 64-atom cover-link ablation

[Results](results.md) include all four variant means and all 12 seed-level comparisons.

This comparison reuses the 512 1+1D Minkowski diamond sprinklings in
[the original pilot](../minkowski64-pilot/README.md). The runner opens the
original Zarr store read-only and replays its exact 384/64/64 split. Replay
checks the saved graph and encoder-input hashes before the runner attaches
any derived features. Sample order within each fold follows the saved
manifest.

The experiment crosses constant-one input with four raw cover-link features
(in-degree, out-degree, longest past link path and longest future link path)
and crosses the linear parent scorer with a width-16 Tanh hidden layer and
decoder step context. The depth features count edges and use
`ordered_link_depths`. Each encoder uses mean aggregation and mean graph
pooling. The encoder output, deterministic latent and GRU state all have width
16. Encoder connectivity and decoder targets both use directed cover links.
The existing decoder enforces transitive reduction during scoring and
generation. The step-context MLP is evaluated as one decoder change.

Each arm trains on one CPU thread for 12 epochs, with training seeds 7, 17
and 29, batch size 16, shuffled training batches, and Adam with learning rate
0.035 and weight decay 0.0001. Checkpoint selection minimizes the mean
teacher-forced link NLL per validation graph, with the earlier epoch winning
ties.

Free reconstruction samples three covers per graph at the supplied atom
count and compares generated indices with time-ordered target indices. The
primary outcome is cover-link F1 averaged over rollouts. The metric files
also include pooled cover F1. The density baseline fits a constant
acceptance probability on training covers and samples with the same
transitive-reduction constraint. A fixed derangement within each
minimal-atom-count stratum assigns a different graph's latent to each target
with a partner. The same donor mapping and per-target rollout seeds are used
across runs. Each reconstruction arm starts with the same RNG state on a
given target. The test graph with only one minimal atom has no partner, so
the paired comparison covers 63 of 64 graphs. Positive shuffled minus
matched NLL means the correct latent scores better under teacher forcing.

Run from the audit worktree root with the Python dependencies for
QuantumGravPy. The pilot split manifest names its Zarr store by absolute
path. The commands below assume a fresh output directory for each variant
and seed.

```bash
experiment=experiments/minkowski64-link-ablation
export PYTHONPATH="$PWD/QuantumGravPy/src"
for seed in 7 17 29; do
  for variant in constant-linear cover-linear constant-step-mlp cover-step-mlp; do
    python "$experiment/run.py" "$variant" "$seed" || exit
  done
done
```

[Config](config.yaml) defines the four arms. Each `runs/<variant>/<seed>/`
directory contains `metrics.json`, with the resolved config and selected
checkpoint paths, plus per-graph NLLs, latent donors, and cover F1 scores.
