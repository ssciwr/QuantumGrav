# Candidate birth position in the eight-graph decoder memorization test

The parent scoring head receives the normalized zero-based birth index of
each candidate when `parent_birth_position` is enabled. Both heads receive
the normalized child step. The first layer has 33 inputs with birth position
disabled and 34 with it enabled.

The comparison reuses the [original experiment](../minkowski64-decoder-memorization/README.md).
The runner checks that the eight sample IDs, ordered cover hashes, latent
donors and rollout seeds match the saved manifests before training. Each
condition uses seeds 7 and 17, 1,000 full-batch Adam updates at a learning rate
of 0.003, and 32 free rollouts per graph and latent condition. The shared arm
starts with the first individual latent draw and optimizes a single latent
across the eight graphs.

For each seed, all four arms start with the same decoder weights on
common inputs. The enabled arm adds a zero column to the first layer's
weights. The runner compares initial teacher-forced candidate logits on the
original graph prefixes for both latent initializations. It also checks
that the initial individual decoders produce identical free covers for the
first rollout on each graph.

Teacher-forced link NLL sums over eligible decisions per graph, in nats.
Free F1 compares sampled and target cover links in the original topological
ordering. Each graph contributes the mean F1 of its 32 rollouts. An exact
match requires equality of the ordered cover matrices.

## Reproduce

From the audit worktree, use the QuantumGravPy Python environment and the
original pilot store and experiment manifests. Use a fresh output directory.

```bash
export PYTHONPATH="$PWD/QuantumGravPy/src"
for seed in 7 17; do
  for position in disabled enabled; do
    python experiments/minkowski64-decoder-birth-position/run.py "$seed" "$position" --output /tmp/decoder-birth-replay || exit
  done
done
```

Each `runs/<seed>/<position>/` contains the decoder config and run settings,
the graph manifest, aggregate and per-graph metrics, and the individual and
shared checkpoints. Each checkpoint consists of a decoder state dict and its
latent tensor. The individual latent rows follow the graph manifest order.
The learning curves record NLL at every update. The commit in the run
metadata identifies the base commit. The runs also used the local decoder
change in the audit worktree.

The [results](results.md) report both seeds and link to the per-graph metrics.
