# Minkowski 64-atom decoder memorization

This experiment fits the width-16 step-context MLP decoder from the
[cover-link ablation](../minkowski64-link-ablation/README.md) directly on
eight graphs. Both fitting and evaluation use the same eight graphs from the
original pilot training split. The encoder is bypassed entirely.

The runner replays the original split with the ablation's manifest checks.
It samples without replacement from the largest stratum by minimal-atom
count, using seed 137. The selected graphs have five minimal atoms each.
The graph manifests record full sample IDs, link counts and SHA-256 digests
of the ordered dense cover matrices as unsigned bytes, along with the latent
donor and rollout seed for each graph.

For each training seed, both arms start with identical decoder weights and
use Adam at 0.003 with default betas, epsilon and zero weight decay. The
individual arm learns eight independent 16-dimensional latents whose initial
coordinates are drawn from a zero-mean normal with standard deviation 0.1.
The shared arm learns one latent initialized from the first graph's draw.
Each arm runs 1,000 full-batch updates on mean exact cover-link NLL from
`decoder.score`. The library's cover constraint remains active during
scoring and generation.

Evaluation uses the final weights and compares the matched latent, a fixed
derangement with seed 139, and the separately fitted shared decoder and
latent. Each condition starts from the same per-graph RNG seed and samples
32 graphs at the supplied atom count. F1 compares cover links in the
original topological indexing. Each graph contributes the mean of its 32
rollouts, and each graph has equal weight in the reported means.
Teacher-forced NLL is the sum of eligible link decision losses per graph,
in nats.

## Reproduce

From the audit worktree root, use the QuantumGravPy Python environment and
the original pilot store and split manifest. Each command needs a fresh
seed directory under its output path.

```bash
export PYTHONPATH="$PWD/QuantumGravPy/src"
for seed in 7 17; do
  python experiments/minkowski64-decoder-memorization/run.py "$seed" --output /tmp/decoder-memorization-replay || exit
done
```

The [results](results.md) summarize both seeds and report each graph's scores.
The run directories for [seed 7](runs/7/) and [seed 17](runs/17/) contain
the graph IDs, learning curves from updates 0 through 1,000, decoder state
dicts, latent tensors and metrics. The individual latent tensor follows the
graph manifest's order. Each metrics file also records every rollout F1.
