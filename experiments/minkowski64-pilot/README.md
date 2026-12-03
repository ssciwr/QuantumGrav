# Minkowski 64-atom autoencoder pilot

The experiment generates 512 independent, fixed-count 1+1D Minkowski diamond
sprinklings with duration 1. Each sample uses its own seeded Julia Xoshiro RNG.
The generator checks the time direction, cover minimality, and agreement of
cover reachability with the CausalSets.jl order. The binary export stores
little-endian Int32 values. Its header contains graph count, atom count, and
base seed. Each graph starts with its edge count and then has zero-based
source and destination pairs. The Python runner loads the export into the
existing Zarr reconstruction adapter and checks every adapted edge list.

Run from the audit worktree root with the local CausalSetZoology Julia project
and the Python dependencies for QuantumGravPy.

```bash
pilot=experiments/minkowski64-pilot
zoology="$HOME/Desktop/git_projects/Causal sets/CausalSetZoology"
JULIA_NUM_THREADS=1 julia --startup-file=no --compiled-modules=existing \
  --pkgimages=existing --project="$zoology" "$pilot/generate.jl" \
  "$pilot/links.bin" 512 64 64000
PYTHONPATH="$PWD/QuantumGravPy/src" python "$pilot/run.py"
```

The runner uses the documented deterministic architecture with constant node
features and cover links. It trains for 12 epochs on one CPU thread with batch
size 16, shuffled training batches, and the documented learning rate of 0.035.
It saves the exact split, seeds, resolved training config, and selected
checkpoint. Selection uses mean teacher-forced link NLL over validation
graphs. The untouched test split is used for metrics after checkpoint selection.

Free reconstruction samples three covers per graph at the supplied atom
count. Ordered-pair F1 compares cover links or their transitive closure
using generated step indices and the time-sorted target indices. The
density baseline fits its acceptance probability on training graphs.
The zero-latent baseline uses the selected decoder. The shuffled control
uses one fixed size-matched permutation with no graph receiving its own latent.
Matched and shuffled rollouts start their random streams at the same seed.
