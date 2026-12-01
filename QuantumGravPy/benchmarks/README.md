# Exact decoder training benchmark

Run from `QuantumGravPy` with the project’s Python environment active.

```sh
PYTHONPATH="$PWD/src" python benchmarks/decoder_score.py --repeat 11
PYTHONPATH="$PWD/src" python benchmarks/decoder_score.py --profile --sizes 32 --batches 1 --dtypes float32 --repeat 2
```

The timing sweep uses a width-16 decoder, a two-layer logit head of width 32, no feature head, and fixed seed 791. It scores 32-, 64-, and 128-node chains and four-layer histories with complete covers between adjacent layers. The chains have N − 1 covers and the layered histories have 3(N/4)² covers. Batch sizes are 1 and 4. Each result uses the median forward and backward times after two warmup iterations. Graphs per second divides the batch size by the sum of those medians. Profiling runs separately from the timed iterations.

The baseline is `70454bd6beb3eccefe0297635a6604ba82dbac2c`. Use the same script and Python environment for both revisions, with `PYTHONPATH` pointing to each revision’s `QuantumGravPy/src`. Both sides of the recorded comparison used an inert Julia import stub because eager package imports at the time would start the bridge. The benchmark only calls the PyTorch decoder. To reproduce that import setup, save the following as a temporary Python script and insert its path between `python` and `benchmarks/decoder_score.py` in the commands above.

```python
import runpy
import sys
import types

sys.modules["juliacall"] = types.SimpleNamespace(Main=None)
script = sys.argv.pop(1)
runpy.run_path(script, run_name="__main__")
```

## Structural memory

The teacher-forced decoder keeps one Boolean ancestry matrix with N rows and N columns per actively decoded graph. The selected-row gather uses at most one Boolean byte per observed parent and prior node. At 128 nodes, the matrix uses 16 KiB and the worst-case gather uses less than 16 KiB. These allocations follow actual graph sizes, including for heterogeneous batches. Validated dense targets require at most N² Boolean bytes per graph when conversion materializes them. Sparse link output and autograd activations have separate costs.

The union of the observed parents’ strict ancestors is the blocked set. Every valid cover column is an antichain, so none of its observed parents is blocked. If the column contains comparable parents, the largest blocked observed parent is the first redundant parent in the descending sequential traversal. Teacher-forced score and gradient parity use a separate sequential set-based reference in the decoder tests. The suite also checks sample cover validity, fixed-seed replay, and agreement between sampled frequencies and the exact law on a three-node fixture.

## Measured CPU results

Apple M4, arm64 macOS, PyTorch 2.9.1, and one PyTorch CPU thread. Neither CUDA nor MPS was available to PyTorch. The forward pass was 1.31–3.11× faster across the 24 configurations. Forward-plus-backward throughput was 1.10–2.15× higher overall and 1.65–1.94× higher at 128 nodes. The backward pass showed some run-to-run variation, and the change targets forward work. [Full timing sweep](decoder_score_results.tsv)

| Float32, 128 nodes, batch 4 | Forward (ms) | Backward (ms) | Graphs/s |
| --- | ---: | ---: | ---: |
| Chain, baseline | 109.915 | 77.217 | 21.38 |
| Chain, optimized | 44.806 | 68.196 | 35.40 |
| Layered, baseline | 118.876 | 69.196 | 21.27 |
| Layered, optimized | 44.129 | 60.997 | 38.05 |

At 32 nodes with one float32 graph, the largest baseline operator by self CPU time for both topologies was `aten::select`. Each graph issued 994 `aten::_local_scalar_dense` calls, consistent with scalar truth testing inside the per-candidate scan. The batched union reduced this count to 33 per graph. Extracting selected indices and testing each column for redundancy can still require synchronization on accelerators.

| 32 nodes, float32, batch 1 | `aten::select` calls | Scalar reads | Tracked CPU tensor peak |
| --- | ---: | ---: | ---: |
| Chain, baseline | 2,328 | 994 | 0.22 MiB |
| Chain, optimized | 840 | 33 | 0.22 MiB |
| Layered, baseline | 2,377 | 994 | 0.22 MiB |
| Layered, optimized | 826 | 33 | 0.22 MiB |

The memory figure is the peak live CPU tensor allocation tracked by the PyTorch profiler over one forward and backward pass, rounded to 0.01 MiB. Process RSS, allocator reservation, and accelerator memory were outside this measurement.


## Synthetic autoencoder architecture comparison

Run from `QuantumGravPy` with the project’s Python environment active.

```sh
PYTHONPATH="$PWD/src" python benchmarks/autoencoder_architecture.py --output /tmp/autoencoder_architecture_results.json
```

The versioned generator draws upper-triangular Bernoulli DAGs and reduces them
to covers. Edge probabilities decrease with the normalized child step and
include a graph-specific random offset. This makes step dependence part of
the data-generating process. The fixed split draws 24 training and 16 test
graphs independently per size, at 5, 8, and 12 nodes. All variants use the
same ordered covers, train on the same nine mixed-size batches per epoch
with paired epoch shuffles, and run for 14 epochs. The prespecified
comparison uses held-out observed-prefix mean NLL per graph and checks
cover validity on free rollouts. F1 uses micro averaging over all eight
rollouts per test graph within each size. The reported uncertainty is sample
standard deviation across model seeds 7, 17, and 29 with paired rollout seeds
on one fixed test split.

The baseline uses the shipped model config. The `step` variant appends a
normalized child index to the linear head. The `step_prefix` variant adds a
learned scalar from the mean of the existing decoder states. The
`step_capacity` control learns the same projection from the global latent,
using the same number of parameters as `step_prefix`. All three start from
the same raw logits as their paired baseline. Parent and graph sum test
their unnormalized reductions independently. `parent_sum_count` adds a
learned vector scaled by the number of parents beyond the first.
`graph_mean_count` adds a learned vector to the bottleneck, scaled by the
graph's node count divided by 12, the largest tested size. Both count
weights start at zero and add four trainable parameters apiece. The two-way
SAGE branch divides the four channels between
incoming covers and reversed covers, preserving the encoder's parameter
count. The closure variant changes only encoder connectivity. The past-depth
variant replaces the constant node feature with normalized longest-path past
depth computed from the input cover. The width-2 variant uses two latent
features and zero pads the initial decoder state to keep the GRU width fixed.
The VAE adds posterior heads to the step model and trains with
`beta=1`. Its reconstruction rows use the posterior mean.

The recorded run used PyTorch 2.9.1 on arm64 macOS and one CPU thread.
Training time covers the complete fixed-epoch fit. Per-size encoder times
in the raw results are medians over 21 forward passes on a test batch of
eight graphs, after three warmups. The raw results also contain total
per-size evaluation time, exact matches, NLL per eligible decision, and the
full prior cover-degree and interval histograms. [Per-seed results](autoencoder_architecture_results.json)

| Variant | Parameters | Training seconds |
| --- | ---: | ---: |
| baseline | 161 | 1.18 ± 0.02 |
| step | 162 | 1.10 ± 0.05 |
| step_prefix | 167 | 1.25 ± 0.01 |
| step_capacity | 167 | 1.21 ± 0.03 |
| parent_sum | 161 | 0.99 ± 0.02 |
| parent_sum_count | 165 | 1.06 ± 0.00 |
| graph_sum | 161 | 1.03 ± 0.02 |
| graph_mean_count | 165 | 1.04 ± 0.01 |
| closure | 161 | 1.06 ± 0.05 |
| two_way | 161 | 1.08 ± 0.05 |
| past_depth | 161 | 1.13 ± 0.04 |
| latent_width_2 | 149 | 1.03 ± 0.05 |
| step_vae | 202 | 1.09 ± 0.01 |

| Variant | Nodes | Graph NLL | Cover F1 | Reach F1 | Zero-latent cover F1 | Zero-latent reach F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 5 | 5.00 ± 0.03 | 0.312 ± 0.025 | 0.417 ± 0.044 | 0.315 ± 0.030 | 0.379 ± 0.038 |
| baseline | 8 | 11.77 ± 0.05 | 0.327 ± 0.008 | 0.604 ± 0.004 | 0.286 ± 0.013 | 0.523 ± 0.063 |
| baseline | 12 | 22.77 ± 0.16 | 0.292 ± 0.007 | 0.701 ± 0.008 | 0.248 ± 0.032 | 0.613 ± 0.074 |
| step | 5 | 4.62 ± 0.05 | 0.348 ± 0.033 | 0.447 ± 0.056 | 0.285 ± 0.023 | 0.313 ± 0.044 |
| step | 8 | 11.11 ± 0.05 | 0.332 ± 0.024 | 0.606 ± 0.009 | 0.244 ± 0.021 | 0.389 ± 0.053 |
| step | 12 | 21.45 ± 0.06 | 0.320 ± 0.007 | 0.718 ± 0.007 | 0.235 ± 0.019 | 0.492 ± 0.079 |
| step_prefix | 5 | 4.35 ± 0.07 | 0.366 ± 0.024 | 0.474 ± 0.022 | 0.268 ± 0.058 | 0.292 ± 0.066 |
| step_prefix | 8 | 10.94 ± 0.14 | 0.349 ± 0.007 | 0.620 ± 0.034 | 0.231 ± 0.024 | 0.339 ± 0.046 |
| step_prefix | 12 | 21.50 ± 0.24 | 0.322 ± 0.003 | 0.706 ± 0.020 | 0.216 ± 0.018 | 0.399 ± 0.058 |
| step_capacity | 5 | 4.61 ± 0.05 | 0.361 ± 0.025 | 0.457 ± 0.043 | 0.285 ± 0.035 | 0.311 ± 0.051 |
| step_capacity | 8 | 11.13 ± 0.07 | 0.330 ± 0.032 | 0.609 ± 0.010 | 0.253 ± 0.020 | 0.381 ± 0.063 |
| step_capacity | 12 | 21.51 ± 0.08 | 0.318 ± 0.012 | 0.716 ± 0.004 | 0.229 ± 0.024 | 0.490 ± 0.086 |
| parent_sum | 5 | 5.00 ± 0.05 | 0.310 ± 0.038 | 0.407 ± 0.045 | 0.298 ± 0.044 | 0.364 ± 0.039 |
| parent_sum | 8 | 11.84 ± 0.08 | 0.331 ± 0.005 | 0.616 ± 0.018 | 0.289 ± 0.031 | 0.524 ± 0.076 |
| parent_sum | 12 | 22.81 ± 0.09 | 0.297 ± 0.007 | 0.707 ± 0.005 | 0.234 ± 0.040 | 0.597 ± 0.069 |
| parent_sum_count | 5 | 5.00 ± 0.05 | 0.312 ± 0.013 | 0.409 ± 0.023 | 0.313 ± 0.045 | 0.366 ± 0.046 |
| parent_sum_count | 8 | 11.89 ± 0.09 | 0.317 ± 0.001 | 0.616 ± 0.011 | 0.288 ± 0.040 | 0.525 ± 0.076 |
| parent_sum_count | 12 | 22.82 ± 0.09 | 0.298 ± 0.005 | 0.705 ± 0.008 | 0.242 ± 0.025 | 0.594 ± 0.067 |
| graph_sum | 5 | 5.11 ± 0.06 | 0.296 ± 0.022 | 0.393 ± 0.013 | 0.318 ± 0.030 | 0.389 ± 0.027 |
| graph_sum | 8 | 11.90 ± 0.21 | 0.319 ± 0.012 | 0.594 ± 0.032 | 0.295 ± 0.020 | 0.550 ± 0.032 |
| graph_sum | 12 | 22.71 ± 0.17 | 0.290 ± 0.014 | 0.695 ± 0.018 | 0.268 ± 0.031 | 0.637 ± 0.042 |
| graph_mean_count | 5 | 4.95 ± 0.05 | 0.334 ± 0.030 | 0.445 ± 0.043 | 0.321 ± 0.027 | 0.378 ± 0.029 |
| graph_mean_count | 8 | 11.68 ± 0.06 | 0.323 ± 0.006 | 0.610 ± 0.011 | 0.294 ± 0.023 | 0.527 ± 0.059 |
| graph_mean_count | 12 | 22.66 ± 0.19 | 0.286 ± 0.007 | 0.705 ± 0.005 | 0.253 ± 0.022 | 0.618 ± 0.070 |
| closure | 5 | 5.00 ± 0.03 | 0.312 ± 0.025 | 0.417 ± 0.044 | 0.315 ± 0.030 | 0.379 ± 0.038 |
| closure | 8 | 11.77 ± 0.05 | 0.327 ± 0.008 | 0.604 ± 0.004 | 0.286 ± 0.013 | 0.523 ± 0.063 |
| closure | 12 | 22.77 ± 0.16 | 0.292 ± 0.007 | 0.701 ± 0.008 | 0.248 ± 0.032 | 0.613 ± 0.074 |
| two_way | 5 | 4.96 ± 0.03 | 0.300 ± 0.045 | 0.402 ± 0.038 | 0.324 ± 0.033 | 0.388 ± 0.034 |
| two_way | 8 | 11.71 ± 0.02 | 0.332 ± 0.004 | 0.619 ± 0.016 | 0.284 ± 0.021 | 0.514 ± 0.057 |
| two_way | 12 | 22.50 ± 0.14 | 0.307 ± 0.016 | 0.723 ± 0.015 | 0.246 ± 0.023 | 0.609 ± 0.054 |
| past_depth | 5 | 4.78 ± 0.04 | 0.332 ± 0.027 | 0.464 ± 0.010 | 0.313 ± 0.044 | 0.384 ± 0.045 |
| past_depth | 8 | 11.36 ± 0.08 | 0.337 ± 0.020 | 0.657 ± 0.009 | 0.274 ± 0.034 | 0.495 ± 0.069 |
| past_depth | 12 | 21.03 ± 0.15 | 0.324 ± 0.016 | 0.747 ± 0.007 | 0.237 ± 0.028 | 0.568 ± 0.076 |
| latent_width_2 | 5 | 5.14 ± 0.15 | 0.287 ± 0.040 | 0.396 ± 0.063 | 0.314 ± 0.015 | 0.374 ± 0.012 |
| latent_width_2 | 8 | 11.86 ± 0.12 | 0.317 ± 0.011 | 0.598 ± 0.029 | 0.287 ± 0.028 | 0.524 ± 0.037 |
| latent_width_2 | 12 | 22.69 ± 0.07 | 0.288 ± 0.019 | 0.697 ± 0.019 | 0.246 ± 0.012 | 0.617 ± 0.035 |
| step_vae | 5 | 4.98 ± 0.02 | 0.363 ± 0.038 | 0.417 ± 0.014 | 0.363 ± 0.038 | 0.417 ± 0.014 |
| step_vae | 8 | 11.81 ± 0.12 | 0.311 ± 0.005 | 0.544 ± 0.023 | 0.312 ± 0.004 | 0.541 ± 0.021 |
| step_vae | 12 | 22.02 ± 0.19 | 0.285 ± 0.005 | 0.657 ± 0.010 | 0.288 ± 0.008 | 0.657 ± 0.008 |

The step feature reduced NLL in every paired run at every tested size. Mean
reductions at 5, 8, and 12 nodes were 0.38, 0.66, and 1.32 nats, with paired
standard deviations of 0.06, 0.04, and 0.13. All 29,952 model and zero-latent
rollouts passed the evaluator's cover checks. The zero-latent results show
how much free-rollout quality survives without access to the encoded graph.
Exact matches remained rare, and no model matched an ordered test cover at
size 8 or 12.

Adding the prefix summary reduced NLL relative to step alone by
0.27 ± 0.12 nats at size 5 and 0.18 ± 0.16 at size 8. At size 12 the
prefix increased mean NLL by 0.05 ± 0.20. Against the 167-parameter
latent-only control, the prefix reduced NLL in all three pairs at sizes
5 and 8, with mean reductions of 0.27 and 0.19 nats. The mean paired
difference at size 12 was below 0.01 nats. This control supports a
benefit from the prefix signal at the two smaller sizes on this split.

Parent sum plus count increased mean NLL at all three sizes compared with
parent sum, with differences of 0.01, 0.04 and 0.01 nats. Mean graph pooling
plus explicit node count reduced mean NLL by 0.05, 0.10 and 0.11 nats
compared with mean pooling. The count arms each add four parameters, so
these comparisons combine access to explicit count with extra capacity.

Closure and cover connectivity produce the same representation for this
one-layer mean SAGE encoder with constant input features. Every nonempty
predecessor neighborhood has the same mean, and closure preserves which
vertices have predecessors. At 12 nodes the closure used 42.31 message
edges per graph versus 12.69 for covers. Encoder median times averaged about
31 μs per eight-graph batch for either connectivity in this CPU sweep. The
matched-budget two-way branch took about 57 μs at that size. Past depth
gave the best NLL at size 12 in this sweep, using explicit structure in the
input features.

### Size-matched VAE prior diagnostics

The trained VAE drew three seeded prior samples per held-out graph and
training seed, at the held-out graph's size. All 432 prior samples passed
the valid-cover check. The size-conditioned density baseline was fitted on
training covers only. For each cell with variation, the standard deviation is
across the three trained VAE seeds after pooling the three prior sampling
seeds within each fit.

| Nodes | Distribution | Covers | Ordering fraction | Height |
| ---: | --- | ---: | ---: | ---: |
| 5 | held_out | 2.625 | 0.337 | 2.500 |
| 5 | vae_prior | 2.688 ± 0.091 | 0.360 ± 0.017 | 2.583 ± 0.075 |
| 5 | density | 2.875 | 0.408 | 2.792 |
| 8 | held_out | 6.938 | 0.558 | 4.562 |
| 8 | vae_prior | 6.812 ± 0.091 | 0.453 ± 0.016 | 3.903 ± 0.107 |
| 8 | density | 6.875 | 0.407 | 3.646 |
| 12 | held_out | 12.688 | 0.641 | 6.625 |
| 12 | vae_prior | 13.146 ± 0.225 | 0.550 ± 0.024 | 5.826 ± 0.127 |
| 12 | density | 14.188 | 0.557 | 5.667 |

The VAE's mean KL was about 0.004 nats per graph at every size and
zeroing its posterior mean changed aggregate F1 little. Its prior draws
underestimated test reachability and height at sizes 8 and 12 despite
similar cover counts. This synthetic run provides limited evidence that the
latent encodes useful graph structure.

The step and prefix features stay opt-in. The comparison covers one ordered
synthetic generator and one split. Every run conditions on a supplied size.
A separately learned size marginal remains an open experiment.
