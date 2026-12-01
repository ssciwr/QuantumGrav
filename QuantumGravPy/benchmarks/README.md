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
