"""Measure exact teacher-forced decoder forward and backward on CPU."""
import argparse
import gzip
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch


def targets(size, topology):
    target = torch.zeros(size, size, dtype=torch.bool)
    if topology == "chain":
        nodes = torch.arange(size - 1)
        target[nodes, nodes + 1] = True
    else:
        width = size // 4
        for start in range(0, size - width, width):
            target[start:start + width, start + width:start + 2 * width] = True
    return target


def new_decoder(decoder_type, dtype):
    return decoder_type(
        gru_args=[16, 16],
        parent_logit_mlp_type=torch.nn.Sequential(
            torch.nn.Linear(32, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1)
        ),
    ).to(dtype)


def measure(decoder, z, batch_targets, repeat):
    def forward():
        results = decoder.score(z, batch_targets)
        return torch.stack([result.log_prob for result in results]).mean()

    forward_seconds, backward_seconds = [], []
    for index in range(repeat + 2):
        decoder.zero_grad(set_to_none=True)
        z.grad = None
        start = time.perf_counter()
        loss = forward()
        middle = time.perf_counter()
        loss.backward()
        end = time.perf_counter()
        del loss
        if index >= 2:
            forward_seconds.append(middle - start)
            backward_seconds.append(end - middle)
    return statistics.median(forward_seconds), statistics.median(backward_seconds), forward


def profile(decoder, z, forward):
    decoder.zero_grad(set_to_none=True)
    z.grad = None
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
        record_shapes=True,
        with_stack=True,
    ) as prof:
        forward().backward()
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "memory.raw.json.gz")
        prof.export_memory_timeline(path, device="cpu")
        with gzip.open(path, "rt") as stream:
            events = json.load(stream)
    # Raw timeline sizes are signed tensor allocation changes, including
    # tracked tensors already alive when profiling started.
    allocated = peak = 0
    for _, _, change, _ in events:
        allocated += change
        peak = max(peak, allocated)
    conversions = sum(
        item.count for item in prof.key_averages() if item.key == "aten::_local_scalar_dense"
    )
    print(f"Tracked CPU tensor peak: {peak / 2**20:.2f} MiB; scalar reads: {conversions}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--dtypes", nargs="+", choices=["float32", "float64"],
                        default=["float32", "float64"])
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--profile", action="store_true",
                        help="Profile the first size, batch and dtype in addition to timing.")
    args = parser.parse_args()
    if min(args.sizes) < 8 or min(args.batches) < 1 or args.repeat < 1:
        parser.error("Sizes must be at least 8. Batch sizes and repeats must be positive.")
    from QuantumGrav.models import AutoregressiveDecoder

    torch.set_num_threads(1)
    print(f"PyTorch {torch.__version__}; CPU; {torch.get_num_threads()} torch thread")
    print("dtype,topology,size,batch,forward_ms,backward_ms,graphs_per_second")
    for dtype_name in args.dtypes:
        dtype = getattr(torch, dtype_name)
        for size in args.sizes:
            for batch in args.batches:
                for topology in ("chain", "layered"):
                    torch.manual_seed(791)
                    decoder = new_decoder(AutoregressiveDecoder, dtype)
                    z = torch.randn(batch, 16, dtype=dtype, requires_grad=True)
                    target = targets(size, topology)
                    batch_targets = [target.clone() for _ in range(batch)]
                    forward, backward, run = measure(decoder, z, batch_targets, args.repeat)
                    print(f"{dtype_name},{topology},{size},{batch},{forward * 1e3:.3f},"
                          f"{backward * 1e3:.3f},{batch / (forward + backward):.2f}", flush=True)
                    if args.profile and (size, batch, dtype_name) == (
                        args.sizes[0], args.batches[0], args.dtypes[0]
                    ):
                        profile(decoder, z, run)


if __name__ == "__main__":
    main()
