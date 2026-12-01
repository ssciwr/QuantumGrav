"""Fixed-seed, size-conditioned CPU comparison on synthetic ordered posets."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_add_pool
import yaml

from QuantumGrav import DensityBaseline, ReconstructionEvaluator, get_loader
from QuantumGrav.models import CausalSetAutoencoder
from QuantumGrav.models.causal_set_autoencoder import mean_graph_nll, variational_objective
from QuantumGrav.reconstruction_data import _closure_and_covers, ordered_link_depths


SIZES = (5, 8, 12)
TRAIN_GRAPHS_PER_SIZE = 24
TEST_GRAPHS_PER_SIZE = 16
DATA_SEEDS = {"train": 991, "test": 3119}
MODEL_SEEDS = (7, 17, 29)
FREE_ROLLOUT_SEEDS = (4107, 4117, 4129)
PRIOR_SEEDS = (9107, 9117, 9129)
VARIANTS = (
    "baseline", "step", "step_prefix", "step_capacity", "parent_sum", "parent_sum_count",
    "graph_sum", "graph_mean_count", "closure", "two_way", "past_depth", "latent_width_2",
    "step_vae",
)


class StepCapacityLogit(torch.nn.Module):
    """Spend the prefix branch's parameters on another feature of the latent."""

    def __init__(self, input_width, latent_width):
        super().__init__()
        self.latent_width = latent_width
        self.logit = torch.nn.Linear(input_width + 1, 1)
        self.context = torch.nn.Linear(latent_width, 1, bias=False)

    def forward(self, inputs):
        latent = inputs[:, -(self.latent_width + 1):-1]
        context = self.context(latent).tanh()
        return self.logit(torch.cat((inputs, context), dim=1))


class ParentSumCount(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.count_weight = torch.nn.Parameter(torch.zeros(width))

    def forward(self, parent_states):
        count = parent_states.size(0)
        return parent_states.sum(dim=0) + (count - 1) * self.count_weight


def graph_count_pool(embeddings, batch):
    ones = embeddings.new_ones((len(embeddings), 1))
    return global_add_pool(ones, batch) / max(SIZES)


class GraphMeanCountBottleneck(torch.nn.Module):
    def __init__(self, embedding_width, latent_width):
        super().__init__()
        self.mean_projection = torch.nn.Linear(embedding_width, latent_width)
        self.count_weight = torch.nn.Parameter(torch.zeros(latent_width))

    def forward(self, pooled):
        return self.mean_projection(pooled[:, :-1]) + pooled[:, -1:] * self.count_weight


class TwoWaySAGE(torch.nn.Module):
    """Allocate half the original SAGE channels to each edge direction."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.incoming = SAGEConv(in_dim, out_dim // 2)
        self.outgoing = SAGEConv(in_dim, out_dim - out_dim // 2)

    def forward(self, x, edges):
        return torch.cat((self.incoming(x, edges), self.outgoing(x, edges.flip(0))), dim=-1)


def generate_split(split, per_size):
    rng = np.random.default_rng(DATA_SEEDS[split])
    graphs = []
    for size in SIZES:
        steps = np.arange(size) / (size - 1)
        for index in range(per_size):
            graph_offset = rng.uniform(-0.15, 0.15)
            probability = 0.76 - 0.62 * steps + graph_offset * (1 - 0.5 * steps)
            dag = np.triu(rng.random((size, size)) < probability, k=1)
            reach, cover = _closure_and_covers(dag)
            links = torch.from_numpy(np.stack(np.nonzero(cover))).long()
            graph = Data(
                x=torch.ones((size, 1)),
                edge_index=links,
                link_edge_index=links,
                num_nodes=size,
                sample_id=f"growth-v1/{split}/{size}/{index}",
            )
            graphs.append((graph, reach, cover))
    return graphs


def configure_variant(base, variant):
    config = deepcopy(base)
    variational = variant == "step_vae"
    width = 2 if variant == "latent_width_2" else 4
    context = variant in ("step", "step_prefix", "step_capacity", "step_vae")
    config["latent"]["bottleneck_args"] = [4, width]
    config["decoder"]["parent_logit_mlp_args"] = [4 + width + int(context), 1]
    if variant == "latent_width_2":
        config["decoder"]["decoder_init_type"] = torch.nn.ConstantPad1d
        config["decoder"]["decoder_init_args"] = [(0, 2), 0.0]
    if context:
        config["decoder"]["parent_step_context"] = True
    if variant == "step_prefix":
        config["decoder"]["parent_prefix_context"] = True
        config["decoder"]["parent_logit_mlp_args"] = [4 + width + 2, 1]
    if variant == "step_capacity":
        config["decoder"]["parent_logit_mlp_type"] = StepCapacityLogit
        config["decoder"]["parent_logit_mlp_args"] = [4 + width + 1, width]
    if variational:
        for head in ("mu", "logvar"):
            config["latent"][f"{head}_head_type"] = torch.nn.Linear
            config["latent"][f"{head}_head_args"] = [width, width]
    if variant == "parent_sum":
        config["decoder"]["gru_aggregation_method"] = "sum"
    if variant == "parent_sum_count":
        config["decoder"]["gru_aggregation_method"] = "mlp"
        config["decoder"]["gru_pooling_mlp_type"] = ParentSumCount
        config["decoder"]["gru_pooling_mlp_args"] = [4]
    if variant == "graph_sum":
        config["latent"]["pooling_layers"] = [[global_add_pool, None, None]]
    if variant == "graph_mean_count":
        config["latent"]["pooling_layers"].append([graph_count_pool, None, None])
        config["latent"]["bottleneck_type"] = GraphMeanCountBottleneck
    if variant == "two_way":
        config["encoder"]["gnn_layer_type"] = TwoWaySAGE
    return config, width, variational


def inputs_for(graphs, variant):
    inputs = []
    for original, reach, cover in graphs:
        graph = original.clone()
        if variant == "past_depth":
            past, _ = ordered_link_depths(torch.from_numpy(cover))
            graph.x = (past.float() / (graph.num_nodes - 1)).reshape(-1, 1)
        if variant == "closure":
            graph.edge_index = torch.from_numpy(np.stack(np.nonzero(reach))).long()
        inputs.append(graph)
    return inputs


def fit(model, train_graphs, seed, epochs, variational):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.035)
    shuffle_generator = torch.Generator().manual_seed(seed)
    latent_generator = torch.Generator().manual_seed(seed + 5000)
    # Materialize the same mixed-size batches and order for each paired variant.
    start = perf_counter()
    for _ in range(epochs):
        order = torch.randperm(len(train_graphs), generator=shuffle_generator).tolist()
        for start_index in range(0, len(order), 8):
            batch = Batch.from_data_list([
                train_graphs[index] for index in order[start_index:start_index + 8]
            ])
            optimizer.zero_grad(set_to_none=True)
            score = model.score(
                batch,
                latent_mode="posterior_sample" if variational else "deterministic",
                generator=latent_generator,
            )
            loss = variational_objective(score).loss if variational else mean_graph_nll(score)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at seed {seed}.")
            loss.backward()
            optimizer.step()
    return perf_counter() - start


def encoder_latency_us(model, graphs):
    batch = Batch.from_data_list(graphs[:8])
    with torch.inference_mode():
        for _ in range(3):
            model.encoder(batch.x, batch.edge_index)
        times = []
        for _ in range(21):
            start = perf_counter()
            model.encoder(batch.x, batch.edge_index)
            times.append((perf_counter() - start) * 1e6)
    return median(times)


def evaluate_variant(model, evaluator, test_graphs, width, variational, density):
    model.eval()
    by_size = {}
    for size in SIZES:
        graphs = [graph for graph in test_graphs if graph.num_nodes == size]
        loader = DataLoader(graphs, batch_size=8)
        start = perf_counter()
        report = evaluator.evaluate(
            model, loader, latent_mode="posterior_mean" if variational else "deterministic",
            split="test",
        )
        observed = report["observed_prefix"]
        free = report["free_reconstruction"]
        row = {
            "test_seconds": perf_counter() - start,
            "encoder_us_per_batch": encoder_latency_us(model, graphs),
            "message_edges_per_graph": sum(
                graph.edge_index.shape[1] for graph in graphs
            ) / len(graphs) * (2 if isinstance(model.encoder.conv, TwoWaySAGE) else 1),
            "mean_graph_nll": observed["mean_graph_nll"],
            "nll_per_eligible_decision": observed["nll_per_eligible_decision"],
        }
        for method in ("model", "zero_latent"):
            # The evaluator raises for any invalid cover, including a redundant edge.
            metrics = free[method]["overall"]
            row[method] = {
                "valid_cover_count": metrics["rollout_count"],
                "ordered_exact_match": metrics["ordered_exact_cover_match"]["mean"],
                "cover_f1": metrics["cover"]["micro"]["f1"],
                "reach_f1": metrics["reachability"]["micro"]["f1"],
            }
        if variational:
            row["mean_kl"] = observed["mean_kl"]
            row["posterior_mean_variance"] = observed["posterior_mean_variance"]
            report = evaluator.evaluate_prior(
                model, loader, latent_width=width, seeds=PRIOR_SEEDS, density=density,
            )["by_size"][size]
            row["prior"] = {
                "held_out": report["held_out"],
                **{name: report[name]["pooled"] for name in ("vae_prior", "density")},
            }
            if row["prior"]["vae_prior"]["valid_cover_fraction"] != 1.0:
                raise ValueError(f"VAE prior emitted an invalid cover at size {size}.")
        by_size[size] = row
    return by_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.set_num_threads(1)
    example = Path(__file__).resolve().parents[1] / "docs" / "causal_set_autoencoder.yaml"
    base = yaml.load(example.read_text(), Loader=get_loader())["model"]
    train = generate_split("train", TRAIN_GRAPHS_PER_SIZE)
    test = generate_split("test", TEST_GRAPHS_PER_SIZE)
    density = DensityBaseline.fit(DataLoader(inputs_for(train, "baseline"), batch_size=8))
    runs = []
    for variant in VARIANTS:
        config, width, variational = configure_variant(base, variant)
        training_graphs = inputs_for(train, variant)
        test_graphs = inputs_for(test, variant)
        for seed, free_seed in zip(MODEL_SEEDS, FREE_ROLLOUT_SEEDS, strict=True):
            torch.manual_seed(seed)
            model = CausalSetAutoencoder.from_config(config)
            if variant in ("step", "step_prefix", "step_capacity"):
                # Match the paired baseline's initial logits, including its bias.
                torch.manual_seed(seed)
                reference = CausalSetAutoencoder.from_config(base).decoder.parent_logit_mlp
                head = model.decoder.parent_logit_mlp
                if variant == "step_capacity":
                    head = head.logit
                width_without_context = reference.in_features
                with torch.no_grad():
                    head.weight[:, :width_without_context].copy_(reference.weight)
                    head.weight[:, width_without_context:].zero_()
                    head.bias.copy_(reference.bias)
            train_seconds = fit(model, training_graphs, seed, args.epochs, variational)
            evaluator = ReconstructionEvaluator(
                "cpu", seed=free_seed, rollouts_per_graph=8, iso_max_size=0,
            )
            by_size = evaluate_variant(
                model, evaluator, test_graphs, width, variational, density,
            )
            runs.append({
                "variant": variant,
                "model_seed": seed,
                "rollout_seed": free_seed,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "train_seconds": train_seconds,
                "by_size": by_size,
            })
            print(f"{variant:14} seed {seed:2}  {train_seconds:.2f} s training", flush=True)

    result = {
        "experiment": "synthetic-ordered-growth-architecture-v2",
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_threads": torch.get_num_threads(),
        "sizes": SIZES,
        "epochs": args.epochs,
        "graphs_per_size": {"train": TRAIN_GRAPHS_PER_SIZE, "test": TEST_GRAPHS_PER_SIZE},
        "data_seeds": DATA_SEEDS,
        "prior_seeds": PRIOR_SEEDS,
        "runs": runs,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
