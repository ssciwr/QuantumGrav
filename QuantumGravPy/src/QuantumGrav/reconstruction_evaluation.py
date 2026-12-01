"""Ordered reconstruction scores, free rollouts, and size-matched graph statistics."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from math import fsum, log, log1p
from numbers import Integral

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Batch

from .models.autoregressive_decoder import AutoregressiveDecoder
from .models.causal_set_autoencoder import CausalSetAutoencoder, masked_feature_mse
from .models.embedding_to_latent import LatentMode, posterior_kl_per_dimension
from .reconstruction_data import _closure_and_covers, batch_to_link_targets


@contextmanager
def _evaluation_mode(model):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def _matrix(links):
    return links.to_dense().cpu().numpy()


def _distribution(values):
    if not values:
        return {"count": 0, "mean": None, "std": None}
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def _prf(tp, predicted, actual):
    # An empty set earns full credit only when both sets are empty.
    return {
        "precision": tp / predicted if predicted else float(actual == 0),
        "recall": tp / actual if actual else float(predicted == 0),
        "f1": 2 * tp / (predicted + actual) if predicted + actual else 1.0,
    }


def _overlap(prediction, target):
    return (
        int(np.count_nonzero(prediction & target)),
        int(np.count_nonzero(prediction)),
        int(np.count_nonzero(target)),
    )


def _ordered_cover_and_reach(matrix, size):
    if (
        matrix.shape != (size, size)
        or not np.isin(matrix, (0, 1)).all()
        or np.tril(matrix).any()
    ):
        return None
    cover = matrix.astype(bool)
    reach, reduction = _closure_and_covers(cover)
    return (cover, reach) if np.array_equal(cover, reduction) else None


def _compare_reconstruction(prediction, target, target_reach, iso_max_size):
    if prediction.shape != target.shape:
        raise ValueError("A rollout must preserve the requested atom count.")
    validated = _ordered_cover_and_reach(prediction, len(target))
    if validated is None:
        raise ValueError(
            "A rollout must be a binary, strictly upper-triangular cover matrix "
            "with no transitively redundant edges."
        )
    prediction, reach = validated
    exact = np.array_equal(prediction, target)
    isomorphic = None
    if len(target) <= iso_max_size:
        isomorphic = exact or nx.is_isomorphic(
            nx.from_numpy_array(prediction, create_using=nx.DiGraph),
            nx.from_numpy_array(target, create_using=nx.DiGraph),
        )
    return exact, isomorphic, _overlap(prediction, target), _overlap(reach, target_reach)


class _ReconstructionSummary:
    def __init__(self):
        self.exact = []
        self.isomorphic = []
        self.overlaps = {"cover": [], "reachability": []}

    def add(self, exact, isomorphic, cover, reachability):
        self.exact.append(exact)
        if isomorphic is not None:
            self.isomorphic.append(isomorphic)
        self.overlaps["cover"].append(cover)
        self.overlaps["reachability"].append(reachability)

    def report(self):
        report = {
            "rollout_count": len(self.exact),
            "ordered_exact_cover_match": _distribution(self.exact),
            "directed_isomorphic": _distribution(self.isomorphic),
        }
        for relation, triples in self.overlaps.items():
            pooled = tuple(map(sum, zip(*triples))) if triples else (0, 0, 0)
            individual = [_prf(*triple) for triple in triples]
            report[relation] = {
                "true_positive_count": pooled[0],
                "predicted_count": pooled[1],
                "target_count": pooled[2],
                "micro": _prf(*pooled) if triples else None,
                "per_rollout": {
                    name: _distribution([row[name] for row in individual])
                    for name in ("precision", "recall", "f1")
                },
            }
        return report


class _ConstantLogit(torch.nn.Module):
    def forward(self, inputs):
        return inputs[:, -1]


class DensityBaseline:
    """Size-conditioned constant acceptance probability fit on training covers."""

    def __init__(self, probabilities: dict[int, float], pooled_probability: float):
        self.probabilities = probabilities.copy()
        self.pooled_probability = pooled_probability
        # The constant head ignores node state. Isolate unused GRU initialization.
        with torch.random.fork_rng(devices=[]):
            self._decoder = AutoregressiveDecoder(
                _ConstantLogit(), [1, 1], gru_kwargs={"device": "cpu"},
            ).eval()

    @classmethod
    def fit(cls, train_loader: Iterable[Batch]) -> "DensityBaseline":
        """Fit accepted/eligible counts with Jeffreys smoothing (half a count per outcome)."""
        accepted = Counter()
        eligible = Counter()
        for batch in train_loader:
            for links in batch_to_link_targets(batch):
                cover = _matrix(links)
                size = len(cover)
                reach, reduction = _closure_and_covers(cover)
                if not np.array_equal(cover, reduction):
                    raise ValueError("Density baseline training targets must be covers.")
                accepted[size] += int(cover.sum())
                eligible[size] += sum(
                    child - int(reach[:, cover[:, child]].any(axis=1).sum())
                    for child in range(size)
                )
        if not eligible:
            raise ValueError("Density baseline fitting requires an explicit nonempty train loader.")
        pooled = (sum(accepted.values()) + 0.5) / (sum(eligible.values()) + 1)
        return cls({
            size: (accepted[size] + 0.5) / (count + 1)
            for size, count in eligible.items()
        }, pooled)

    @torch.no_grad()
    def sample(self, size: int, generator: torch.Generator) -> np.ndarray:
        """Sample ordered covers with the same decoder sampler on CPU."""
        probability = self.probabilities.get(size, self.pooled_probability)
        latent = torch.tensor([log(probability) - log1p(-probability)], device="cpu")
        links, _, _ = self._decoder(latent, atom_count=size, generator=generator)
        return _matrix(links)


def _graph_statistics(matrix, size):
    validated = _ordered_cover_and_reach(matrix, size)
    if validated is None:
        return None
    cover, reach = validated
    height = [1] * size
    for node in range(size):
        height[node] = 1 + max((height[p] for p in np.flatnonzero(cover[:, node])), default=0)

    intervals = Counter(
        int(np.count_nonzero(reach[source] & reach[:, dest]))
        for source, dest in zip(*np.nonzero(reach))
    )
    return {
        "cover_count": int(cover.sum()),
        "ordering_fraction": float(reach.sum()) / (size * (size - 1) / 2) if size > 1 else None,
        "height": max(height),
        "cover_in_degree": Counter(map(int, cover.sum(axis=0))),
        "cover_out_degree": Counter(map(int, cover.sum(axis=1))),
        "interval_abundance": intervals,
    }


class _PriorSummary:
    def __init__(self):
        self.graph_count = 0
        self.valid_count = 0
        self.scalars = {name: [] for name in ("cover_count", "ordering_fraction", "height")}
        self.histograms = {name: Counter() for name in ("cover_in_degree", "cover_out_degree")}
        self.intervals = []

    def add(self, matrix, size):
        self.graph_count += 1
        stats = _graph_statistics(matrix, size)
        if stats is not None:
            self.valid_count += 1
            for name, values in self.scalars.items():
                if stats[name] is not None:
                    values.append(stats[name])
            for name, histogram in self.histograms.items():
                histogram.update(stats[name])
            self.intervals.append(stats["interval_abundance"])

    def report(self, size):
        return {
            "graph_count": self.graph_count,
            "valid_cover_fraction": self.valid_count / self.graph_count,
            **{name: {
                **_distribution(values),
                "skipped_count": self.graph_count - len(values),
                "histogram": dict(sorted(Counter(values).items())),
            } for name, values in self.scalars.items()},
            **{name: dict(sorted(hist.items())) for name, hist in self.histograms.items()},
            # Each size bin gives the distribution of its per-graph interval count.
            "interval_abundance": {
                length: dict(sorted(Counter(graph[length] for graph in self.intervals).items()))
                for length in range(max(0, size - 1))
            },
        }


class ReconstructionEvaluator:
    """Evaluate an already selected causal-set autoencoder on supplied PyG batches.

    Random draws follow graph order independently of loader batch boundaries.
    The input model must already live on the requested device.
    """

    def __init__(
        self,
        device: str | torch.device,
        *,
        seed: int = 7,
        rollouts_per_graph: int = 3,
        iso_max_size: int = 7,
    ):
        if (isinstance(rollouts_per_graph, bool) or not isinstance(rollouts_per_graph, Integral)
                or rollouts_per_graph < 1):
            raise ValueError("rollouts_per_graph must be a positive integer.")
        if isinstance(iso_max_size, bool) or not isinstance(iso_max_size, Integral) or iso_max_size < 0:
            raise ValueError("iso_max_size must be a nonnegative integer.")
        self.device = torch.device(device)
        self.seed = seed
        self.rollouts_per_graph = rollouts_per_graph
        self.iso_max_size = iso_max_size

    def evaluate(
        self,
        model: CausalSetAutoencoder,
        data_loader: Iterable[Batch],
        *,
        latent_mode: LatentMode | None = None,
        density: DensityBaseline | None = None,
        split: str | None = None,
    ) -> dict:
        """Score observed prefixes and compare target-free model and baseline rollouts."""
        summaries = {
            name: defaultdict(_ReconstructionSummary)
            for name in ("model", "empty", "zero_latent")
        }
        if density is not None:
            summaries["density"] = defaultdict(_ReconstructionSummary)
        nlls, counts, posterior_means, per_dim_kl = [], [], [], []
        if split not in (None, "train", "validation", "test"):
            raise ValueError("split must be 'train', 'validation', or 'test'.")
        observed_features, free_features = [], []
        feature_graphs = valid_feature_count = 0
        score_rng = _generator(self.device, self.seed)
        rollout_rng = _generator(self.device, self.seed)
        zero_rng = _generator(self.device, self.seed)
        density_rng = _generator("cpu", self.seed)
        has_feature_head = model.decoder.node_feature_decoder is not None
        with _evaluation_mode(model):
            latent_mode = model.latent.resolve_latent_mode(latent_mode)
            for batch in data_loader:
                for graph in batch.to_data_list():
                    single = Batch.from_data_list([graph]).to(self.device)
                    size = single.num_nodes
                    rollout = {name: [] for name in summaries}
                    feature_target, feature_mask = None, None
                    if has_feature_head:
                        feature_target = getattr(single, "feature_target", None)
                        feature_mask = getattr(single, "feature_mask", None)
                        if (feature_target is None) != (feature_mask is None):
                            raise ValueError("Supervised evaluation requires feature_target and feature_mask.")
                    for _ in range(self.rollouts_per_graph):
                        links, features, _ = model.reconstruct(
                            single.x, single.edge_index, batch=single.batch, atom_count=size,
                            latent_mode=latent_mode, generator=rollout_rng,
                        )[0]
                        rollout["model"].append(_matrix(links))
                        if feature_target is not None:
                            mse = masked_feature_mse(features, feature_target, feature_mask)
                            if mse is not None:
                                free_features.append(float(mse))
                    # The ablation uses only the decoder. Get the width and dtype from
                    # the encoder, without exposing link targets to any rollout.
                    z, mu, _ = model.encode(
                        single.x, single.edge_index, batch=single.batch,
                        latent_mode="deterministic" if latent_mode == "deterministic" else "posterior_mean",
                    )
                    zero = torch.zeros_like(z)
                    if mu is not None:
                        zero = model._decoder_latent(zero)
                    for _ in range(self.rollouts_per_graph):
                        rollout["zero_latent"].append(_matrix(model.decoder(
                            zero, atom_count=size, generator=zero_rng,
                        )[0][0]))
                        rollout["empty"].append(np.zeros((size, size), dtype=bool))
                        if density is not None:
                            rollout["density"].append(density.sample(size, density_rng))

                    score = model.score(single, latent_mode=latent_mode, generator=score_rng)
                    graph_score, = score.graphs
                    if feature_target is not None:
                        mse = masked_feature_mse(
                            graph_score.node_features, feature_target, feature_mask,
                        )
                        feature_graphs += 1
                        valid_feature_count += int(feature_mask.sum())
                        if mse is not None:
                            observed_features.append(float(mse))
                    nlls.append(-float(graph_score.log_prob))
                    counts.append(graph_score.decision_count)
                    _, mu, logvar = score.latent
                    if mu is not None:
                        posterior_means.append(mu.double().cpu())
                        per_dim_kl.append(posterior_kl_per_dimension(mu, logvar).double().cpu())

                    target, = batch_to_link_targets(single)
                    target = _matrix(target)
                    target_reach, _ = _closure_and_covers(target)
                    for method, predictions in rollout.items():
                        for prediction in predictions:
                            comparison = _compare_reconstruction(
                                prediction, target, target_reach, self.iso_max_size,
                            )
                            for key in ("overall", size):
                                summaries[method][key].add(*comparison)
        total_nll = fsum(nlls)
        total_decisions = sum(counts)
        observed = {
            "conditioning": "input_linear_extension",
            "latent_mode": latent_mode,
            "total_nll": total_nll,
            "mean_graph_nll": total_nll / len(nlls) if nlls else None,
            "nll_per_eligible_decision": total_nll / total_decisions if total_decisions else None,
            "graph_count": len(nlls),
            "eligible_decision_count": total_decisions,
            "zero_decision_graph_count": counts.count(0),
        }
        if per_dim_kl:
            kl = torch.cat(per_dim_kl)
            observed["mean_kl"] = kl.sum(dim=1).mean().item()
            observed["mean_kl_per_dimension"] = kl.mean(dim=0).tolist()
            observed["posterior_mean_variance"] = torch.cat(posterior_means).var(
                dim=0, correction=0,
            ).tolist()
        report = {
            "seed": self.seed,
            "rollouts_per_graph": self.rollouts_per_graph,
            "isomorphism_max_size": self.iso_max_size,
            "observed_prefix": observed,
            "free_reconstruction": {
                method: {
                    "overall": by_size["overall"].report(),
                    "by_size": {size: by_size[size].report() for size in sorted(
                        key for key in by_size if key != "overall"
                    )},
                }
                for method, by_size in summaries.items()
            },
        }

        if split is not None:
            report["split"] = split
        if feature_graphs:
            report["node_features"] = {
                "correspondence": "ordered_target_row_to_generated_step",
                "graph_count": feature_graphs,
                "supervised_graph_count": len(observed_features),
                "supervised_scalar_count": valid_feature_count,
                "teacher_forced_graph_mse": _distribution(observed_features),
                "free_rollout_graph_mse": _distribution(free_features),
            }
        return report

    def evaluate_prior(
        self,
        model: CausalSetAutoencoder,
        data_loader: Iterable[Batch],
        *,
        latent_width: int,
        seeds: Sequence[int] = (7, 17, 29),
        density: DensityBaseline | None = None,
    ) -> dict:
        """Draw one prior graph per held-out graph and seed, conditioned on atom count."""
        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Provide at least one seed and use each seed only once.")
        methods = ["vae_prior", "density"] if density is not None else ["vae_prior"]
        held_out = defaultdict(_PriorSummary)
        pooled = {method: defaultdict(_PriorSummary) for method in methods}
        by_seed = {seed: {method: defaultdict(_PriorSummary) for method in methods} for seed in seeds}
        generators = {seed: _generator(self.device, seed) for seed in seeds}
        density_generators = {seed: _generator("cpu", seed) for seed in seeds}
        with _evaluation_mode(model):
            model.latent.resolve_latent_mode("posterior_sample")
            for batch in data_loader:
                for target in batch_to_link_targets(batch):
                    size = len(target)
                    held_out[size].add(_matrix(target), size)
                    for seed in seeds:
                        predicted = {"vae_prior": _matrix(model.generate_prior(
                            atom_count=size, latent_width=latent_width, generator=generators[seed],
                        )[0][0])}
                        if density is not None:
                            predicted["density"] = density.sample(size, density_generators[seed])
                        for method, matrix in predicted.items():
                            pooled[method][size].add(matrix, size)
                            by_seed[seed][method][size].add(matrix, size)

        by_size = {}
        for size in sorted(held_out):
            comparison = {"held_out": held_out[size].report(size)}
            for method in methods:
                reports = {seed: by_seed[seed][method][size].report(size) for seed in seeds}
                comparison[method] = {
                    "pooled": pooled[method][size].report(size),
                    "by_seed": reports,
                    "across_seed_means": {
                        "valid_cover_fraction": _distribution([
                            result["valid_cover_fraction"] for result in reports.values()
                        ]),
                        **{name: _distribution([
                            result[name]["mean"] for result in reports.values()
                            if result[name]["mean"] is not None
                        ]) for name in pooled[method][size].scalars},
                    },
                }
            by_size[size] = comparison
        return {
            "seeds": seeds,
            "draws_per_held_out_graph_per_seed": 1,
            "latent_width": latent_width,
            "by_size": by_size,
        }
