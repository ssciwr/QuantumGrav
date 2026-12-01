from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import yaml

from QuantumGrav import DensityBaseline, ReconstructionEvaluator, get_loader
from QuantumGrav.models import CausalSetAutoencoder


def _graph(size, pairs=(), *, features=1.0):
    edges = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
    return Data(x=torch.full((size, 1), features), edge_index=edges, link_edge_index=edges)


SINGLETON = _graph(1)
EMPTY = _graph(4)
CHAIN = _graph(4, [(0, 1), (1, 2), (2, 3)])
DIAMOND = _graph(4, [(0, 1), (0, 2), (1, 3), (2, 3)])
FORK = _graph(3, [(0, 1), (0, 2)])


@pytest.fixture
def model_config():
    example = Path(__file__).resolve().parents[1] / "docs" / "causal_set_autoencoder.yaml"
    return yaml.load(example.read_text(), Loader=get_loader())["model"]


def test_observed_score_cannot_pass_as_free_reconstruction(model_config):
    model = CausalSetAutoencoder.from_config(model_config)
    with torch.no_grad():
        model.decoder.parent_logit_mlp.weight.zero_()
        model.decoder.parent_logit_mlp.bias.fill_(-1000)
    graphs = [CHAIN, DIAMOND, EMPTY, SINGLETON]
    loader = DataLoader(graphs, batch_size=3)
    teacher_forced = model.score(next(iter(loader))).graphs
    assert [score.links._nnz() for score in teacher_forced] == [3, 4, 0]
    evaluator = ReconstructionEvaluator("cpu", seed=1, rollouts_per_graph=2)
    result = evaluator.evaluate(model, loader)
    assert model.training
    assert evaluator.evaluate(model, DataLoader(graphs, batch_size=1)) == result

    score = result["observed_prefix"]
    assert score == {
        "conditioning": "input_linear_extension",
        "latent_mode": "deterministic",
        "total_nll": 7000,
        "mean_graph_nll": 1750,
        "nll_per_eligible_decision": 500,
        "graph_count": 4,
        "eligible_decision_count": 14,
        "zero_decision_graph_count": 1,
    }
    methods = result["free_reconstruction"]
    assert methods["model"] == methods["empty"] == methods["zero_latent"]
    model_overall = methods["model"]["overall"]
    assert model_overall["ordered_exact_cover_match"]["mean"] == 0.5
    assert model_overall["cover"]["target_count"] == 14
    assert model_overall["reachability"]["target_count"] == 22
    assert model_overall["cover"]["micro"] == dict(precision=0, recall=0, f1=0)
    assert model_overall["cover"]["per_rollout"]["f1"]["mean"] == 0.5
    assert methods["model"]["by_size"][1]["cover"]["micro"]["f1"] == 1
    assert methods["model"]["by_size"][4]["ordered_exact_cover_match"]["mean"] == pytest.approx(1/3)

    reordered = evaluator.evaluate(model, DataLoader(list(reversed(graphs)), batch_size=2))
    assert reordered["observed_prefix"] == score
    singleton_only = evaluator.evaluate(model, DataLoader([SINGLETON]))["observed_prefix"]
    assert singleton_only["mean_graph_nll"] == 0
    assert singleton_only["nll_per_eligible_decision"] is None


def test_rollout_benchmark_and_density_fit_use_matched_graphs(model_config):
    model = CausalSetAutoencoder.from_config(model_config)
    with torch.no_grad():
        model.latent.bottleneck.weight.zero_()
        model.latent.bottleneck.bias.fill_(1)
        model.decoder.parent_logit_mlp.weight.zero_()
        model.decoder.parent_logit_mlp.weight[0, 4] = 2000
        model.decoder.parent_logit_mlp.bias.fill_(-1000)

    density = DensityBaseline.fit(DataLoader([CHAIN, SINGLETON], batch_size=2))
    assert density.probabilities == {4: 0.875, 1: 0.5}
    assert density.pooled_probability == 0.875
    evaluation = ReconstructionEvaluator("cpu", rollouts_per_graph=3)
    result = evaluation.evaluate(model, DataLoader([CHAIN, DIAMOND, EMPTY, FORK], batch_size=3),
                                 density=density)
    methods = result["free_reconstruction"]
    assert set(methods) == {"model", "empty", "zero_latent", "density"}
    assert all(method["overall"]["rollout_count"] == 12 for method in methods.values())
    assert methods["model"]["overall"]["ordered_exact_cover_match"]["mean"] == 0.25
    assert methods["model"]["overall"]["cover"]["micro"]["f1"] == pytest.approx(12/20)
    assert methods["model"]["overall"]["reachability"]["micro"]["f1"] == pytest.approx(26/34)
    assert methods["zero_latent"] == methods["empty"]


def test_directed_isomorphism_distinguishes_topological_labelings(model_config, monkeypatch):
    model = CausalSetAutoencoder.from_config(model_config)
    target = _graph(3, [(0, 1)])
    prediction = torch.zeros((3, 3))
    prediction[1, 2] = 1
    monkeypatch.setattr(model, "reconstruct", lambda *args, **kwargs: [(prediction, None, None)])
    result = ReconstructionEvaluator("cpu").evaluate(model, DataLoader([target]))
    model_metrics = result["free_reconstruction"]["model"]["overall"]
    assert model_metrics["ordered_exact_cover_match"]["mean"] == 0
    assert model_metrics["directed_isomorphic"]["mean"] == 1
    assert model_metrics["cover"]["micro"]["f1"] == 0


def test_prior_histograms_and_posterior_diagnostics(model_config):
    for head in ("mu", "logvar"):
        model_config["latent"][f"{head}_head_type"] = torch.nn.Linear
        model_config["latent"][f"{head}_head_args"] = [4, 4]
    model = CausalSetAutoencoder.from_config(model_config)
    graphs = [SINGLETON, EMPTY, CHAIN, DIAMOND]
    evaluator = ReconstructionEvaluator("cpu", rollouts_per_graph=2)
    loader = DataLoader(graphs, batch_size=3)
    posterior = evaluator.evaluate(model, loader, latent_mode="posterior_sample")
    assert posterior == evaluator.evaluate(model, DataLoader(graphs, batch_size=1),
                                           latent_mode="posterior_sample")
    assert posterior["observed_prefix"]["latent_mode"] == "posterior_sample"
    assert len(posterior["observed_prefix"]["mean_kl_per_dimension"]) == 4
    posterior_mean = evaluator.evaluate(model, loader, latent_mode="posterior_mean")
    assert posterior_mean["observed_prefix"]["latent_mode"] == "posterior_mean"

    density = DensityBaseline.fit(DataLoader([CHAIN]))
    result = evaluator.evaluate_prior(model, loader, latent_width=4, seeds=(4, 8), density=density)
    assert result == evaluator.evaluate_prior(model, DataLoader(graphs), latent_width=4,
                                               seeds=(4, 8), density=density)
    assert result["by_size"][1]["held_out"]["ordering_fraction"] == {
        "count": 0, "mean": None, "std": None, "skipped_count": 1, "histogram": {},
    }
    size_four = result["by_size"][4]
    held_out = size_four["held_out"]
    assert held_out["valid_cover_fraction"] == 1
    assert held_out["cover_count"]["mean"] == pytest.approx(7/3)
    assert held_out["height"]["mean"] == pytest.approx(8/3)
    assert held_out["ordering_fraction"]["mean"] == pytest.approx(11/18)
    assert held_out["cover_in_degree"] == held_out["cover_out_degree"] == {0: 6, 1: 5, 2: 1}
    assert held_out["interval_abundance"] == {0: {0: 1, 3: 1, 4: 1}, 1: {0: 2, 2: 1}, 2: {0: 1, 1: 2}}
    for method in ("vae_prior", "density"):
        assert size_four[method]["pooled"]["valid_cover_fraction"] == 1
        assert size_four[method]["pooled"]["graph_count"] == 6
        assert size_four[method]["across_seed_means"]["cover_count"]["count"] == 2


def test_prior_detects_redundant_cover_and_tracks_skips(model_config, monkeypatch):
    for head in ("mu", "logvar"):
        model_config["latent"][f"{head}_head_type"] = torch.nn.Linear
        model_config["latent"][f"{head}_head_args"] = [4, 4]
    model = CausalSetAutoencoder.from_config(model_config)
    redundant = torch.ones((3, 3)).triu(1)
    monkeypatch.setattr(model, "generate_prior", lambda **kwargs: [(redundant, None, None)])
    result = ReconstructionEvaluator("cpu").evaluate_prior(
        model, DataLoader([FORK]), latent_width=4, seeds=(4, 8),
    )
    prior = result["by_size"][3]["vae_prior"]["pooled"]
    assert prior["graph_count"] == 2
    assert prior["valid_cover_fraction"] == 0
    assert prior["height"]["count"] == 0
    assert prior["height"]["skipped_count"] == 2
    assert prior["interval_abundance"] == {0: {}, 1: {}}


@pytest.mark.parametrize("pairs", [
    [(0, 1, 2)],
    [(1, 0, 1)],
    [(0, 0, 1)],
    [(0, 1, 1), (1, 2, 1), (0, 2, 1)],
])
def test_free_reconstruction_rejects_invalid_cover(model_config, monkeypatch, pairs):
    model = CausalSetAutoencoder.from_config(model_config)
    invalid = torch.zeros((3, 3))
    for source, dest, value in pairs:
        invalid[source, dest] = value
    monkeypatch.setattr(model, "reconstruct", lambda *args, **kwargs: [(invalid, None, None)])
    with pytest.raises(ValueError, match="A rollout must be a binary, strictly upper-triangular"):
        ReconstructionEvaluator("cpu").evaluate(model, DataLoader([FORK]))
