from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
import yaml
import zarr

from QuantumGrav import DefaultEvaluator, DefaultValidator, ReconstructionDataset, Trainer, get_loader
from QuantumGrav.models import CausalSetAutoencoder
from QuantumGrav.models.causal_set_autoencoder import (
    apply_autoencoder_reconstruction,
    apply_autoencoder_score,
    evaluate_graph_nll,
    train_graph_nll,
)


@pytest.fixture
def config(tmp_path):
    example = Path(__file__).resolve().parents[1] / "docs" / "causal_set_autoencoder.yaml"
    with example.open() as stream:
        config = yaml.load(stream, Loader=get_loader())
    config["training"]["path"] = str(tmp_path / "runs")
    return config


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "covers.zarr"
    group = zarr.open_group(path, mode="w")
    group.attrs.update(
        schema="qg-reconstruction-padded-v1",
        matrix_orientation="source_row_destination_column",
    )
    counts = np.array([1, 1, 3, 4, 1, 3, 1, 5, 1, 4], dtype=np.int32)
    links = np.zeros((len(counts), 5, 5), dtype=np.float32)
    links[2, [0, 1], [1, 2]] = 1
    links[3, [0, 1, 2], [1, 2, 3]] = 1
    links[5, [0, 1], [1, 2]] = 1
    links[7, [0, 1, 2, 3], [1, 2, 3, 4]] = 1
    links[9, [0, 0, 1, 2], [1, 2, 3, 3]] = 1
    group.create_array("atomcount", data=counts)
    group.create_array("link_matrix", data=links)
    return ReconstructionDataset([path], tmp_path)


def test_train_evaluate_and_reconstruct_from_zarr(config, dataset, caplog):
    # The first batch in each epoch has no decisions. The second uses an
    # updated parent state. The mixed-size last batch tests singleton weighting.
    trainer = Trainer(
        config,
        train_graph_nll,
        apply_model=apply_autoencoder_score,
        validator=DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score),
    )
    train_loader, val_loader, test_loader = trainer.prepare_dataloaders(
        train_dataset=Subset(dataset, range(6)),
        val_dataset=Subset(dataset, [6, 7]),
        test_dataset=Subset(dataset, [8, 9]),
    )
    model = trainer.initialize_model()
    assert isinstance(model, CausalSetAutoencoder)
    optimizer = trainer.initialize_optimizer()
    steps = []
    optimizer.register_step_post_hook(lambda *_: steps.append(trainer.epoch))
    history, validation = trainer.run_training(train_loader, val_loader)

    assert torch.isfinite(history).all()
    assert history[-1, 0] < 0.65 * history[0, 0]
    assert len(steps) == 2 * config["training"]["num_epochs"]
    assert "Graphs with zero link decisions: 2/2" in caplog.text
    assert "Skipped optimizer updates for 1 batches." in caplog.text
    assert list(trainer.data_path.glob("final_model_epoch=*.pt"))
    assert np.isfinite(np.asarray(validation)).all()

    for parameter in (
        model.encoder.conv.lin_l.weight,
        model.latent.bottleneck.weight,
        model.decoder.parent_logit_mlp.weight,
        model.decoder.node_updater.gru.weight_ih,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0

    score_evaluator = DefaultEvaluator("cpu", lambda score, _: score, apply_autoencoder_score)
    score, = score_evaluator.evaluate(model, val_loader)
    assert score.latent[0].shape == (2, 4)
    assert score.latent[1:] == (None, None)
    singleton, chain = score.graphs
    assert singleton.decision_count == 0
    assert singleton.log_prob == 0
    assert chain.decision_count == 4
    assert chain.log_prob < 0
    assert chain.links.to_dense().sum() == 4
    torch.testing.assert_close(evaluate_graph_nll(score, None), -chain.log_prob / 2)

    encoder_only = DataLoader(
        test_loader.dataset,
        batch_size=test_loader.batch_size,
        exclude_keys=["link_edge_index"],
    )
    with pytest.raises(ValueError, match="missing link_edge_index"):
        score_evaluator.evaluate(model, encoder_only)

    def verify_inputs(samples, batch):
        assert getattr(batch, "link_edge_index", None) is None
        return samples

    free_evaluator = DefaultEvaluator("cpu", verify_inputs, apply_autoencoder_reconstruction)
    rollouts, = free_evaluator.evaluate(model, encoder_only)
    assert [links.shape for links, _, _ in rollouts] == [(1, 1), (4, 4)]
    for links, features, log_prob in rollouts:
        assert links.to_dense().tril().count_nonzero() == 0
        assert features is log_prob is None


@pytest.fixture
def vae_model_config(config):
    model_config = config["model"]
    for head in ("mu", "logvar"):
        model_config["latent"][f"{head}_head_type"] = torch.nn.Linear
        model_config["latent"][f"{head}_head_args"] = [4, 4]
    return model_config


def test_score_decodes_sampled_latent_and_preserves_vae_heads(vae_model_config, dataset):
    model_config = vae_model_config
    model_config["decoder"]["node_feature_decoder_type"] = torch.nn.Linear
    model_config["decoder"]["node_feature_decoder_args"] = [4, 2]
    model = CausalSetAutoencoder.from_config(model_config)
    batch = next(iter(DataLoader(Subset(dataset, [2, 4]), batch_size=2)))

    with patch.object(model.decoder, "score", wraps=model.decoder.score) as decode:
        score = model(batch)

    z, mu, logvar = score.latent
    assert decode.call_args.args[0] is z
    assert z.shape == mu.shape == logvar.shape == (2, 4)
    assert [graph.node_features.shape for graph in score.graphs] == [(3, 2), (1, 2)]


@pytest.mark.parametrize("graph_index", [2, 4])
def test_deterministic_training_rejects_vae_scores(vae_model_config, dataset, graph_index):
    model = CausalSetAutoencoder.from_config(vae_model_config)
    batch = next(iter(DataLoader(Subset(dataset, [graph_index]), batch_size=1)))
    score = model.score(batch)

    assert torch.isfinite(evaluate_graph_nll(score, batch))
    with pytest.raises(ValueError, match="requires a deterministic latent"):
        train_graph_nll(score, batch, None)
