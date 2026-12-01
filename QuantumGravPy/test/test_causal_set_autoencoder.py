import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
import yaml
import zarr

from QuantumGrav import DefaultEvaluator, DefaultValidator, ReconstructionDataset, Trainer, get_loader
from QuantumGrav.models import AutoregressiveDecoder, CausalSetAutoencoder, NodeUpdateGRU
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


def test_strict_checkpoint_and_legacy_handling(config, tmp_path):
    model = CausalSetAutoencoder.from_config(config["model"]).double()
    path = tmp_path / "model.pt"
    model.save(path)

    restored = CausalSetAutoencoder.load(path, config["model"])
    checkpoint = torch.load(path, weights_only=True)
    state = checkpoint["state_dict"]
    assert isinstance(checkpoint["config_yaml"], str)
    assert state.keys() == model.state_dict().keys()
    assert all(isinstance(value, torch.Tensor) for value in state.values())
    torch.testing.assert_close(restored.state_dict(), model.state_dict())

    state["decoder.parent_logit_mlp_type.weight"] = state["decoder.parent_logit_mlp.weight"]
    del state["encoder.conv.lin_l.weight"]
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        CausalSetAutoencoder.load(path)

    checkpoint["config_yaml"] = checkpoint["config_yaml"].replace(
        "exact-cover-set-v1", "soft-suppression"
    )
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="Unsupported.*score semantics"):
        CausalSetAutoencoder.load(path)
    torch.save(state, path)
    with pytest.raises(ValueError, match="Legacy weights"):
        CausalSetAutoencoder.load(path)


def test_interrupted_checkpoint_save_keeps_existing_snapshot(config, tmp_path):
    model = CausalSetAutoencoder.from_config(config["model"])
    path = tmp_path / "model.pt"
    model.save(path)
    original_state = CausalSetAutoencoder.load(path).state_dict()
    with torch.no_grad():
        model.decoder.parent_logit_mlp.bias.fill_(42)

    def interrupted_save(_checkpoint, stream):
        stream.write(b"partial checkpoint")
        raise OSError("serialization interrupted")

    with patch.object(torch, "save", side_effect=interrupted_save):
        with pytest.raises(OSError, match="serialization interrupted"):
            model.save(path)

    torch.testing.assert_close(CausalSetAutoencoder.load(path).state_dict(), original_state)
    assert list(tmp_path.iterdir()) == [path]


def test_in_memory_components_score_and_register_once(config, dataset, tmp_path):
    decoder = config["model"]["decoder"]
    decoder["parent_logit_mlp_type"] = torch.nn.Linear(8, 1)
    decoder.pop("parent_logit_mlp_args")
    decoder["decoder_init_type"] = torch.nn.Linear(4, 4)
    decoder["node_feature_decoder_type"] = torch.nn.Linear(4, 2)
    configured = CausalSetAutoencoder.from_config(config["model"])
    assembled = CausalSetAutoencoder(configured.encoder, configured.latent, configured.decoder)

    batch = next(iter(DataLoader(Subset(dataset, [2, 4]), batch_size=2)))
    for model in (configured, assembled):
        assert torch.isfinite(evaluate_graph_nll(model.score(batch), batch))
        keys = set(model.decoder.state_dict())
        for component in ("parent_logit_mlp", "decoder_init", "node_feature_decoder"):
            assert f"{component}.weight" in keys
            assert not any(key.startswith(f"{component}_type.") for key in keys)
        with pytest.raises(ValueError, match="Cannot save this autoencoder architecture"):
            model.save(tmp_path / "in_memory.pt")
    assert not list(tmp_path.glob("in_memory.pt*"))


@pytest.mark.parametrize("dtype", ["float64", "torch.float64", torch.float64])
def test_configured_standalone_gru_and_decoder_dtype(dtype):
    config = {"gru_args": [2, 2], "gru_kwargs": {"dtype": dtype}}
    updater = NodeUpdateGRU.from_config(config)
    decoder = AutoregressiveDecoder.from_config(
        {**config, "parent_logit_mlp_type": torch.nn.Linear, "parent_logit_mlp_args": [4, 1]}
    )
    assert updater.gru.weight_ih.dtype == decoder.node_updater.gru.weight_ih.dtype == torch.float64
    with pytest.raises(ValueError, match="Unknown floating-point GRU dtype"):
        NodeUpdateGRU(gru_args=[2, 2], gru_kwargs={"dtype": "int64"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device tags")
def test_cuda_checkpoint_is_remapped_to_cpu(config, tmp_path):
    model = CausalSetAutoencoder.from_config(config["model"]).cuda()
    path = tmp_path / "cuda.pt"
    model.save(path)
    restored = CausalSetAutoencoder.load(path, device="cpu")
    assert all(parameter.device.type == "cpu" for parameter in restored.parameters())
    torch.testing.assert_close(restored.state_dict(), model.cpu().state_dict())


def test_fresh_process_reopens_run_and_tests_exact_selection(config, dataset, tmp_path):
    config["training"]["num_epochs"] = 2
    trainer = Trainer(
        config,
        train_graph_nll,
        apply_model=apply_autoencoder_score,
        validator=DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score),
    )
    train_loader, val_loader, test_loader = trainer.prepare_dataloaders(
        train_dataset=Subset(dataset, [2, 3]),
        val_dataset=Subset(dataset, [2, 3, 5]),
        test_dataset=Subset(dataset, [8, 9]),
    )

    def set_validation_logits(model, optimizer, loader):
        head = model.decoder.parent_logit_mlp
        with torch.no_grad():
            head.weight.zero_()
            head.bias.fill_(10.0 if trainer.epoch == 0 else -10.0)
        return torch.zeros(len(loader))

    with patch.object(trainer, "_run_train_epoch", side_effect=set_validation_logits):
        trainer.run_training(train_loader, val_loader)

    assert trainer.best_epoch == 0
    selection = yaml.safe_load((trainer.data_path / "selected_checkpoint.yaml").read_text())
    selected = trainer.data_path / selection["checkpoint"]
    assert selected.name == "model__0_current_best.pt"
    decoy = trainer.save_checkpoint("_fake_current_best")
    newer = selected.stat().st_mtime + 100
    os.utime(decoy, (newer, newer))
    final = next(trainer.data_path.glob("final_model_epoch=*.pt"))
    assert CausalSetAutoencoder.load(final).decoder.parent_logit_mlp.bias.item() == -10

    model = trainer.initialize_model()
    trainer.load_checkpoint("_0_current_best")
    assert trainer.model is not model
    trainer.model.eval()
    fixture = next(iter(test_loader))
    with torch.no_grad():
        score = trainer.model.score(fixture)
        torch.manual_seed(431)
        covers = apply_autoencoder_reconstruction(trainer.model, fixture)
    expected_path = tmp_path / "expected.pt"
    torch.save(
        {
            "latent": score.latent[0],
            "nll": evaluate_graph_nll(score, fixture),
            "scores": torch.stack([graph.log_prob for graph in score.graphs]),
            "covers": [links.to_dense() for links, _, _ in covers],
        },
        expected_path,
    )

    # A child started from a native JuliaCall parent can crash while loading
    # JuliaCall and PyTorch. The checkpoint round trip exercises only Python.
    script = dedent("""
        import sys
        import types
        sys.modules["juliacall"] = types.ModuleType("juliacall")

        from pathlib import Path
        import torch
        import yaml
        from torch.utils.data import Subset
        from torch_geometric.loader import DataLoader
        from QuantumGrav import DefaultTester, ReconstructionDataset, Trainer, get_loader
        from QuantumGrav.models import CausalSetAutoencoder
        from QuantumGrav.models.causal_set_autoencoder import (
            apply_autoencoder_reconstruction, apply_autoencoder_score,
            evaluate_graph_nll, train_graph_nll,
        )

        run, root, expected_path = map(Path, sys.argv[1:])
        config = yaml.load((run / "config.yaml").read_text(), Loader=get_loader())
        assert config["objective"] is train_graph_nll
        assert config["apply_model"] is apply_autoencoder_score
        assert config["model"]["score_semantics"] == "exact-cover-set-v1"
        assert config["data"]["validation"]["ordering"] == "topological-stored-row-tiebreak"
        assert config["data"]["validation"]["float_type"] == torch.float32
        assert config["data"]["validation"]["schema"] == "qg-reconstruction-padded-v1"
        assert config["data"]["validation"]["target"] == "cover-links"

        dataset = ReconstructionDataset([root / "covers.zarr"], root)
        loader = DataLoader(Subset(dataset, [8, 9]), batch_size=2)
        trainer = Trainer(
            config, config["objective"], apply_model=config["apply_model"], run_path=run,
            tester=DefaultTester("cpu", evaluate_graph_nll, apply_autoencoder_score),
        )
        expected = torch.load(expected_path, map_location="cpu", weights_only=True)
        assert trainer.model is None
        reports = trainer.run_test(loader)
        assert isinstance(trainer.model, CausalSetAutoencoder)
        assert trainer.model.decoder.parent_logit_mlp.bias.item() == 10
        assert reports[0][0] == expected["nll"].item()

        batch = next(iter(loader))
        with torch.no_grad():
            score = trainer.model.score(batch)
            torch.testing.assert_close(score.latent[0], expected["latent"], rtol=0, atol=0)
            torch.testing.assert_close(
                torch.stack([graph.log_prob for graph in score.graphs]),
                expected["scores"], rtol=0, atol=0,
            )
            torch.manual_seed(431)
            covers = apply_autoencoder_reconstruction(trainer.model, batch)
            for (links, _, _), reference in zip(covers, expected["covers"], strict=True):
                torch.testing.assert_close(links.to_dense(), reference, rtol=0, atol=0)
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, str(trainer.data_path), str(tmp_path), str(expected_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reconstruction_run_without_validator_selects_final(config, dataset):
    config["training"]["num_epochs"] = 1
    trainer = Trainer(config, train_graph_nll, apply_model=apply_autoencoder_score)
    loader = DataLoader(Subset(dataset, [2, 3]), batch_size=2)
    trainer.run_training(loader, None)
    selection = yaml.safe_load((trainer.data_path / "selected_checkpoint.yaml").read_text())
    assert selection["checkpoint"] == "final_model_epoch=1.pt"


def test_checkpoint_selection_weights_validation_by_graph_count(config):
    validator = DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score)
    trainer = Trainer(config, train_graph_nll, validator=validator)
    trainer.initialize_model()
    validator.batch_graph_counts = [2, 1]

    trainer._select_reconstruction_checkpoint([torch.tensor(0.0), torch.tensor(5.0)])
    trainer.epoch = 1
    trainer._select_reconstruction_checkpoint([torch.tensor(2.0), torch.tensor(1.5)])

    assert trainer.best_score == pytest.approx(5 / 3)
    assert trainer.best_epoch == 0
    selection = yaml.safe_load(trainer.selection_path.read_text())
    assert selection["checkpoint"] == "model_checkpoints/model__0_current_best.pt"
