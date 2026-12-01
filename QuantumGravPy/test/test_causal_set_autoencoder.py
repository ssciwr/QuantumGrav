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
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
import yaml
import zarr

from QuantumGrav import (
    DefaultEvaluator,
    DefaultValidator,
    DensityBaseline,
    ReconstructionDataset,
    ReconstructionEvaluator,
    Trainer,
    batch_to_link_targets,
    create_reconstruction_split,
    get_loader,
    replay_reconstruction_split,
)
from QuantumGrav.reconstruction_data import _closure_and_covers
from QuantumGrav.models import AutoregressiveDecoder, CausalSetAutoencoder, NodeUpdateGRU
from QuantumGrav.models.causal_set_autoencoder import (
    apply_autoencoder_reconstruction,
    apply_autoencoder_score,
    evaluate_graph_nll,
    mean_graph_nll,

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
def dataset(tmp_path, request):
    path = tmp_path / "covers.zarr"
    group = zarr.open_group(path, mode="w")
    group.attrs.update(
        schema="qg-reconstruction-padded-v1",
        matrix_orientation="source_row_destination_column",
    )
    sizes = [1, 1, 3, 4, 1, 3, 1, 5, 1, 4]
    if getattr(request, "param", False):
        sizes.append(2)  # Edgeless graph with a decision but no GRU updates.
    counts = np.array(sizes, dtype=np.int32)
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

    selection = yaml.safe_load(trainer.selection_path.read_text())
    selected = CausalSetAutoencoder.load(trainer.data_path / selection["checkpoint"], device="cpu")
    evaluator = ReconstructionEvaluator("cpu", seed=7, rollouts_per_graph=3)
    validation_score = evaluator.evaluate(selected, val_loader)["observed_prefix"]
    assert validation_score["mean_graph_nll"] == pytest.approx(trainer.best_score)
    benchmark = evaluator.evaluate(selected, test_loader, density=DensityBaseline.fit(train_loader))
    assert benchmark["observed_prefix"]["graph_count"] == 2
    for report in benchmark["free_reconstruction"].values():
        assert report["overall"]["rollout_count"] == 6
        assert set(report["by_size"]) == {1, 4}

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


def test_variational_objective_analytic_reductions_and_sign():
    from QuantumGrav.models import AutoencoderScore, GraphScore
    from QuantumGrav.models.causal_set_autoencoder import variational_objective

    mu = torch.tensor([[0.0, 0.0], [2.0, 1.0]], requires_grad=True)
    logvar = torch.tensor([[0.0, 0.0], [0.0, np.log(2.0)]], requires_grad=True)
    links = torch.zeros(3, 3).to_sparse()
    graphs = [
        GraphScore(links, None, torch.tensor(-4.0), 2),
        GraphScore(links, None, torch.tensor(-1.0), 1),
    ]
    score = AutoencoderScore((mu, mu, logvar), graphs, "posterior_sample")
    result = variational_objective(score, beta=0.25)
    expected_per_dimension = torch.tensor([[0.0, 0.0], [2.0, 1.0 - 0.5 * np.log(2)]])
    assert result.beta == 0.25
    torch.testing.assert_close(result.kl_per_dimension, expected_per_dimension)
    torch.testing.assert_close(result.kl, expected_per_dimension.sum(dim=1))
    torch.testing.assert_close(result.nll, torch.tensor([4.0, 1.0]).to(result.nll))
    torch.testing.assert_close(result.per_graph, result.nll + 0.25 * result.kl)
    expected_loss = (5.0 + 0.25 * (3 - 0.5 * np.log(2))) / 2
    torch.testing.assert_close(result.loss, result.loss.new_tensor(expected_loss))
    assert mean_graph_nll(score).item() == 2.5
    assert variational_objective(score).beta == 1
    result.loss.backward()
    assert mu.grad[1, 0].item() == 0.25
    assert logvar.grad[1, 1].item() == pytest.approx(0.0625)


def test_posterior_score_and_reconstruction_have_replayable_streams(vae_model_config, dataset):
    from QuantumGrav.models.causal_set_autoencoder import estimate_negative_elbo

    model = CausalSetAutoencoder.from_config(vae_model_config).eval()
    fixture = next(iter(DataLoader(Subset(dataset, [2, 7]), batch_size=2)))
    train_rng = torch.Generator().manual_seed(47)
    eval_rng = torch.Generator().manual_seed(48)
    replay_train = torch.Generator().manual_seed(47)
    replay_eval = torch.Generator().manual_seed(48)
    role = "posterior_sample"
    global_state = torch.get_rng_state()
    train_score = model.score(fixture, latent_mode=role, generator=train_rng)
    eval_samples = apply_autoencoder_reconstruction(model, fixture, latent_mode=role, generator=eval_rng)
    again = model.score(fixture, latent_mode=role, generator=train_rng)
    for expected in (train_score, again):
        replay = model.score(fixture, latent_mode=role, generator=replay_train)
        torch.testing.assert_close(replay.latent[0], expected.latent[0], rtol=0, atol=0)
        assert estimate_negative_elbo(replay, fixture) == estimate_negative_elbo(expected, fixture)
    assert not torch.equal(train_score.latent[0], again.latent[0])
    replay_samples = apply_autoencoder_reconstruction(model, fixture, latent_mode=role, generator=replay_eval)
    for (links, _, _), (expected, _, _) in zip(replay_samples, eval_samples, strict=True):
        assert torch.equal(links.to_dense(), expected.to_dense())
    assert torch.equal(eval_rng.get_state(), replay_eval.get_state())
    assert torch.equal(torch.get_rng_state(), global_state)

    initial = eval_rng.get_state()
    mean = model.score(fixture, latent_mode="posterior_mean", generator=eval_rng)
    repeat = model.score(fixture, latent_mode="posterior_mean")
    assert torch.equal(initial, eval_rng.get_state())
    assert mean.latent[0] is mean.latent[1]
    assert torch.equal(mean.latent[0], repeat.latent[0])
    assert evaluate_graph_nll(mean, fixture) == evaluate_graph_nll(repeat, fixture)
    with pytest.raises(ValueError, match="posterior-sampled score"):
        estimate_negative_elbo(mean, fixture)


def test_prior_draws_valid_covers_at_supplied_sizes(vae_model_config):
    model = CausalSetAutoencoder.from_config(vae_model_config).eval()
    counts = [1, 5, 6, 8]
    seed = 504
    kwargs = {"atom_count": counts, "latent_width": 4}
    generator = torch.Generator().manual_seed(seed)
    samples = model.generate_prior(**kwargs, generator=generator)
    replay_rng = torch.Generator().manual_seed(seed)
    latent = torch.randn((len(counts), 4), generator=replay_rng)
    replay = model.decoder(latent, atom_count=counts, generator=replay_rng)
    for count, (links, _, _), (expected, _, _) in zip(counts, samples, replay, strict=True):
        assert links.shape == (count, count)
        assert torch.equal(links.to_dense(), expected.to_dense())
    # The exact-cover scorer rejects both reversed and redundant links.
    scores = model.decoder.score(latent, [links.to_dense() for links, _, _ in samples])
    assert all(torch.isfinite(graph.log_prob) for graph in scores)
    assert torch.equal(generator.get_state(), replay_rng.get_state())


def test_public_vae_training_keeps_singleton_kl_and_nll_checkpoint(config, vae_model_config, dataset):
    from functools import partial

    from QuantumGrav.models.causal_set_autoencoder import (
        apply_posterior_mean_score,
        apply_posterior_sample_score,
        estimate_negative_elbo,
        train_variational_objective,
        variational_objective,
    )

    config["training"].update(num_epochs=1, beta=0.5)
    trainer = Trainer(
        config,
        train_variational_objective,
        apply_model=apply_posterior_sample_score,
        validator=DefaultValidator("cpu", evaluate_graph_nll, apply_posterior_mean_score),
    )
    train_loader, val_loader, _ = trainer.prepare_dataloaders(
        train_dataset=Subset(dataset, [0, 1]),
        val_dataset=Subset(dataset, [2, 3]),
        test_dataset=Subset(dataset, [4, 5]),
    )
    model = trainer.initialize_model()
    optimizer = trainer.initialize_optimizer()
    params = [model.latent.mu_head.bias, model.latent.logvar_head.bias]
    initial = [param.detach().clone() for param in params]
    score = apply_posterior_sample_score(model, next(iter(train_loader)))
    result = variational_objective(score, beta=0.5)
    assert result.nll.count_nonzero() == 0 and result.kl.min() > 0
    torch.testing.assert_close(train_variational_objective(score, None, trainer), result.loss)
    steps = []
    optimizer.register_step_post_hook(lambda *_: steps.append(trainer.epoch))
    history, validation = trainer.run_training(train_loader, val_loader)
    assert torch.isfinite(history).all() and np.isfinite(np.asarray(validation)).all()
    assert steps == [0] and trainer.best_epoch == 0
    assert all(not torch.equal(p, before) for p, before in zip(params, initial, strict=True))
    eval_generator = torch.Generator().manual_seed(7)
    estimate = DefaultEvaluator(
        "cpu", estimate_negative_elbo, partial(apply_posterior_sample_score, generator=eval_generator)
    )
    assert all(torch.isfinite(loss) for loss in estimate.evaluate(model, val_loader))


def test_reconstruction_manifest_subsets_preserve_evaluation_order(config, dataset):
    for section in ("validation", "testing"):
        config[section].pop("shuffle", None)
        config[section].pop("drop_last", None)
        config[section]["batch_size"] = 3
    trainer = Trainer(config, train_graph_nll, apply_model=apply_autoencoder_score)
    implicit = trainer.prepare_dataloaders(dataset, split=[0.6, 0.2, 0.2])
    assert [len(loader.dataset) for loader in implicit] == [6, 2, 2]
    manifest = create_reconstruction_split(dataset, seed=7, ratios=(0.6, 0.2, 0.2))
    train, validation, test = replay_reconstruction_split(dataset, manifest)
    _, val_loader, test_loader = trainer.prepare_dataloaders(
        train_dataset=train, val_dataset=validation, test_dataset=test,
    )
    for name, loader in (("validation", val_loader), ("test", test_loader)):
        for _ in range(2):
            assert [i for batch in loader for i in batch.sample_id] == manifest["splits"][name]

    for section in ("validation", "testing"):
        trainer.config[section].update(shuffle=True, drop_last=True)
    _, shuffled_validation, shuffled_test = trainer.prepare_dataloaders(
        train_dataset=train, val_dataset=validation, test_dataset=test,
    )
    for loader in (shuffled_validation, shuffled_test):
        assert isinstance(loader.sampler, torch.utils.data.RandomSampler)
        assert loader.drop_last


def test_two_linear_extensions_preserve_poset_and_condition_reconstruction_scores(config, tmp_path):
    path = tmp_path / "extensions.zarr"
    group = zarr.open_group(path, mode="w")
    group.attrs.update(
        schema="qg-reconstruction-padded-v1",
        matrix_orientation="source_row_destination_column",
    )
    permutation = np.array([0, 2, 1, 3])
    covers = np.zeros((4, 4), dtype=bool)
    covers[0, 2] = covers[2, 3] = True
    node_feature = np.array([2.0, 1.0, 4.0, 3.0])
    group.create_array("atomcount", data=np.array([4, 4]))
    group.create_array("link_matrix", data=np.stack((covers, covers[np.ix_(permutation, permutation)])))
    group.create_array("feature", data=np.stack((node_feature, node_feature[permutation])))
    dataset = ReconstructionDataset(
        [path], tmp_path, node_features=("feature",), encoder_connectivity="adjacency",
    )

    first, second = dataset
    batch = Batch.from_data_list([first, second])
    targets = batch_to_link_targets(batch)
    inverse = np.argsort(permutation)
    assert first.node_permutation.tolist() == second.node_permutation.tolist() == list(range(4))
    torch.testing.assert_close(first.x, second.x[inverse])
    assert not torch.equal(*targets)
    torch.testing.assert_close(targets[0], targets[1][np.ix_(inverse, inverse)])
    reachability = [_closure_and_covers(target.numpy())[0] for target in targets]
    np.testing.assert_array_equal(reachability[0], reachability[1][np.ix_(inverse, inverse)])
    encoder_relabeled = np.zeros_like(covers)
    encoder_relabeled[tuple(second.edge_index.numpy())] = True
    np.testing.assert_array_equal(reachability[0], encoder_relabeled[np.ix_(inverse, inverse)])

    torch.manual_seed(7)
    model = CausalSetAutoencoder.from_config(config["model"]).eval()
    evaluator = ReconstructionEvaluator("cpu", seed=7, rollouts_per_graph=3)
    with torch.inference_mode():
        score = model.score(batch)
        latent = score.latent[0]
        torch.testing.assert_close(latent[0], latent[1])
    first_report, second_report = [
        evaluator.evaluate(model, DataLoader(Subset(dataset, [i]), batch_size=1))
        for i in range(2)
    ]
    manifest = create_reconstruction_split(dataset, seed=7, ratios=(0.5, 0.5, 0), iso_max_size=4)
    isomorphism, = manifest["cross_fold_isomorphisms"]
    assert set(isomorphism["sample_ids"]) == {first.sample_id, second.sample_id}
    assert isomorphism["folds"] == ["train", "validation"]
    for report in (first_report, second_report):
        assert report["observed_prefix"]["conditioning"] == "input_linear_extension"
        assert report["free_reconstruction"]["model"]["overall"]["ordered_exact_cover_match"]["count"] == 3
    first_ordered_nll = first_report["observed_prefix"]["mean_graph_nll"]
    second_ordered_nll = second_report["observed_prefix"]["mean_graph_nll"]
    assert first_ordered_nll != pytest.approx(second_ordered_nll)


def test_feature_objective_and_split_reports(config, dataset):
    from copy import deepcopy
    from types import SimpleNamespace
    from QuantumGrav.models.causal_set_autoencoder import (
        train_variational_objective,
        variational_objective,
    )

    path, _ = dataset.map_index(0)
    store = zarr.open_group(path, mode="r+")
    target = np.full((len(dataset), 5), np.nan, dtype=np.float32)
    target[0, 0] = 3.0
    target[2, :3] = [4.0, np.nan, 6.0]
    store.create_array("measurement", data=target)
    dataset = ReconstructionDataset(
        [path], path.parent, supervised_features={"measurement": None},
    )
    links_only = CausalSetAutoencoder.from_config(config["model"])
    loader = DataLoader(Subset(dataset, [1, 2]), batch_size=2)
    evaluation = ReconstructionEvaluator("cpu", rollouts_per_graph=2)
    links_only_report = evaluation.evaluate(links_only, loader)
    assert links_only_report["observed_prefix"]["graph_count"] == 2
    assert "node_features" not in links_only_report

    decoder_settings = {
        "node_feature_decoder_type": torch.nn.Linear,
        "node_feature_decoder_args": [4, 1],
    }
    config["model"]["decoder"].update(decoder_settings)
    weight = 0.5
    config["training"].update(feature_loss_weight=weight, num_epochs=1)
    trainer = Trainer(config, train_graph_nll, apply_model=apply_autoencoder_score)
    model = trainer.initialize_model()
    optimizer = trainer.initialize_optimizer()
    head = model.decoder.node_feature_decoder
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    batch = Batch.from_data_list([dataset[0], dataset[1]])
    score = model(batch)
    assert all(graph.node_features.shape == (1, 1) for graph in score.graphs)
    torch.testing.assert_close(train_graph_nll(score, batch, trainer), torch.tensor(2.25))
    assert train_graph_nll(score, batch, SimpleNamespace(logger=trainer.logger)) is None
    masked_batch = Batch.from_data_list([dataset[1]])
    assert train_graph_nll(model(masked_batch), masked_batch, trainer) is None

    steps = []
    optimizer.register_step_post_hook(lambda *_: steps.append(trainer.epoch))
    trainer._run_train_epoch(
        model, optimizer, DataLoader(Subset(dataset, [0, 1]), batch_size=2),
    )
    assert steps == [0]
    for param in head.parameters():
        assert torch.isfinite(param.grad).all()
    assert head.bias.grad.abs().item() > 0
    assert model.decoder.parent_logit_mlp.weight.grad is None

    vae_config = deepcopy(config["model"])
    for name in ("mu", "logvar"):
        vae_config["latent"][f"{name}_head_type"] = torch.nn.Linear
        vae_config["latent"][f"{name}_head_args"] = [4, 4]
    vae = CausalSetAutoencoder.from_config(vae_config)
    score = vae(batch, latent_mode="posterior_sample")
    base = variational_objective(score)
    joint = variational_objective(score, batch=batch, feature_loss_weight=weight)
    torch.testing.assert_close(joint.nll, base.nll)
    torch.testing.assert_close(joint.kl, base.kl)
    assert joint.feature_mse[1].item() == 0
    torch.testing.assert_close(joint.loss, base.loss + weight * joint.feature_mse.mean())
    torch.testing.assert_close(train_variational_objective(score, batch, trainer), joint.loss)
    joint.loss.backward()
    for param in vae.decoder.node_feature_decoder.parameters():
        assert torch.isfinite(param.grad).all()

    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    report = evaluation.evaluate(model, loader, split="validation")
    assert evaluation.evaluate(model, loader)["node_features"] == report["node_features"]
    malformed = dataset[2]
    del malformed.feature_mask
    with pytest.raises(ValueError, match="requires feature_target and feature_mask"):
        evaluation.evaluate(model, DataLoader([malformed]))
    assert report["split"] == "validation"
    features = report["node_features"]
    assert features["correspondence"] == "ordered_target_row_to_generated_step"
    assert features["graph_count"] == 2 and features["supervised_scalar_count"] == 2
    assert features["teacher_forced_graph_mse"] == {"count": 1, "mean": 26.0, "std": 0.0}
    assert features["free_rollout_graph_mse"] == {"count": 2, "mean": 26.0, "std": 0.0}
    assert model(Batch.from_data_list([dataset[2]])).graphs[0].node_features.shape == (3, 1)


def test_supervised_columns_round_trip_in_run_config(config, dataset):
    path, _ = dataset.map_index(0)
    store = zarr.open_group(path, mode="r+")
    shape = (len(dataset), 5)
    store.create_array("z_column", data=np.full(shape, 9.0, dtype=np.float32))
    store.create_array("z_mask", data=np.ones(shape, dtype=bool))
    store.create_array("a_column", data=np.full(shape, 2.0, dtype=np.float32))
    columns = {"z_column": "z_mask", "a_column": None}
    dataset = ReconstructionDataset([path], path.parent, supervised_features=columns)
    trainer = Trainer(config, train_graph_nll, apply_model=apply_autoencoder_score)
    train = DataLoader(Subset(dataset, [0, 1]))
    validation = DataLoader(Subset(dataset, [2, 3]))
    trainer._record_reconstruction_data(train, validation)

    saved = yaml.load((trainer.data_path / "config.yaml").read_text(), Loader=get_loader())
    for split in ("training", "validation"):
        reloaded = saved["data"][split]["supervised_features"]
        assert list(reloaded.items()) == list(columns.items())
        replay = ReconstructionDataset([path], path.parent, supervised_features=reloaded)
        assert replay[0].feature_target.tolist() == [[9, 2]]
        assert replay[0].feature_mask.tolist() == [[True, True]]



def test_plain_early_stopping_uses_automatic_checkpoint_selection(config, dataset):
    config["training"]["num_epochs"] = 2
    trainer = Trainer(
        config, train_graph_nll, apply_autoencoder_score,
        early_stopping=lambda data: len(data) == 1,
        validator=DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score),
    )
    trainer.run_training(
        DataLoader(Subset(dataset, [2, 3]), batch_size=2),
        DataLoader(Subset(dataset, [4, 5, 6]), batch_size=2),
    )
    assert trainer.epoch == trainer.best_epoch == 0
    assert trainer.best_score == pytest.approx(trainer.validator.data[0][0])
    selection = yaml.safe_load(trainer.selection_path.read_text())
    assert selection == {"checkpoint": "model_checkpoints/model__0_current_best.pt"}
    selected = CausalSetAutoencoder.load(trainer.data_path / selection["checkpoint"])
    torch.testing.assert_close(selected.state_dict(), trainer.model.state_dict())


@pytest.mark.parametrize("dataset", [True], indirect=True)
@pytest.mark.parametrize("backend", ["gloo", "nccl"])
def test_distributed_reconstruction_matches_global_batch_and_validation(config, dataset, tmp_path, backend, monkeypatch):
    if backend == "gloo":
        if not torch.distributed.is_gloo_available():
            pytest.skip("PyTorch has no Gloo backend.")
        if sys.platform == "darwin" and "GLOO_SOCKET_IFNAME" not in os.environ:
            # Both workers are local. Avoid hostname/interface discovery on macOS.
            monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    if backend == "nccl" and (not torch.distributed.is_nccl_available() or torch.cuda.device_count() < 2):
        pytest.skip("This test needs two CUDA devices and NCCL.")
    config["training"]["num_epochs"] = 2
    config["parallel"] = {"world_size": 2}
    if backend == "nccl":
        config["training"]["device"] = "cuda:0"
    example = tmp_path / "covers.zarr"
    training_batches = [[0, 1], [1, 2, 3], [4, 10, 5]]
    validation_indices = [2, 1, 3, 5, 0]
    reference = Trainer(
        config, train_graph_nll, apply_autoencoder_score,
        validator=DefaultValidator(config["training"]["device"], evaluate_graph_nll, apply_autoencoder_score),
    )
    reference.run_training(
        DataLoader(dataset, batch_sampler=training_batches),
        DataLoader(Subset(dataset, validation_indices), batch_size=2),
    )
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from _distributed_reconstruction_worker import _run_distributed_reconstruction

    torch.multiprocessing.spawn(
        _run_distributed_reconstruction,
        args=(backend, config, example, tmp_path / "process-group", tmp_path),
        nprocs=2,
    )

    rank0 = torch.load(tmp_path / "rank-0.pt", weights_only=True)
    rank1 = torch.load(tmp_path / "rank-1.pt", weights_only=True)
    torch.testing.assert_close(rank0[:-1], rank1[:-1])
    assert rank0[-1] == rank1[-1]
    history, metrics, steps, best_score, best_epoch, run_path = rank0
    assert all(losses[0].item() == 0 for losses in history)
    assert steps == [0, 0, 1, 1]
    torch.testing.assert_close(torch.tensor(metrics), torch.tensor(reference.validator.data))
    assert best_score == pytest.approx(reference.best_score)
    assert best_epoch == reference.best_epoch
    run_path = Path(run_path)
    selection = yaml.safe_load((run_path / "selected_checkpoint.yaml").read_text())
    assert selection["checkpoint"] == f"model_checkpoints/model__{best_epoch}_current_best.pt"
    for filename in (selection["checkpoint"], "final_model_epoch=2.pt"):
        distributed = CausalSetAutoencoder.load(run_path / filename, device="cpu")
        single_process = CausalSetAutoencoder.load(reference.data_path / filename, device="cpu")
        torch.testing.assert_close(distributed.state_dict(), single_process.state_dict())
