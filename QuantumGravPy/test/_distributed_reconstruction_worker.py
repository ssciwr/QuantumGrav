from datetime import timedelta

import numpy as np
import optuna
import pytest
import torch
import yaml
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from QuantumGrav import DefaultTester, DefaultValidator, ReconstructionDataset, TrainerDDP
from QuantumGrav.models import CausalSetAutoencoder
from QuantumGrav.models.causal_set_autoencoder import (
    apply_autoencoder_score,
    evaluate_graph_nll,
    train_graph_nll,
)


class _PruneReconstructionTrial:
    def report(self, mean, epoch):
        assert np.isfinite(mean)
        assert epoch == 0

    def should_prune(self):
        return True


def _run_distributed_reconstruction(rank, backend, config, zarr_path, rendezvous, output):
    torch.set_num_threads(1)
    if backend == "nccl":
        torch.cuda.set_device(rank)
    torch.distributed.init_process_group(
        backend, init_method=f"file://{rendezvous}", rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        invalid_config = {
            **config,
            "training": {**config["training"], "path": zarr_path / "zarr.json"},
        }
        expected_error = FileExistsError if rank == 0 else RuntimeError
        with pytest.raises(expected_error, match="zarr.json"):
            TrainerDDP(rank, invalid_config, train_graph_nll, apply_autoencoder_score)

        dataset = ReconstructionDataset([zarr_path], zarr_path.parent)
        validator = DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score)
        trainer = TrainerDDP(rank, config, train_graph_nll, apply_autoencoder_score, validator=validator)
        _, validation, testing = trainer.prepare_dataloaders(
            train_dataset=dataset,
            val_dataset=Subset(dataset, [2, 1, 3, 5, 0]),
            test_dataset=Subset(dataset, [7, 9]),
        )
        batches = [[0], [1], [4, 10]] if rank == 0 else [[1], [2, 3], [5]]
        training = DataLoader(dataset, batch_sampler=batches)
        trainer.initialize_model()
        steps = []
        trainer.initialize_optimizer().register_step_post_hook(lambda *_: steps.append(trainer.epoch))
        history, metrics = trainer.run_training(training, validation)
        assert validator.graph_count == 5
        torch.save(
            (history, metrics, steps, trainer.best_score, trainer.best_epoch, str(trainer.data_path)),
            output / f"rank-{rank}.pt",
        )

        pruned = TrainerDDP(
            rank, config, train_graph_nll, apply_autoencoder_score,
            validator=DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score),
        )
        with pytest.raises(optuna.TrialPruned):
            pruned.run_training(training, validation, _PruneReconstructionTrial() if rank == 0 else None)
        assert pruned.epoch == 0

        stopped = TrainerDDP(
            rank, config, train_graph_nll, apply_autoencoder_score,
            early_stopping=lambda data: len(data) == 1,
            validator=DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score),
            tester=DefaultTester("cpu", evaluate_graph_nll, apply_autoencoder_score),
        )
        stopped_history, stopped_metrics = stopped.run_training(training, validation)
        assert stopped.epoch == 0
        assert len(stopped_history) == len(stopped_metrics) == 1
        assert (stopped.checkpoint_path / "model__0_early_stopping.pt").is_file()
        assert stopped.best_epoch == 0
        assert stopped.best_score == pytest.approx(stopped_metrics[0][0])
        selection = yaml.safe_load(stopped.selection_path.read_text())
        assert selection == {"checkpoint": "model_checkpoints/model__0_current_best.pt"}
        checkpoint = CausalSetAutoencoder.load(stopped.data_path / selection["checkpoint"])
        early_checkpoint = CausalSetAutoencoder.load(stopped.checkpoint_path / "model__0_early_stopping.pt")
        torch.testing.assert_close(checkpoint.state_dict(), early_checkpoint.state_dict())
        if rank == 0:
            assert len(stopped.run_test(testing)) == 1
    finally:
        torch.distributed.destroy_process_group()
