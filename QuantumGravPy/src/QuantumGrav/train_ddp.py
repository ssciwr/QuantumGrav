from typing import Callable, Any, Tuple
from collections.abc import Collection

import numpy as np
import os
from pathlib import Path

from .evaluate import DefaultValidator, DefaultTester
from .models.causal_set_autoencoder import (
    CausalSetAutoencoder, apply_autoencoder_score,
)
from . import train

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
import optuna


def initialize_ddp(
    rank: int,
    worldsize: int,
    master_addr: str = "localhost",
    master_port: str = "12345",
    backend: str = "nccl",
) -> None:
    """Initialize the distributed process group. This assumes one process per GPU.

    Args:
        rank (int): The rank of the current process.
        worldsize (int): The total number of processes.
        master_addr (str, optional): The address of the master process. Defaults to "localhost". This needs to be the ip of the master node if you are running on a cluster.
        master_port (str, optional): The port of the master process. Defaults to "12345". Choose a high port if you are running multiple jobs on the same machine to avoid conflicts. If running on a cluster, this should be the port that the master node is listening on.
        backend (str, optional): The backend to use for distributed training. Defaults to "nccl".

    Raises:
        RuntimeError: If the environment variables MASTER_ADDR and MASTER_PORT are already set.
    """
    if dist.is_initialized():
        raise RuntimeError("The distributed process group is already initialized.")
    else:
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = master_port
        dist.init_process_group(backend=backend, rank=rank, world_size=worldsize)


def cleanup_ddp() -> None:
    """Clean up the distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()
        os.environ.pop("MASTER_ADDR", None)
        os.environ.pop("MASTER_PORT", None)


class _ReconstructionLoss(torch.nn.Module):
    """Expose only the loss to DDP's unused-parameter traversal."""

    def __init__(self, model, trainer):
        super().__init__()
        self.model = model
        self.trainer = trainer
        # A local skip still needs a backward hook to complete the reducer pass.
        self.skip_anchor = torch.nn.Parameter(next(model.parameters()).new_zeros(()))

    def forward(self, data):
        if self.trainer.apply_model is None:
            score = self.model(data)
        else:
            score = self.trainer.apply_model(self.model, data)
        loss = self.trainer.criterion(score, data, self.trainer)
        return (self.skip_anchor * 0, False) if loss is None else (loss, True)


class TrainerDDP(train.Trainer):
    def __init__(
        self,
        rank: int,
        config: dict[str, Any],
        # training and evaluation functions
        criterion: Callable,
        apply_model: Callable | None = None,
        # training evaluation and reporting
        early_stopping: Callable[[Collection[Any] | torch.Tensor], bool] | None = None,
        validator: DefaultValidator | None = None,
        tester: DefaultTester | None = None,
    ):
        """Initialize the distributed data parallel (DDP) trainer.

        Args:
            rank (int): The rank of the current process.
            config (dict[str, Any]): The configuration dictionary.
            criterion (Callable): The loss function.
            apply_model (Callable | None, optional): The function to apply the model. Defaults to None.
            early_stopping (Callable[[list[dict[str, Any]]], bool] | None, optional): The early stopping function. Defaults to None.
            validator (DefaultValidator | None, optional): The validator for model evaluation. Defaults to None.
            tester (DefaultTester | None, optional): The tester for model testing. Defaults to None.

        Raises:
            ValueError: If the configuration is invalid.
        """
        if "parallel" not in config:
            raise ValueError("Configuration must contain 'parallel' section for DDP.")

        self.rank = rank
        self.world_size = config["parallel"]["world_size"]
        model_class = config.get("model", {}).get("model_class")
        reconstruction = model_class is not None and issubclass(model_class, CausalSetAutoencoder)
        if reconstruction and (
            not dist.is_initialized() or (rank, self.world_size) != (dist.get_rank(), dist.get_world_size())
        ):
            raise ValueError("Reconstruction TrainerDDP requires a matching initialized process group.")

        use_cuda = torch.cuda.is_available() and torch.device(config["training"]["device"]).type != "cpu"
        if use_cuda:
            torch.cuda.set_device(rank)
        local_device = torch.device(f"cuda:{rank}" if use_cuda else "cpu")

        startup = [None, None]
        if reconstruction and rank != 0:
            dist.broadcast_object_list(startup, src=0, device=local_device)
            _, error = startup
            if error is not None:
                raise RuntimeError(f"Rank zero could not initialize reconstruction training: {error}")
        try:
            super().__init__(
                config,
                criterion,
                apply_model,
                early_stopping,
                validator,
                tester,
                run_path=startup[0],
            )
        except Exception as error:
            if reconstruction and rank == 0:
                startup[1] = f"{type(error).__name__}: {error}"
                dist.broadcast_object_list(startup, src=0, device=local_device)
            raise
        if reconstruction and rank == 0:
            startup[0] = self.data_path
            dist.broadcast_object_list(startup, src=0, device=local_device)

        # Keep model initialization reproducible from the configured seed on rank zero.
        torch.manual_seed(self.seed + rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed + rank)

        self.device = local_device

        if reconstruction:
            for evaluator in (self.validator, self.tester):
                if evaluator is not None:
                    evaluator.device = self.device
                    if evaluator.apply_model is None:
                        evaluator.apply_model = self.apply_model or apply_autoencoder_score
        self.logger.info("Initialized DDP trainer")

    def initialize_model(self) -> DDP:
        """Place the configured model on the local device and wrap it for training."""
        if isinstance(self.model, DDP):
            return self.model
        model = super().initialize_model()
        if self.is_reconstruction_run:
            model = _ReconstructionLoss(model, self)

        device_ids = None if self.device.type == "cpu" else [self.device]
        output_device = None if device_ids is None else self.config["parallel"].get("output_device")
        self.model = DDP(
            model,
            device_ids=device_ids,
            output_device=output_device,
            find_unused_parameters=self.is_reconstruction_run or self.config["parallel"].get(
                "find_unused_parameters", False
            ),
        )
        return self.model

    def initialize_optimizer(self):
        if self.is_reconstruction_run and isinstance(self.model, DDP) and self.optimizer is None:
            wrapped_model = self.model
            self.model = wrapped_model.module.model
            try:
                return super().initialize_optimizer()
            finally:
                self.model = wrapped_model
        return super().initialize_optimizer()

    def prepare_dataloaders(
        self,
        dataset: Dataset | None = None,
        split: list[float] = [0.8, 0.1, 0.1],
        *,
        train_dataset: Dataset | None = None,
        val_dataset: Dataset | None = None,
        test_dataset: Dataset | None = None,
    ) -> Tuple[
        DataLoader,
        DataLoader,
        DataLoader,
    ]:
        """Prepare the data loaders for training, validation, and testing.

        Args:
            dataset (Dataset): The dataset to split.
            split (list[float], optional): The proportions for train/val/test split. Defaults to [0.8, 0.1, 0.1].
            train_dataset, val_dataset, test_dataset: Three precomputed splits, supplied together.

        Returns:
            Tuple[ DataLoader, DataLoader, DataLoader, ]: The data loaders for training, validation, and testing.
        """
        subsets = (train_dataset, val_dataset, test_dataset)
        if dataset is None and all(subset is not None for subset in subsets):
            self.train_dataset, self.val_dataset, self.test_dataset = subsets
        elif dataset is not None and all(subset is None for subset in subsets):
            if not np.isclose(np.sum(split), 1.0, rtol=1e-05, atol=1e-08, equal_nan=False):
                raise ValueError(f"Split ratios must sum to 1.0. Provided split: {split}")
            train_size = int(len(dataset) * split[0])
            val_size = int(len(dataset) * split[1])
            test_size = len(dataset) - train_size - val_size
            self.train_dataset, self.val_dataset, self.test_dataset = torch.utils.data.random_split(
                dataset, [train_size, val_size, test_size],
                generator=torch.Generator().manual_seed(self.seed),
            )
        else:
            raise ValueError("Provide either one dataset or all three explicit split datasets.")

        self.train_sampler = torch.utils.data.DistributedSampler(
            self.train_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=self.config["training"].get("shuffle", True),
            seed=self.seed,
        )

        if self.is_reconstruction_run:
            self.val_sampler = range(self.rank, len(self.val_dataset), self.world_size)
            # Trainer.run_test reads the shared selection and can run on rank zero alone.
            self.test_sampler = None
        else:
            self.val_sampler = torch.utils.data.DistributedSampler(
                self.val_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False,
            )
            self.test_sampler = torch.utils.data.DistributedSampler(
                self.test_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False,
            )

        # make the data loaders
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config["training"]["batch_size"],
            sampler=self.train_sampler,
            num_workers=self.config["training"].get("num_workers", 0),
            pin_memory=self.config["training"].get("pin_memory", True),
            drop_last=self.config["training"].get("drop_last", False),
            prefetch_factor=self.config["training"].get("prefetch_factor", None),
        )

        val_loader = DataLoader(
            self.val_dataset,
            sampler=self.val_sampler,
            batch_size=self.config["validation"]["batch_size"],
            num_workers=self.config["validation"].get("num_workers", 0),
            pin_memory=self.config["validation"].get("pin_memory", True),
            drop_last=not self.is_reconstruction_run and self.config["validation"].get("drop_last", False),
            prefetch_factor=self.config["validation"].get("prefetch_factor", None),
        )

        test_loader = DataLoader(
            self.test_dataset,
            sampler=self.test_sampler,
            batch_size=self.config["testing"]["batch_size"],
            num_workers=self.config["testing"].get("num_workers", 0),
            pin_memory=self.config["testing"].get("pin_memory", True),
            drop_last=self.config["testing"].get("drop_last", False),
            prefetch_factor=self.config["testing"].get("prefetch_factor", None),
        )
        self.logger.info(
            f"Data loaders prepared with splits: {split} and dataset sizes: {len(self.train_dataset)}, {len(self.val_dataset)}, {len(self.test_dataset)}"
        )
        return train_loader, val_loader, test_loader

    def _check_model_status(self, eval_data: list[Any] | torch.Tensor) -> bool:
        """Check the status of the model during evaluation.

        Args:
            eval_data (list[Any] | torch.Tensor): The evaluation data to check.

        Returns:
            bool: Whether the model training should stop.
        """
        should_stop = False
        if self.rank == 0:
            should_stop = super()._check_model_status(eval_data)
        return should_stop

    def save_checkpoint(self, name_addition: str = "") -> Path | None:
        """Save model checkpoint.

        Raises:
            ValueError: If the model is not initialized.
            ValueError: If the model configuration does not contain 'name'.
            ValueError: If the training configuration does not contain 'checkpoint_path'.
        """
        # TODO: check if this works really - it should save the best model that is there
        if self.rank != 0:
            return None
        if self.model is None:
            raise ValueError("Model must be initialized before saving checkpoint.")
        outpath = self.checkpoint_path / f"model_{name_addition}.pt"
        outpath.parent.mkdir(parents=True, exist_ok=True)
        if self.is_reconstruction_run:
            self._reconstruction_model().save(outpath)
        else:
            torch.save(self.model, outpath)
        self.latest_checkpoint = outpath
        return outpath

    def _reconstruction_model(self):
        return self.model.module.model if isinstance(self.model, DDP) else self.model

    def _run_train_epoch(self, model, optimizer, train_loader):
        if not self.is_reconstruction_run:
            return super()._run_train_epoch(model, optimizer, train_loader)

        losses = torch.zeros(len(train_loader), dtype=torch.float64, device=self.device)
        for index, batch in enumerate(train_loader):
            model.zero_grad(set_to_none=True)
            loss, active = model(batch.to(self.device))
            count = batch.num_graphs
            totals = torch.stack((
                loss.detach().to(torch.float64) * count,
                losses.new_tensor(count),
                losses.new_tensor(active),
            ))
            dist.all_reduce(totals)
            # DDP averages parameter gradients, so undo the world-size division.
            # A local zero-decision shard contributes zero loss and its graph count.
            (loss * (self.world_size * count / totals[1]).to(loss.dtype)).backward()
            if totals[2].item():
                optimizer.step()
            losses[index] = totals[0] / totals[1]
        return losses

    def _validate_reconstruction(self, val_loader):
        model = self._reconstruction_model()
        # DDP's per-forward buffer sync would deadlock when evaluation shards
        # have different lengths. Synchronize once, then evaluate the bare model.
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
        validation_result = self.validator.validate(model, val_loader)
        totals = self.validator.graph_moments(validation_result, self.device)
        dist.all_reduce(totals)
        if totals[2].item() == 0:
            raise ValueError("Distributed reconstruction validation requires at least one graph.")
        mean, sigma = self.validator.report_graph_moments(totals)

        if self.rank == 0 and self._uses_automatic_reconstruction_selection():
            self._select_reconstruction_score(mean)
        return mean, sigma

    def _run_reconstruction_training(self, train_loader, val_loader, trial):
        self.model = self.initialize_model()
        optimizer = self.initialize_optimizer()
        if optimizer is None:
            raise RuntimeError("The reconstruction optimizer could not be initialized.")
        steps = torch.tensor([len(train_loader), -len(train_loader)], device=self.device)
        dist.all_reduce(steps, op=dist.ReduceOp.MAX)
        if steps.sum().item():
            raise ValueError("Distributed reconstruction training loaders must have equal step counts.")
        if self.rank == 0:
            self._record_reconstruction_data(train_loader, val_loader)
        history = []
        for _ in range(self.config["training"]["num_epochs"]):
            self.model.train()
            set_epoch = getattr(train_loader.sampler, "set_epoch", None)
            if set_epoch is not None:
                set_epoch(self.epoch)
            losses = self._run_train_epoch(self.model, optimizer, train_loader)
            history.append(losses.cpu())
            mean = None
            if self.validator is not None:
                mean, _ = self._validate_reconstruction(val_loader)

            decision = [False, False, None, 0]
            if self.rank == 0:
                if mean is not None and trial is not None:
                    trial.report(mean, self.epoch)
                    decision[0] = trial.should_prune()
                if not decision[0]:
                    decision[1] = self._check_model_status(
                        self.validator.data if self.validator else history,
                    )
                decision[2:] = [self.best_score, self.best_epoch]
            dist.broadcast_object_list(decision, src=0, device=self.device)
            prune, stop, self.best_score, self.best_epoch = decision
            if prune:
                raise optuna.TrialPruned()
            if stop:
                break
            self.epoch += 1

        if self.rank == 0:
            outpath = self.data_path / f"final_model_epoch={self.epoch}.pt"
            self._reconstruction_model().save(outpath)
            if self.validator is None and not self.selection_path.exists():
                self.record_selected_checkpoint(outpath)
        dist.barrier()
        return history, self.validator.data if self.validator else []

    def run_training(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        trial: optuna.trial.Trial | None = None,
    ) -> Tuple[torch.Tensor | Collection[Any], torch.Tensor | Collection[Any]]:
        """
        Run the training loop for the distributed model. This will synchronize for validation. No testing is performed in this function. The model will only be checkpointed and early stopped on the 'rank' 0 process.

        Args:
            train_loader (DataLoader): The training data loader.
            val_loader (DataLoader): The validation data loader.
            trial (optuna.trial.Trial | None, optional): An Optuna trial for hyperparameter optimization.
                Defaults to None.

        Returns:
            Tuple[torch.Tensor | Collection[Any], torch.Tensor | Collection[Any]]: The training and validation results.
        """

        if self.is_reconstruction_run:
            return self._run_reconstruction_training(train_loader, val_loader, trial)

        self.model = self.initialize_model()
        self.optimizer = self.initialize_optimizer()

        num_epochs = self.config["training"]["num_epochs"]
        self.logger.info("Starting training process.")

        total_training_data = []
        all_training_data: list[Any] = [None for _ in range(self.world_size)]
        all_validation_data: list[Any] = [None for _ in range(self.world_size)]
        for _ in range(0, num_epochs):
            self.logger.info(f"  Current epoch: {self.epoch}/{num_epochs}")
            self.model.train()
            train_loader.sampler.set_epoch(self.epoch)
            epoch_data = self._run_train_epoch(self.model, self.optimizer, train_loader)
            total_training_data.append(epoch_data)

            # evaluation run on validation set
            should_prune = False
            self.model.eval()
            if self.validator is not None:
                validation_result = self.validator.validate(self.model, val_loader)
                if self.rank == 0:
                    self.validator.report(validation_result)

                    # integrate Optuna here for hyperparameter tuning
                    if trial is not None:
                        avg_sigma_loss = self.validator.data[self.epoch]
                        avg_loss = avg_sigma_loss[0]
                        trial.report(avg_loss, self.epoch)

                        should_prune = trial.should_prune()

            dist.barrier()  # Ensure all processes have completed the epoch before checking status
            should_stop = not should_prune and self._check_model_status(
                self.validator.data if self.validator else total_training_data,
            )
            decision = [should_prune, should_stop]
            dist.broadcast_object_list(decision, src=0, device=self.device)
            should_prune, should_stop = decision
            if should_prune:
                raise optuna.TrialPruned()
            if should_stop:
                break

            self.epoch += 1

        dist.barrier()
        dist.all_gather_object(all_training_data, total_training_data)
        dist.all_gather_object(
            all_validation_data, self.validator.data if self.validator else []
        )
        self.logger.info("Training process completed.")

        return all_training_data, all_validation_data