from collections.abc import Collection
from typing import Callable, Any, Tuple

import numpy as np
from pathlib import Path
import logging
import os
import tqdm
import yaml
from datetime import datetime

from .config_utils import dump_run_config, write_run_config
from .evaluate import DefaultValidator, DefaultTester
from .models.causal_set_autoencoder import CausalSetAutoencoder, evaluate_graph_nll
from .reconstruction_data import (
    MATRIX_ORIENTATION, RECONSTRUCTION_ORDERING, RECONSTRUCTION_SCHEMA, ReconstructionDataset,
)
from . import gnn_model

import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
import optuna


class Trainer:
    """Trainer class for training and evaluating GNN models."""

    def __init__(
        self,
        config: dict[str, Any],
        # training and evaluation functions
        criterion: Callable[[Any, Data, Any], torch.Tensor | None],
        apply_model: Callable | None = None,
        # training evaluation and reporting
        early_stopping: Callable[[Collection[Any] | torch.Tensor], bool] | None = None,
        validator: DefaultValidator | None = None,
        tester: DefaultTester | None = None,
        *,
        run_path: str | Path | None = None,
    ):
        """Initialize the trainer.

        Args:
            config (dict[str, Any]): The configuration dictionary.
            criterion (Callable): The loss function to use. Return None to skip an optimizer step.
            apply_model (Callable | None, optional): A function to apply the model. Defaults to None.
            early_stopping (Callable[[Collection[Any]], bool] | None, optional): A function for early stopping. Defaults to None.
            validator (DefaultValidator | None, optional): A validator for model evaluation. Defaults to None.
            tester (DefaultTester | None, optional): A tester for model evaluation. Defaults to None.
            run_path: Existing run directory for checkpoint loading and testing.

        Raises:
            ValueError: If the configuration is invalid.
        """
        if (
            all(x in config for x in ["training", "model", "validation", "testing"])
            is False
        ):
            raise ValueError(
                "Configuration must contain 'training', 'model', 'validation' and 'testing' sections."
            )

        self.config = dict(config)
        self.model_config = dict(config["model"])
        self.model_class = self.model_config.pop("model_class", gnn_model.GNNModel)
        self.is_reconstruction_run = issubclass(self.model_class, CausalSetAutoencoder)
        if self.is_reconstruction_run:
            self.model_config = self.model_class.versioned_config(self.model_config)
            self.config["model"] = {**self.model_config, "model_class": self.model_class}
            self.config["objective"] = criterion
            if apply_model is not None:
                self.config["apply_model"] = apply_model
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(config.get("log_level", logging.INFO))
        self.logger.info("Initializing Trainer instance")

        # functions for executing training and evaluation
        self.criterion = criterion
        self.apply_model = apply_model
        self.early_stopping = early_stopping
        self.seed = config["training"]["seed"]
        self.device = torch.device(config["training"]["device"])

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        # parameters for finding out which model is best
        self.best_score = None
        self.best_epoch = 0
        self.epoch = 0

        # date and time of run:
        run_date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if run_path is None:
            self.data_path = (
                Path(self.config["training"]["path"])
                / f"{config['model'].get('name', 'run')}_{run_date}"
            )
            if self.is_reconstruction_run:
                # A run created in the same second must not inherit another's selection.
                self.data_path.parent.mkdir(parents=True, exist_ok=True)
                stem = self.data_path
                suffix = 0
                while True:
                    try:
                        self.data_path.mkdir()
                        break
                    except FileExistsError:
                        suffix += 1
                        self.data_path = stem.with_name(f"{stem.name}_{suffix}")
            else:
                self.data_path.mkdir(parents=True, exist_ok=True)
        else:
            self.data_path = Path(run_path)
            if not (self.data_path / "config.yaml").is_file():
                raise FileNotFoundError(f"No saved run config in {self.data_path}.")
        self.logger.info(f"Data path set to: {self.data_path}")

        self.checkpoint_path = self.data_path / "model_checkpoints"
        self.selection_path = self.data_path / "selected_checkpoint.yaml"
        self.checkpoint_at = config["training"].get("checkpoint_at", None)
        self.latest_checkpoint = None
        # training and evaluation functions
        self.validator = validator
        self.tester = tester
        self.model = None
        self.optimizer = None

        if run_path is None:
            self._write_run_config()

        self.logger.info("Trainer initialized")
        self.logger.debug(f"Configuration: {self.config}")

    def _write_run_config(self) -> None:
        try:
            contents = dump_run_config(self.config)
        except ValueError:
            if self.is_reconstruction_run:
                raise
            # Keep supporting legacy GNN configs that contain Python objects.
            contents = yaml.dump(self.config)
        write_run_config(self.data_path / "config.yaml", contents)

    def _record_reconstruction_data(self, train_loader, val_loader) -> None:
        data_configs = dict(self.config.get("data", {}))
        for split, loader in (("training", train_loader), ("validation", val_loader)):
            dataset = getattr(loader, "dataset", None)
            while isinstance(dataset, torch.utils.data.Subset):
                dataset = dataset.dataset
            if isinstance(dataset, ReconstructionDataset):
                data_configs[split] = {
                    "dataset_class": ReconstructionDataset,
                    "schema": RECONSTRUCTION_SCHEMA,
                    "matrix_orientation": MATRIX_ORIENTATION,
                    "ordering": RECONSTRUCTION_ORDERING,
                    "target": "cover-links",
                    "node_features": list(dataset.node_features),
                    "encoder_connectivity": dataset.encoder_connectivity,
                    "float_type": dataset.float_type,
                }
                if dataset.supervised_features:
                    data_configs[split]["supervised_features"] = dict(dataset.supervised_features)
        self.config["data"] = data_configs
        self._write_run_config()

    def record_selected_checkpoint(self, path: str | Path) -> None:
        """Persist an explicit model selection relative to the run directory."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Selected checkpoint does not exist: {path}")
        selection = {"checkpoint": os.path.relpath(path, self.data_path)}
        write_run_config(self.selection_path, dump_run_config(selection))

    def _load_model(self, path: Path) -> None:
        self.model = self.model_class.load(path, self.model_config, device=self.device)
        # Replacing the model invalidates any optimizer tied to the old parameters.
        self.optimizer = None

    def _uses_automatic_reconstruction_selection(self) -> bool:
        return (
            getattr(self.validator, "criterion", None) is evaluate_graph_nll
            and not hasattr(self.early_stopping, "found_better_model")
            and not hasattr(self.early_stopping, "best_checkpoint_path")
        )

    def _select_reconstruction_checkpoint(self, validation_result) -> None:
        if not self._uses_automatic_reconstruction_selection():
            return

        counts = self.validator.batch_graph_counts
        if not counts:
            return
        if isinstance(self.validator, DefaultValidator):
            total, _, count = self.validator.graph_moments(validation_result, self.device).tolist()
        else:
            total = sum(
                float(loss) * count for loss, count in zip(validation_result, counts, strict=True)
            )
            count = sum(counts)
        self._select_reconstruction_score(total / count)

    def _select_reconstruction_score(self, mean_nll: float) -> None:
        if np.isfinite(mean_nll) and (self.best_score is None or mean_nll < self.best_score):
            path = self.save_checkpoint(name_addition=f"_{self.epoch}_current_best")
            self.record_selected_checkpoint(path)
            self.best_score = mean_nll
            self.best_epoch = self.epoch

    def initialize_model(self) -> Any:
        """Initialize the model for training.

        Returns:
            Any: The initialized model.
        """
        if self.model is not None:
            return self.model
        model = self.model_class.from_config(self.model_config)
        model = model.to(self.device)
        self.model = model
        self.logger.info("Model initialized to device: {}".format(self.device))
        return self.model

    def initialize_optimizer(self) -> torch.optim.Optimizer | None:
        """Initialize the optimizer for training.

        Raises:
            RuntimeError: If the model is not initialized.

        Returns:
            torch.optim.Optimizer: The initialized optimizer.
        """

        if self.model is None:
            raise RuntimeError(
                "Model must be initialized before initializing optimizer."
            )

        if self.optimizer is not None:
            return self.optimizer

        try:
            lr = self.config["training"].get("learning_rate", 0.001)
            weight_decay = self.config["training"].get("weight_decay", 0.0001)
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )
            self.optimizer = optimizer
            self.logger.info(
                f"Optimizer initialized with learning rate: {lr} and weight decay: {weight_decay}"
            )
        except Exception as e:
            self.logger.error(f"Error initializing optimizer: {e}")
        return self.optimizer

    def prepare_dataloaders(
        self,
        dataset: Dataset | None = None,
        split: list[float] = [0.8, 0.1, 0.1],
        train_dataset: torch.utils.data.Subset | None = None,
        val_dataset: torch.utils.data.Subset | None = None,
        test_dataset: torch.utils.data.Subset | None = None,
        training_sampler: torch.utils.data.Sampler | None = None,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Prepare the data loaders for training, validation, and testing.

        Args:
            dataset (Dataset): The dataset to prepare.
            split (list[float], optional): The split ratios for training, validation, and test sets. Defaults to [0.8, 0.1, 0.1].
            training_sampler (torch.utils.data.Sampler, optional): The sampler for the training data loader. Defaults to None.

        Returns:
            Tuple[DataLoader, DataLoader, DataLoader]: The data loaders for training, validation, and testing.
        """

        if (
            dataset is not None
            and train_dataset is None
            and val_dataset is None
            and test_dataset is None
        ):
            train_size = int(len(dataset) * split[0])
            val_size = int(len(dataset) * split[1])
            test_size = len(dataset) - train_size - val_size

            if not np.isclose(
                np.sum(split), 1.0, rtol=1e-05, atol=1e-08, equal_nan=False
            ):
                raise ValueError(
                    f"Split ratios must sum to 1.0. Provided split: {split}"
                )

            self.train_dataset, self.val_dataset, self.test_dataset = (
                torch.utils.data.random_split(
                    dataset, [train_size, val_size, test_size]
                )
            )
        else:
            self.train_dataset, self.val_dataset, self.test_dataset = (
                train_dataset,
                val_dataset,
                test_dataset,
            )

        train_loader = DataLoader(
            self.train_dataset,  # type: ignore
            batch_size=self.config["training"]["batch_size"],
            num_workers=self.config["training"].get("num_workers", 0),
            pin_memory=self.config["training"].get("pin_memory", True),
            drop_last=self.config["training"].get("drop_last", False),
            prefetch_factor=self.config["training"].get("prefetch_factor", None),
            shuffle=self.config["training"].get("shuffle", True),
            sampler=training_sampler,
        )

        val_loader = DataLoader(
            self.val_dataset,  # type: ignore
            batch_size=self.config["validation"]["batch_size"],
            num_workers=self.config["validation"].get("num_workers", 0),
            pin_memory=self.config["validation"].get("pin_memory", True),
            drop_last=self.config["validation"].get("drop_last", False),
            prefetch_factor=self.config["validation"].get("prefetch_factor", None),
            shuffle=self.config["validation"].get("shuffle", not self.is_reconstruction_run),
        )

        test_loader = DataLoader(
            self.test_dataset,  # type: ignore
            batch_size=self.config["testing"]["batch_size"],
            num_workers=self.config["testing"].get("num_workers", 0),
            pin_memory=self.config["testing"].get("pin_memory", True),
            drop_last=self.config["testing"].get("drop_last", False),
            prefetch_factor=self.config["testing"].get("prefetch_factor", None),
            shuffle=self.config["testing"].get("shuffle", not self.is_reconstruction_run),
        )

        if dataset is not None:
            self.logger.info(
                f"Data loaders prepared with splits: {split} and dataset sizes: {len(self.train_dataset)}, {len(self.val_dataset)}, {len(self.test_dataset)}"
            )
        else:
            self.logger.info(
                f"Data loaders prepared with dataset sizes: {len(self.train_dataset)}, {len(self.val_dataset)}, {len(self.test_dataset)}"
            )
        return train_loader, val_loader, test_loader

    # training helper functions
    def _evaluate_batch(
        self,
        model: torch.nn.Module,
        data: Data,
    ) -> Any:
        """Evaluate a single batch of data using the model.

        Args:
            model (torch.nn.Module): The model to evaluate.
            data (Data): The input data for the model.

        Returns:
            Any: The output of the model.
        """
        self.logger.debug(f"  Evaluating batch on device: {self.device}")
        if self.apply_model:
            outputs = self.apply_model(model, data)
        else:
            outputs = model(data.x, data.edge_index, data.batch)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return outputs

    def _run_train_epoch(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
    ) -> torch.Tensor:
        """Run a single training epoch.

        Args:
            model (torch.nn.Module): The model to train.
            optimizer (torch.optim.Optimizer): The optimizer for the model.
            train_loader (DataLoader): The data loader for the training set.
        Raises:
            RuntimeError: If the model is not initialized.
            RuntimeError: If the optimizer is not initialized.

        Returns:
            torch.Tensor: The training loss for each batch stored in a torch.Tensor
        """

        if model is None:
            raise RuntimeError("Model must be initialized before training.")

        if optimizer is None:
            raise RuntimeError("Optimizer must be initialized before training.")

        losses = torch.zeros(len(train_loader), dtype=torch.float32, device=self.device)
        self.logger.info(f"  Starting training epoch {self.epoch}")
        skipped_batches = 0
        for i, batch in enumerate(
            tqdm.tqdm(train_loader, desc=f"Training Epoch {self.epoch}")
        ):
            self.logger.debug(f"    Moving batch {i} to device: {self.device}")
            optimizer.zero_grad()

            data = batch.to(self.device)
            outputs = self._evaluate_batch(model, data)

            self.logger.debug("    Computing loss")
            loss = self.criterion(outputs, data, self)

            if loss is None:
                skipped_batches += 1
                continue

            self.logger.debug(f"    Backpropagating loss: {loss.item()}")
            loss.backward()

            optimizer.step()

            losses[i] = loss.detach()

        if skipped_batches:
            self.logger.info("Skipped optimizer updates for %d batches.", skipped_batches)
        return losses

    def _check_model_status(self, eval_data: list[Any] | torch.Tensor) -> bool:
        """Check the status of the model during training.

        Args:
            eval_data (list[Any]): The evaluation data from the training epoch.

        Returns:
            bool: Whether the training should stop early.
        """
        if (
            self.checkpoint_at is not None
            and self.epoch % self.checkpoint_at == 0
            and self.epoch > 0
        ):
            self.save_checkpoint()

        if self.early_stopping is not None:
            should_stop = self.early_stopping(eval_data)
            if self.is_reconstruction_run and self.validator is not None:
                explicit_path = getattr(self.early_stopping, "best_checkpoint_path", None)
                if explicit_path is not None:
                    self.record_selected_checkpoint(explicit_path)
                elif getattr(self.early_stopping, "found_better_model", False):
                    path = self.save_checkpoint(name_addition=f"_{self.epoch}_current_best")
                    self.record_selected_checkpoint(path)
            if should_stop:
                self.logger.debug(f"Early stopping at epoch {self.epoch}.")
                self.save_checkpoint(name_addition=f"_{self.epoch}_early_stopping")
                return True

            if not self.is_reconstruction_run and self.early_stopping.found_better_model:
                self.logger.debug(f"Found better model at epoch {self.epoch}.")
                self.save_checkpoint(name_addition=f"_{self.epoch}_current_best")
                # not returning true because this is not the end of training

        return False

    def run_training(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        trial: optuna.trial.Trial | None = None,
    ) -> Tuple[torch.Tensor | Collection[Any], torch.Tensor | Collection[Any]]:
        """Run the training process.

        Args:
            train_loader (DataLoader): The data loader for the training set.
            val_loader (DataLoader): The data loader for the validation set.
            trial (optuna.trial.Trial | None, optional): An Optuna trial
                for hyperparameter tuning. Defaults to None.

        Returns:
            Tuple[torch.Tensor | Collection[Any], torch.Tensor | Collection[Any]]: The training and validation results.
        """
        self.logger.info("Starting training process.")
        # training loop
        num_epochs = self.config["training"]["num_epochs"]

        self.model = self.initialize_model()
        if self.is_reconstruction_run:
            self._record_reconstruction_data(train_loader, val_loader)

        optimizer = self.initialize_optimizer()

        if optimizer is None:
            raise AttributeError(
                "Error, optimizer must be successfully initialized before running training"
            )

        total_training_data = torch.zeros(num_epochs, 2, dtype=torch.float32)

        for epoch in range(0, num_epochs):
            self.logger.info(f"  Current epoch: {self.epoch}/{num_epochs}")
            self.model.train()

            epoch_data = self._run_train_epoch(self.model, optimizer, train_loader)

            # collect mean and std for each epoch
            total_training_data[epoch, :] = torch.Tensor(
                [
                    epoch_data.mean().item(),
                    epoch_data.std(unbiased=epoch_data.numel() > 1).item(),
                ]
            )

            self.logger.info(
                f"  Completed epoch {epoch}. training loss: {total_training_data[epoch, 0]:.8f} +/- {total_training_data[epoch, 1]:.8f}."
            )

            # evaluation run on validation set
            if self.validator is not None:
                validation_result = self.validator.validate(self.model, val_loader)
                if self.is_reconstruction_run:
                    self._select_reconstruction_checkpoint(validation_result)
                if (
                    self.is_reconstruction_run
                    and isinstance(self.validator, DefaultValidator)
                    and self.validator.criterion is evaluate_graph_nll
                    and self.validator.batch_graph_counts
                ):
                    self.validator.report_graph_moments(
                        self.validator.graph_moments(validation_result, self.device)
                    )
                else:
                    self.validator.report(validation_result)

                # integrate Optuna here for hyperparameter tuning
                if trial is not None:
                    avg_sigma_loss = self.validator.data[self.epoch]
                    avg_loss = avg_sigma_loss[0]
                    trial.report(avg_loss, self.epoch)

                    # Handle pruning based on the intermediate value.
                    if trial.should_prune():
                        raise optuna.exceptions.TrialPruned()

            should_stop = self._check_model_status(
                self.validator.data if self.validator else total_training_data,
            )
            if should_stop:
                self.logger.info("Stopping training early.")
                break
            self.epoch += 1

        self.logger.info("Training process completed.")
        self.logger.info("Saving model")

        outpath = self.data_path / f"final_model_epoch={self.epoch}.pt"
        self.model.save(outpath)
        if self.is_reconstruction_run and self.validator is None and not self.selection_path.exists():
            self.record_selected_checkpoint(outpath)

        return total_training_data, self.validator.data if self.validator else []

    def run_test(
        self, test_loader: DataLoader, model_name_addition: str = "current_best.pt"
    ) -> Collection[Any]:
        """Run testing phase.

        Args:
            test_loader (DataLoader): The data loader for the test set.
            model_name_addition (str): Filename filter for legacy GNN runs. Reconstruction
                runs use their persisted checkpoint selection.
        Raises:
            RuntimeError: If the model is not initialized.
            RuntimeError: If the test data is not available.

        Returns:
            Collection[Any]: A collection of test results that can be scalars, tensors, lists, dictionaries or any other data type that the tester might return.
        """
        self.logger.info("Starting testing process.")
        if self.is_reconstruction_run:
            if not self.selection_path.is_file():
                raise RuntimeError(
                    f"No selected reconstruction checkpoint recorded in {self.data_path}. "
                    "Use evaluate_graph_nll for validation or record an explicit checkpoint."
                )
            selection = yaml.safe_load(self.selection_path.read_text())
            if not isinstance(selection, dict) or not isinstance(selection.get("checkpoint"), str):
                raise ValueError(f"Invalid reconstruction checkpoint selection in {self.selection_path}.")
            selected = self.data_path / selection["checkpoint"]
        else:
            saved_models = [
                f
                for f in Path(self.checkpoint_path).iterdir()
                if f.is_file() and model_name_addition in str(f)
            ]
            if not saved_models:
                raise RuntimeError(
                    f"No model with the name addition '{model_name_addition}' found, did training work?"
                )
            selected = max(saved_models, key=lambda f: f.stat().st_mtime)

        self.logger.info("Loading selected model: %s", selected)
        self._load_model(selected)
        self.model.eval()
        if self.tester is None:
            raise RuntimeError("Tester must be initialized before testing.")
        test_result = self.tester.test(self.model, test_loader)
        self.tester.report(test_result)
        self.logger.info("Testing process completed.")
        self.save_checkpoint(name_addition="best_model_found")
        return self.tester.data

    def save_checkpoint(self, name_addition: str = "") -> Path:
        """Save model checkpoint.

        Raises:
            ValueError: If the model is not initialized.
            ValueError: If the model configuration does not contain 'name'.
            ValueError: If the training configuration does not contain 'checkpoint_path'.
        """
        if self.model is None:
            raise ValueError("Model must be initialized before saving checkpoint.")

        self.logger.info(
            f"Saving checkpoint for model at epoch {self.epoch} to {self.checkpoint_path}"
        )
        outpath = self.checkpoint_path / f"model_{name_addition}.pt"

        if outpath.exists() is False:
            outpath.parent.mkdir(parents=True, exist_ok=True)
            self.logger.debug(f"Created directory {outpath.parent} for checkpoint.")

        self.model.save(outpath)
        self.latest_checkpoint = outpath
        return outpath

    def load_checkpoint(self, name_addition: str = "") -> None:
        """Load model checkpoint to the device given

        Args:
            name_addition (str): An optional string to append to the checkpoint filename.

        Raises:
            RuntimeError: If the model is not initialized.
        """

        if not self.is_reconstruction_run and self.model is None:
            raise RuntimeError("Model must be initialized before loading checkpoint.")

        if Path(self.checkpoint_path).exists() is False:
            raise RuntimeError("Checkpoint path does not exist.")

        self.logger.info(
            "available checkpoints: %s", list(Path(self.checkpoint_path).iterdir())
        )

        loadpath = Path(self.checkpoint_path) / f"model_{name_addition}.pt"

        if not loadpath.exists():
            raise FileNotFoundError(f"Checkpoint file {loadpath} does not exist.")

        self._load_model(loadpath)
