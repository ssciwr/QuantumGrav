"""Batch-aware composition and trainer adapters for causal-set reconstruction."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import yaml
from torch_geometric.data import Batch

from ..config_utils import dump_run_config, get_loader, write_run_file
from ..reconstruction_data import batch_to_link_targets
from .autoregressive_decoder import AutoregressiveDecoder, GraphScore
from .embedding_to_latent import GraphEmbeddingToLatent
from .gnn_block import GNNBlock


LatentOutput = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]


@dataclass(frozen=True)
class AutoencoderScore:
    """The latent tuple and decoder scores in the input graph order."""

    latent: LatentOutput
    graphs: list[GraphScore]


class CausalSetAutoencoder(torch.nn.Module):
    """Encode causal sets and score or sample their cover relations."""

    CONFIG_VERSION = 1
    SCORE_SEMANTICS = "exact-cover-set-v1"

    def __init__(
        self,
        encoder: GNNBlock,
        latent: GraphEmbeddingToLatent,
        decoder: AutoregressiveDecoder,
    ):
        super().__init__()
        self.encoder = encoder
        self.latent = latent
        self.decoder = decoder
        self._constructor_config = None

    @classmethod
    def versioned_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        """Validate or stamp a constructor config for the current model."""
        version = config.get("config_version", cls.CONFIG_VERSION)
        semantics = config.get("score_semantics", cls.SCORE_SEMANTICS)
        if type(version) is not int or version != cls.CONFIG_VERSION:
            raise ValueError(f"Unsupported causal-set autoencoder config version {version!r}.")
        if semantics != cls.SCORE_SEMANTICS:
            raise ValueError(f"Unsupported causal-set autoencoder score semantics {semantics!r}.")
        return {"config_version": version, "score_semantics": semantics, **config}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CausalSetAutoencoder":
        config = cls.versioned_config(config)
        model = cls(
            encoder=GNNBlock.from_config(config["encoder"]),
            latent=GraphEmbeddingToLatent.from_config(config["latent"]),
            decoder=AutoregressiveDecoder.from_config(config["decoder"]),
        )
        try:
            model._constructor_config = dump_run_config(config)
        except ValueError as exc:
            model._config_error = str(exc)
        return model

    def to_config(self) -> dict[str, Any]:
        """Return the versioned constructor settings for a reconstructible model."""
        if self._constructor_config is None:
            detail = getattr(self, "_config_error", "Use CausalSetAutoencoder.from_config.")
            raise ValueError(f"Cannot save this autoencoder architecture. {detail}")
        return yaml.load(self._constructor_config, Loader=get_loader())

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        batch: torch.Tensor | None = None,
    ) -> LatentOutput:
        return self.latent(self.encoder(x, edge_index), batch=batch)

    def score(self, batch: Batch) -> AutoencoderScore:
        """Teacher-force the observed links, independently of module mode."""
        targets = batch_to_link_targets(batch)
        latent = self.encode(batch.x, batch.edge_index, batch=batch.batch)
        return AutoencoderScore(latent, self.decoder.score(latent[0], targets))

    def forward(self, batch: Batch) -> AutoencoderScore:
        return self.score(batch)

    def reconstruct(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        batch: torch.Tensor | None = None,
        atom_count: int | Sequence[int],
    ) -> list[tuple[torch.Tensor, torch.Tensor | None, None]]:
        """In eval mode, sample covers at the supplied sizes using PyTorch RNG."""
        z, _, _ = self.encode(x, edge_index, batch=batch)
        return self.decoder(z, atom_count=atom_count)

    def save(self, path: str | Path) -> None:
        """Atomically save the tensor state and versioned YAML constructor settings."""
        path = Path(path)
        config = dump_run_config(self.to_config())
        state = self.state_dict()
        if any(
            not isinstance(key, str) or not isinstance(value, torch.Tensor)
            for key, value in state.items()
        ):
            raise ValueError("Autoencoder checkpoint state must map string keys to tensors.")
        checkpoint = {"config_yaml": config, "state_dict": state}
        write_run_file(path, lambda stream: torch.save(checkpoint, stream))

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> "CausalSetAutoencoder":
        """Reconstruct a versioned exact-cover model and strictly load its tensors."""
        path = Path(path)
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if (
            not isinstance(checkpoint, dict)
            or not isinstance(checkpoint.get("config_yaml"), str)
            or "state_dict" not in checkpoint
        ):
            raise ValueError(
                "Missing versioned autoencoder constructor settings. "
                "Legacy weights have unverified score semantics and cannot be loaded here."
            )
        saved_config = yaml.load(checkpoint["config_yaml"], Loader=get_loader())
        required = {"config_version", "score_semantics", "encoder", "latent", "decoder"}
        if not isinstance(saved_config, dict) or not required <= saved_config.keys():
            raise ValueError(f"Missing versioned constructor settings in {path}.")
        cls.versioned_config(saved_config)
        if config is not None:
            normalized = yaml.load(dump_run_config(cls.versioned_config(config)), Loader=get_loader())
            if any(normalized.get(key) != saved_config[key] for key in required):
                raise ValueError("Run config and checkpoint constructor settings differ.")

        def remap_devices(value):
            if isinstance(value, dict):
                return {
                    key: str(device) if key == "device" and item is not None else remap_devices(item)
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [remap_devices(item) for item in value]
            return value

        state = checkpoint["state_dict"]
        if not isinstance(state, dict) or any(
            not isinstance(key, str) or not isinstance(value, torch.Tensor)
            for key, value in state.items()
        ):
            raise ValueError("Autoencoder checkpoint must contain a tensor state dictionary.")
        model = cls.from_config(remap_devices(saved_config)).to(device)
        model.load_state_dict(state, strict=True, assign=True)
        # Keep the original constructor settings when saving a remapped model.
        model._constructor_config = dump_run_config(saved_config)
        return model


def apply_autoencoder_score(model: CausalSetAutoencoder, batch: Batch) -> AutoencoderScore:
    return model(batch)


def apply_autoencoder_reconstruction(model: CausalSetAutoencoder, batch: Batch):
    return model.reconstruct(
        batch.x,
        batch.edge_index,
        batch=batch.batch,
        atom_count=batch.ptr.diff().tolist(),
    )


def mean_graph_nll(score: AutoencoderScore) -> torch.Tensor:
    """Mean of the total link negative log likelihoods per graph."""
    return -torch.stack([graph.log_prob for graph in score.graphs]).mean()


def train_graph_nll(score: AutoencoderScore, batch: Batch, trainer) -> torch.Tensor | None:
    """Train a deterministic autoencoder on the total link NLL."""
    _, mu, logvar = score.latent
    if mu is not None or logvar is not None:
        raise ValueError("train_graph_nll requires a deterministic latent without VAE heads.")
    zero_decision_count = sum(graph.decision_count == 0 for graph in score.graphs)
    if zero_decision_count:
        trainer.logger.info(
            "Graphs with zero link decisions: %d/%d",
            zero_decision_count,
            len(score.graphs),
        )
    if zero_decision_count == len(score.graphs):
        return None
    return mean_graph_nll(score)


def evaluate_graph_nll(score: AutoencoderScore, batch: Batch) -> torch.Tensor:
    return mean_graph_nll(score)
