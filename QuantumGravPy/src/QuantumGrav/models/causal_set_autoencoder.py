"""Batch-aware composition and trainer adapters for causal-set reconstruction."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Sequence

import torch
import yaml
from torch_geometric.data import Batch

from ..config_utils import dump_run_config, get_loader, write_run_file
from ..reconstruction_data import batch_to_link_targets
from .autoregressive_decoder import AutoregressiveDecoder, GraphScore
from .embedding_to_latent import (
    GraphEmbeddingToLatent,
    LatentMode,
    _require_finite,
    posterior_kl_per_dimension,
)
from .gnn_block import GNNBlock


LatentOutput = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]


@dataclass(frozen=True)
class AutoencoderScore:
    """The latent tuple and decoder scores in the input graph order."""

    latent: LatentOutput
    graphs: list[GraphScore]
    latent_mode: LatentMode = "deterministic"


@dataclass(frozen=True)
class VariationalObjective:
    """One posterior-sampled objective and its unreduced diagnostics."""

    nll: torch.Tensor
    kl: torch.Tensor
    kl_per_dimension: torch.Tensor
    posterior_mean: torch.Tensor
    beta: float
    per_graph: torch.Tensor
    loss: torch.Tensor
    feature_mse: torch.Tensor | None = None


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
        latent_mode: LatentMode | None = None,
        generator: torch.Generator | None = None,
    ) -> LatentOutput:
        return self.latent(
            self.encoder(x, edge_index),
            batch=batch,
            latent_mode=latent_mode,
            generator=generator,
        )

    def _decoder_latent(self, z: torch.Tensor) -> torch.Tensor:
        # Sampling stays at least float32 even if the decoder has low-precision weights.
        dtype = self.decoder.node_updater.gru.weight_ih.dtype
        if z.dtype == torch.float32 and dtype in (torch.float16, torch.bfloat16):
            z = z.to(dtype)
            _require_finite(z, "Decoder latent")
        return z

    def score(
        self,
        batch: Batch,
        *,
        latent_mode: LatentMode | None = None,
        generator: torch.Generator | None = None,
    ) -> AutoencoderScore:
        """Teacher-force the observed links with the requested latent policy."""
        latent_mode = self.latent.resolve_latent_mode(latent_mode)
        targets = batch_to_link_targets(batch)
        latent = self.encode(
            batch.x, batch.edge_index, batch=batch.batch,
            latent_mode=latent_mode, generator=generator,
        )
        z = latent[0] if latent_mode == "deterministic" else self._decoder_latent(latent[0])
        return AutoencoderScore(latent, self.decoder.score(z, targets), latent_mode)

    def forward(
        self,
        batch: Batch,
        *,
        latent_mode: LatentMode | None = None,
        generator: torch.Generator | None = None,
    ) -> AutoencoderScore:
        return self.score(batch, latent_mode=latent_mode, generator=generator)

    def reconstruct(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        batch: torch.Tensor | None = None,
        atom_count: int | Sequence[int],
        latent_mode: LatentMode | None = None,
        generator: torch.Generator | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None, None]]:
        """In eval mode, sample covers at supplied sizes from encoded latents."""
        z, mu, _ = self.encode(
            x, edge_index, batch=batch, latent_mode=latent_mode, generator=generator,
        )
        if mu is not None:
            z = self._decoder_latent(z)
        return self.decoder(z, atom_count=atom_count, generator=generator)

    def generate_prior(
        self,
        *,
        atom_count: int | Sequence[int],
        latent_width: int,
        generator: torch.Generator | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None, None]]:
        """Sample one standard-normal latent and a cover graph per supplied size."""
        self.latent.resolve_latent_mode("posterior_sample")
        if self.decoder.training:
            raise ValueError("Prior generation requires eval() mode.")
        if isinstance(latent_width, bool) or not isinstance(latent_width, Integral) or latent_width <= 0:
            raise ValueError("latent_width must be a positive integer.")
        counts = tuple(atom_count) if isinstance(atom_count, Sequence) else (atom_count,)
        if not counts or any(
            isinstance(count, bool) or not isinstance(count, Integral) or count <= 0
            for count in counts
        ):
            raise ValueError("atom_count must supply at least one positive integer size.")
        reference = self.decoder.node_updater.gru.weight_ih
        dtype = torch.promote_types(torch.float32, reference.dtype)
        z = torch.randn(
            (len(counts), int(latent_width)), device=reference.device, dtype=dtype,
            generator=generator,
        )
        return self.decoder(self._decoder_latent(z), atom_count=counts, generator=generator)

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


def apply_posterior_sample_score(
    model: CausalSetAutoencoder, batch: Batch, *, generator: torch.Generator | None = None
) -> AutoencoderScore:
    """Apply the VAE with explicit posterior sampling for training or evaluation."""
    return model(batch, latent_mode="posterior_sample", generator=generator)


def apply_posterior_mean_score(model: CausalSetAutoencoder, batch: Batch) -> AutoencoderScore:
    """Score observed covers using the posterior mean in evaluation."""
    return model(batch, latent_mode="posterior_mean")


def apply_autoencoder_reconstruction(
    model: CausalSetAutoencoder,
    batch: Batch,
    *,
    latent_mode: LatentMode | None = None,
    generator: torch.Generator | None = None,
):
    return model.reconstruct(
        batch.x,
        batch.edge_index,
        batch=batch.batch,
        atom_count=batch.ptr.diff().tolist(),
        latent_mode=latent_mode,
        generator=generator,
    )


def mean_graph_nll(score: AutoencoderScore) -> torch.Tensor:
    """Mean of the total link negative log likelihoods per graph."""
    return -torch.stack([graph.log_prob for graph in score.graphs]).mean()


def masked_feature_mse(
    prediction: torch.Tensor | None,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor | None:
    """Return one graph's MSE, or None when no scalars are supervised."""
    if not isinstance(target, torch.Tensor) or target.ndim != 2 or not target.is_floating_point():
        raise ValueError("feature_target must be a floating-point matrix of node rows and columns.")
    if not isinstance(mask, torch.Tensor) or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("feature_mask must be Boolean with the same shape as feature_target.")
    if prediction is None or prediction.shape != target.shape or not prediction.is_floating_point():
        raise ValueError(
            "Configure a real-valued node_feature_decoder with one output per supervised column."
        )
    if not mask.any():
        return None
    dtype = torch.promote_types(torch.float32, torch.promote_types(prediction.dtype, target.dtype))
    residual = prediction[mask].to(dtype) - target[mask].to(dtype)
    mse = residual.square().mean()
    _require_finite(mse, "Masked node feature MSE")
    return mse


def _feature_weight(weight: float) -> float:
    if isinstance(weight, bool) or not isinstance(weight, Real) or not isfinite(weight) or weight < 0:
        raise ValueError("feature_loss_weight must be finite and nonnegative.")
    return float(weight)


def _batch_feature_mse(score: AutoencoderScore, batch: Batch) -> torch.Tensor | None:
    target, mask = getattr(batch, "feature_target", None), getattr(batch, "feature_mask", None)
    if target is None or mask is None:
        raise ValueError("A positive feature_loss_weight requires dataset supervised_features.")
    sizes = batch.ptr.diff().tolist()
    per_graph = [
        masked_feature_mse(graph.node_features, target_rows, mask_rows)
        for graph, target_rows, mask_rows in zip(
            score.graphs, target.split(sizes), mask.split(sizes), strict=True,
        )
    ]
    reference = next((value for value in per_graph if value is not None), None)
    if reference is None:
        return None
    return torch.stack([
        reference.new_zeros(()) if value is None else value for value in per_graph
    ])


def train_graph_nll(score: AutoencoderScore, batch: Batch, trainer) -> torch.Tensor | None:
    """Train on mean graph link NLL and optional masked feature MSE."""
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
    weight = _feature_weight(getattr(trainer, "config", {}).get("training", {}).get(
        "feature_loss_weight", 0.0,
    ))
    features = _batch_feature_mse(score, batch) if weight else None
    if zero_decision_count == len(score.graphs) and features is None:
        return None
    nll = mean_graph_nll(score)
    return nll if features is None else nll + weight * features.mean()


def evaluate_graph_nll(score: AutoencoderScore, batch: Batch) -> torch.Tensor:
    return mean_graph_nll(score)


def variational_objective(
    score: AutoencoderScore,
    *,
    beta: float = 1.0,
    batch: Batch | None = None,
    feature_loss_weight: float = 0.0,
) -> VariationalObjective:
    """Average total NLL plus beta times analytic KL across posterior-sampled graphs."""
    _, mu, logvar = score.latent
    if score.latent_mode != "posterior_sample" or mu is None or logvar is None:
        raise ValueError("Variational objective requires a posterior-sampled score.")
    if isinstance(beta, bool) or not isinstance(beta, Real) or not isfinite(beta) or beta < 0:
        raise ValueError("VAE beta must be finite and nonnegative.")
    kl_per_dimension = posterior_kl_per_dimension(mu, logvar)
    if len(score.graphs) != mu.shape[0]:
        raise ValueError("Variational objective requires one decoder score per posterior row.")
    log_probs = torch.stack([graph.log_prob for graph in score.graphs])
    dtype = torch.promote_types(kl_per_dimension.dtype, log_probs.dtype)
    nll = -log_probs.to(dtype)
    kl = kl_per_dimension.to(dtype).sum(dim=-1)
    per_graph = nll + beta * kl
    weight = _feature_weight(feature_loss_weight)
    if weight and batch is None:
        raise ValueError("A positive feature_loss_weight requires the batch with feature targets.")
    features = _batch_feature_mse(score, batch) if weight else None
    if features is not None:
        per_graph = per_graph + weight * features
    loss = per_graph.mean()
    _require_finite(nll, "VAE reconstruction NLL")
    _require_finite(kl, "VAE graph KL")
    _require_finite(loss, "VAE objective")
    return VariationalObjective(nll, kl, kl_per_dimension, mu, float(beta), per_graph, loss, features)


def train_variational_objective(score: AutoencoderScore, batch: Batch, trainer) -> torch.Tensor:
    """Compute the VAE loss, including KL for graphs with no link decisions."""
    training = trainer.config["training"]
    return variational_objective(
        score,
        beta=training.get("beta", 1.0),
        batch=batch,
        feature_loss_weight=training.get("feature_loss_weight", 0.0),
    ).loss


def estimate_negative_elbo(score: AutoencoderScore, batch: Batch) -> torch.Tensor:
    """Estimate mean negative ELBO from one posterior draw per graph and analytic KL."""
    return variational_objective(score).loss
