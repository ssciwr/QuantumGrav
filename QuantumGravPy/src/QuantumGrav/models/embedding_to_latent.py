from inspect import isclass
from typing import Any, Callable, Literal, Sequence

import jsonschema
import torch

from .. import base
from ..gnn_model import instantiate_type

LatentMode = Literal["deterministic", "posterior_mean", "posterior_sample"]
LOGVAR_BOUNDS = (-20.0, 20.0)


def _require_finite(value: torch.Tensor, stage: str) -> None:
    if not torch.isfinite(value).all():
        raise ValueError(f"{stage} contains nonfinite values.")


def _posterior_parameters(
    mu: torch.Tensor, logvar: torch.Tensor, graph_count: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if graph_count is None:
        graph_count = mu.shape[0] if isinstance(mu, torch.Tensor) and mu.ndim else 0
    _validate_graph_tensor(mu, graph_count, "Mean head")
    _validate_graph_tensor(logvar, graph_count, "Log-variance head")
    if mu.shape != logvar.shape or graph_count == 0:
        raise ValueError("Mean and log-variance heads must return nonempty tensors of the same shape.")
    if mu.device != logvar.device:
        raise ValueError("Mean and log-variance heads must return tensors on the same device.")
    _require_finite(mu, "Mean head")
    _require_finite(logvar, "Log-variance head")
    dtype = torch.promote_types(torch.float32, torch.promote_types(mu.dtype, logvar.dtype))
    return mu.to(dtype), logvar.to(dtype).clamp(*LOGVAR_BOUNDS)


def posterior_kl_per_dimension(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Return one analytic standard-normal KL contribution per graph and dimension."""
    mu, logvar = _posterior_parameters(mu, logvar)
    kl = 0.5 * (mu.square() + (torch.expm1(logvar) - logvar))
    _require_finite(kl, "Posterior KL")
    return kl


def _instantiate_component(
    component: type | torch.nn.Module | Callable,
    args: Sequence[Any] | None,
    kwargs: dict[str, Any] | None,
) -> torch.nn.Module:
    if (args or kwargs) and not (
        isinstance(component, torch.nn.Module)
        or (isclass(component) and issubclass(component, torch.nn.Module))
    ):
        raise ValueError(
            "Callable latent components require empty args and kwargs. "
            "Bind the arguments to the callable or supply a configured module."
        )
    return instantiate_type(component, args, kwargs)


def _validate_graph_tensor(value: Any, graph_count: int, stage: str) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or value.layout != torch.strided
        or value.ndim != 2
        or value.shape[0] != graph_count
        or value.shape[1] == 0
        or not value.is_floating_point()
    ):
        raise ValueError(
            f"{stage} must return a floating tensor of shape [B, D] "
            f"with B={graph_count} graphs and D > 0."
        )


class GraphEmbeddingToLatent(torch.nn.Module, base.Configurable):
    """
    Module that transforms node-level embeddings into graph-level latent representations.

    This module operates after a GNN encoder has produced node-level embeddings.
    It performs mandatory pooling to obtain a graph-level vector, optionally
    applies a bottleneck transformation, and—if VAE heads are provided—produces
    μ and log σ² for stochastic latent sampling.

    The latent module therefore implements:
        node embeddings → pooling → graph embedding → (optional bottleneck)
             → (optional μ/logvar heads) → latent vector

    Pooling is mandatory because the latent representation must be defined at
    the graph level, not per node. Without pooling, dimensionalities would be
    inconsistent.

    When VAE heads are present, latent sampling is implemented using the
    reparameterization trick: a noise variable ε ∼ 𝒩(0, I) is sampled and the
    latent vector is formed as z = μ + exp(½ log σ²) ⊙ ε. This reformulation
    preserves differentiability with respect to μ and log σ², allowing gradients
    to propagate through the stochastic sampling step during training.
    """

    # Opt in to receiving the encoder's batch assignments from GNNModel.
    accepts_batch = True

    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "LatentModule Configuration",
        "type": "object",
        "properties": {
            "pooling_layers": {
                "type": "array",
                "minItems": 1,
                "description": "MANDATORY: pooling layers are required because the latent operates on graph-level embeddings. Each entry is [type, args, kwargs].",
                "items": {
                    "type": "array",
                    "minItems": 3,
                    "maxItems": 3,
                    "items": [
                        {"description": "Pooling module class, instance or callable"},
                        {"type": ["array", "null"], "items": {}},
                        {"type": ["object", "null"]}
                    ]
                }
            },
            "aggregate_pooling_type": {
                "description": "MANDATORY: aggregation operation for pooling outputs."
            },
            "aggregate_pooling_args": {
                "type": "array",
                "items": {}
            },
            "aggregate_pooling_kwargs": {
                "type": "object"
            },
            "bottleneck_type": {
                "description": "Optional: class/module for bottleneck transformation. If omitted, no bottleneck is applied."
            },
            "bottleneck_args": {
                "type": ["array", "null"],
                "description": "Positional arguments for bottleneck_type.",
                "items": {}
            },
            "bottleneck_kwargs": {
                "type": ["object", "null"],
                "description": "Keyword arguments for bottleneck_type."
            },
            "mu_head_type": {
                "description": "Optional: class/module producing the latent mean μ. Must be provided together with logvar head."
            },
            "mu_head_args": {
                "type": ["array", "null"],
                "description": "Positional arguments for mu_head_type.",
                "items": {}
            },
            "mu_head_kwargs": {
                "type": ["object", "null"],
                "description": "Keyword arguments for mu_head_type."
            },
            "logvar_head_type": {
                "description": "Optional: class/module producing latent log-variance log σ². Must be provided together with mu head."
            },
            "logvar_head_args": {
                "type": ["array", "null"],
                "description": "Positional arguments for logvar_head_type.",
                "items": {}
            },
            "logvar_head_kwargs": {
                "type": ["object", "null"],
                "description": "Keyword arguments for logvar_head_type."
            },
        },
        "required": ["pooling_layers", "aggregate_pooling_type"],
        "additionalProperties": False
    }

    def __init__(
        self,
        pooling_layers: Sequence[
            tuple[type | torch.nn.Module | Callable, Sequence[Any] | None, dict[str, Any] | None]
        ],
        aggregate_pooling_type: type | torch.nn.Module | Callable,
        aggregate_pooling_args: Sequence[Any] | None = None,
        aggregate_pooling_kwargs: dict[str, Any] | None = None,
        bottleneck_type: type | torch.nn.Module | Callable | None = None,
        bottleneck_args: Sequence[Any] | None = None,
        bottleneck_kwargs: dict[str, Any] | None = None,
        mu_head_type: type | torch.nn.Module | Callable | None = None,
        mu_head_args: Sequence[Any] | None = None,
        mu_head_kwargs: dict[str, Any] | None = None,
        logvar_head_type: type | torch.nn.Module | Callable | None = None,
        logvar_head_args: Sequence[Any] | None = None,
        logvar_head_kwargs: dict[str, Any] | None = None,
    ):
        """
        Initialize a node-embeddings-to-latent module.

        Plain callables receive only the runtime inputs for their stage. Bind
        any additional arguments to the callable before providing it.

        Args:
            pooling_layers : Sequence[tuple[type | torch.nn.Module, Sequence[Any] | None, dict[str, Any] | None]]
            Mandatory sequence of pooling layers. Each tuple is (type, args, kwargs). Pooling converts node-level
            embeddings into a graph-level embedding.

            aggregate_pooling_type : type | torch.nn.Module | Callable
            Mandatory module or callable that aggregates the outputs of all pooling layers into a single embedding.

            aggregate_pooling_args : Sequence[Any] | None
            Positional arguments for the aggregate pooling constructor.

            aggregate_pooling_kwargs : dict[str, Any] | None
            Keyword arguments for the aggregate pooling constructor.

            bottleneck_type : type | torch.nn.Module | None
            Class or module used to reduce encoder output before producing mu/logvar.
            bottleneck_args : Sequence[Any] | None
            Positional arguments passed to `bottleneck_type`.
            bottleneck_kwargs : dict[str, Any] | None
            Keyword arguments passed to `bottleneck_type`.

            mu_head_type : type | torch.nn.Module | None
            Class or module that maps the bottleneck output to the latent mean vector μ.
            mu_head_args : Sequence[Any] | None
            Positional arguments for `mu_head_type`.
            mu_head_kwargs : dict[str, Any] | None
            Keyword arguments for `mu_head_type`.

            logvar_head_type : type | torch.nn.Module | None
            Class or module that maps the bottleneck output to the latent log-variance vector log σ².
            logvar_head_args : Sequence[Any] | None
            Positional arguments for `logvar_head_type`.
            logvar_head_kwargs : dict[str, Any] | None
            Keyword arguments for `logvar_head_type`.
        """
        super().__init__()

        # Pooling layers (required)
        if pooling_layers is None or len(pooling_layers) == 0:
            raise ValueError("LatentModule requires pooling_layers: latent operates on graph-level embeddings.")
        pools = []
        for spec in pooling_layers:
            if len(spec) != 3:
                raise ValueError("Each pooling entry must contain (type, args, kwargs).")
            pools.append(_instantiate_component(*spec))
        self.pooling_layers = torch.nn.ModuleList(pools)
        if aggregate_pooling_type is None:
            raise ValueError("LatentModule requires aggregate_pooling_type; pooling is mandatory for graph-level latent vectors.")
        self.aggregate_pooling = _instantiate_component(
            aggregate_pooling_type,
            aggregate_pooling_args,
            aggregate_pooling_kwargs
        )

        self.bottleneck = (
            _instantiate_component(bottleneck_type, bottleneck_args, bottleneck_kwargs)
            if bottleneck_type is not None else None
        )
        self.mu_head = (
            _instantiate_component(mu_head_type, mu_head_args, mu_head_kwargs)
            if mu_head_type is not None else None
        )
        self.logvar_head = (
            _instantiate_component(logvar_head_type, logvar_head_args, logvar_head_kwargs)
            if logvar_head_type is not None else None
        )

        # Consistency checks: forbid only one of mu_head/logvar_head
        if (self.mu_head is None) ^ (self.logvar_head is None):
            raise ValueError(
                "LatentModule misconfigured: either both mu_head and logvar_head must be provided (VAE mode), "
                "or neither (non‑VAE mode). Providing only one is not supported."
            )


    def resolve_latent_mode(self, latent_mode: LatentMode | None = None) -> LatentMode:
        """Resolve the legacy default and reject modes that require different heads."""
        variational = self.mu_head is not None
        if latent_mode is None:
            return "posterior_sample" if variational else "deterministic"
        if latent_mode == "deterministic" and not variational:
            return latent_mode
        if latent_mode in ("posterior_mean", "posterior_sample") and variational:
            return latent_mode
        raise ValueError(f"Invalid latent_mode {latent_mode!r} for the configured latent heads.")

    def forward(
        self,
        embeddings: torch.Tensor,
        batch: torch.Tensor | None = None,
        *,
        latent_mode: LatentMode | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return (z, mu, logvar) with one row per graph in ascending graph ID.

        Embeddings have shape [N, F]. Batch assigns each node to a graph,
        starting at zero with contiguous graph IDs. Omit it for a single graph.
        In deterministic mode, mu and logvar are both None. With VAE heads,
        the default draws a posterior sample. Use posterior_mean for z = mu.
        Effective log variance is clipped to [-20, 20]. Posterior arithmetic
        and outputs use at least float32 and preserve float64.
        """
        if (
            not isinstance(embeddings, torch.Tensor)
            or embeddings.ndim != 2
            or embeddings.numel() == 0
            or not embeddings.is_floating_point()
        ):
            raise ValueError("Node embeddings must be a nonempty floating tensor of shape [N, F].")

        latent_mode = self.resolve_latent_mode(latent_mode)
        graph_count = 1
        if batch is not None:
            if (
                not isinstance(batch, torch.Tensor)
                or batch.shape != (embeddings.shape[0],)
                or batch.dtype != torch.long
                or batch.device != embeddings.device
            ):
                raise ValueError(
                    "Batch must be a torch.long vector with one graph ID per node "
                    "on the same device as the node embeddings."
                )
            graph_ids = torch.unique(batch, sorted=True)
            graph_count = graph_ids.numel()
            if graph_ids[0] != 0 or graph_ids[-1] != graph_count - 1:
                raise ValueError("Batch must contain contiguous nonnegative graph IDs starting at zero.")

        pooled_embeddings = []
        for index, pooling_op in enumerate(self.pooling_layers):
            pooled = pooling_op(embeddings, batch)
            _validate_graph_tensor(pooled, graph_count, f"Pooling layer {index}")
            pooled_embeddings.append(pooled)

        h = self.aggregate_pooling(pooled_embeddings)
        _validate_graph_tensor(h, graph_count, "Pooling aggregation")

        if self.bottleneck is not None:
            h = self.bottleneck(h)
            _validate_graph_tensor(h, graph_count, "Bottleneck")

        if self.mu_head is None or self.logvar_head is None:
            return h, None, None

        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        mu, logvar = _posterior_parameters(mu, logvar, graph_count)
        if mu.device != h.device:
            raise ValueError("Posterior heads must return tensors on the pooled embedding device.")
        if latent_mode == "posterior_mean":
            return mu, mu, logvar

        std = torch.exp(0.5 * logvar)
        eps = torch.randn(std.shape, dtype=std.dtype, device=std.device, generator=generator)
        z = mu + eps * std
        _require_finite(z, "Posterior sample")
        return z, mu, logvar

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "GraphEmbeddingToLatent":
        jsonschema.validate(cfg, cls.schema)
        return cls(**cfg)
