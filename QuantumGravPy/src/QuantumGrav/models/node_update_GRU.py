# torch
import torch

from .. import base
from ..gnn_model import instantiate_type

# quality of life
from typing import Any, Callable
from pathlib import Path
from jsonschema import validate


def normalize_gru_kwargs(kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Accept PyTorch floating dtype names in GRU configurations."""
    kwargs = dict(kwargs or {})
    dtype = kwargs.get("dtype")
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.removeprefix("torch."), None)
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError(f"Unknown floating-point GRU dtype {kwargs['dtype']!r}.")
        kwargs["dtype"] = dtype
    return kwargs


def gru_config_for_validation(config: dict[str, Any]) -> dict[str, Any]:
    """Express Python dtype/device objects in the config schema's string form."""
    if "gru_kwargs" not in config or not isinstance(config["gru_kwargs"], dict):
        return config
    kwargs = {
        key: str(value) if isinstance(value, (torch.dtype, torch.device)) else value
        for key, value in config["gru_kwargs"].items()
    }
    return {**config, "gru_kwargs": kwargs}


class NodeUpdateGRU(torch.nn.Module, base.Configurable):
    """
    Node-state update module for autoregressive graph decoding.

    The updater reduces a nonempty matrix of shape [num_parents, input_dim]
    to one vector of width input_dim. Mean, sum and max reduce across parents.
    A custom pooling module receives the full matrix and performs the reduction
    itself, including any desired permutation invariance.

    The GRUCell maps the aggregate to a vector of width hidden_dim in one step
    with zero initial hidden state. The hidden-to-hidden weights (weight_hh)
    therefore have no effect and receive zero gradient. The hidden-side
    biases still participate in the transform.
    """

    aggregation_methods = ("mean", "sum", "max", "mlp")

    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "NodeUpdateGRU Configuration",
        "type": "object",
        "properties": {
            "gru_args": {
                "type": "array",
                "description": "Positional arguments passed to the GRUCell. Must be [input_dim, hidden_dim].",
                "minItems": 2,
                "maxItems": 2,
                "items": {
                    "type": "integer",
                    "minimum": 1
                    }
            },

            "gru_kwargs": {
                "type": "object",
                "description": "Keyword arguments for the GRUCell.",
                "properties": {
                    "bias": {
                    "type": "boolean"
                    },
                    "device": {
                    "anyOf": [
                        { "type": "null" },
                        { "type": "string" }
                    ]
                    },
                    "dtype": {
                    "anyOf": [
                        { "type": "null" },
                        { "type": "string" }
                    ]
                    }
                },
                "additionalProperties": False
                },

            "aggregation_method": {
                "type": "string",
                "description": "Aggregation method for parent states.",
                "enum": list(aggregation_methods)
                },

            "pooling_mlp_type": {
                "description": "Custom reducer of the full parent matrix when aggregation_method='mlp'."
            },
            "pooling_mlp_args": {
                "type": "array",
                "description": "Arguments for pooling MLP",
                "items": {},
            },
            "pooling_mlp_kwargs": {
                "type": "object",
                "description": "Keyword arguments for the pooling MLP",
            }
        },
        "required": ["gru_args"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        gru_args: list[int],
        gru_kwargs: dict[str, Any] | None = None,
        aggregation_method: str = "mean",
        pooling_mlp_type: type[torch.nn.Module] | torch.nn.Module | Callable | None = None,
        pooling_mlp_args: list[Any] | None = None,
        pooling_mlp_kwargs: dict[str, Any] | None = None,
    ):
        """
        Initialize a NodeUpdateGRU block.

        Args:
            gru_args : list[Any]
            Positional arguments passed to torch.nn.GRUCell. They
            must be integers specifying:
                gru_args[0] → input_dim
                gru_args[1] → hidden_dim

            Example:
                gru_args = [32, 32]  # input_dim = 32, hidden_dim = 32

            gru_kwargs : dict[str, Any]
            Keyword arguments for the GRU module.

            aggregation_method : str
            One of {"mean", "sum", "max", "mlp"}.

            pooling_mlp_type : type | torch.nn.Module | Callable | None
            Custom reducer used for aggregation_method='mlp'.

            pooling_mlp_args : list[Any] | None
            Positional arguments for the pooling MLP.

            pooling_mlp_kwargs : dict[str, Any] | None
            Keyword arguments for the pooling MLP.
        """

        super(NodeUpdateGRU, self).__init__()

        self.gru_args = gru_args
        self.gru_kwargs = normalize_gru_kwargs(gru_kwargs)

        if aggregation_method not in self.aggregation_methods:
            raise ValueError(f"NodeUpdateGRU: unknown aggregation_method {aggregation_method!r}.")
        self.aggregation_method = aggregation_method

        # Preserve the configuration spec without registering an instance twice.
        object.__setattr__(self, "pooling_mlp_type", pooling_mlp_type)
        self.pooling_mlp_args = pooling_mlp_args
        self.pooling_mlp_kwargs = pooling_mlp_kwargs

        # Validate gru_args
        if not isinstance(self.gru_args, (list, tuple)):
            raise ValueError(
                f"gru_args must be a list or tuple of at least two integers "
                f"(input_dim, hidden_dim), but got type {type(self.gru_args)}."
            )

        if self.gru_args is None or len(self.gru_args) < 2:
            raise ValueError(
                "gru_args must specify at least [input_dim, hidden_dim]. "
                "The first two elements of gru_args MUST be integers representing "
                "input_dim and hidden_dim respectively."
            )

        self.in_dim = self.gru_args[0]
        self.hidden_dim = self.gru_args[1]

        # Check integer types
        if not isinstance(self.in_dim, int) or not isinstance(self.hidden_dim, int):
            raise TypeError(
                "gru_args[0] and gru_args[1] must be integers specifying input_dim "
                "and hidden_dim for the GRU module."
            )

        # Check positivity
        if self.in_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError(
                f"input_dim and hidden_dim must be positive integers, but received "
                f"gru_args[0]={self.in_dim}, gru_args[1]={self.hidden_dim}."
            )

        if aggregation_method == "mlp":
            if pooling_mlp_type is None:
                raise ValueError("pooling_mlp_type must be provided when aggregation_method='mlp'.")
            self.pooling_mlp = instantiate_type(
                pooling_mlp_type, pooling_mlp_args, pooling_mlp_kwargs
            )
        else:
            self.pooling_mlp = None

        # GRU
        self.gru = torch.nn.GRUCell(
            *gru_args,
            **self.gru_kwargs
        )

    def aggregate(
        self,
        parent_states: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce a nonempty [num_parents, input_dim] tensor to [input_dim]."""
        if not isinstance(parent_states, torch.Tensor) or parent_states.ndim != 2:
            raise ValueError("NodeUpdateGRU parent_states must have rank 2 [num_parents, input_dim].")
        if parent_states.size(0) == 0:
            raise ValueError("NodeUpdateGRU parent_states must contain at least one parent.")
        if parent_states.size(1) != self.in_dim:
            raise ValueError(
                f"NodeUpdateGRU parent_states must have width {self.in_dim}, "
                f"got {parent_states.size(1)}."
            )

        if self.aggregation_method == "mean":
            return parent_states.mean(dim=0)
        if self.aggregation_method == "sum":
            return parent_states.sum(dim=0)
        if self.aggregation_method == "max":
            return parent_states.max(dim=0).values
        if self.aggregation_method == "mlp":
            aggregate = self.pooling_mlp(parent_states)
            if not isinstance(aggregate, torch.Tensor) or aggregate.shape != (self.in_dim,):
                raise ValueError(
                    f"NodeUpdateGRU pooling_mlp must reduce parent_states to shape [{self.in_dim}]."
                )
            return aggregate
        raise ValueError(f"NodeUpdateGRU: unknown aggregation_method {self.aggregation_method!r}.")

    def forward(self, parent_states: torch.Tensor) -> torch.Tensor:
        """Map the aggregated parents to a node state using zero initial hidden state."""
        return self.gru(self.aggregate(parent_states))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "NodeUpdateGRU":
        validate(gru_config_for_validation(config), cls.schema)
        return cls(
            gru_args=config.get("gru_args", []),
            gru_kwargs=config.get("gru_kwargs", {}),
            aggregation_method=config.get("aggregation_method", "mean"),
            pooling_mlp_type=config.get("pooling_mlp_type", None),
            pooling_mlp_args=config.get("pooling_mlp_args", []),
            pooling_mlp_kwargs=config.get("pooling_mlp_kwargs", {}),
        )


    def to_config(self) -> dict[str, Any]:
        return {
            "gru_args": self.gru_args if self.gru_args is not None else [],
            "gru_kwargs": self.gru_kwargs if self.gru_kwargs is not None else {},
            "aggregation_method": self.aggregation_method,
            "pooling_mlp_type": self.pooling_mlp_type,
            "pooling_mlp_args": self.pooling_mlp_args if self.pooling_mlp_args is not None else [],
            "pooling_mlp_kwargs": self.pooling_mlp_kwargs if self.pooling_mlp_kwargs is not None else {},
        }

    def save(self, path: str | Path) -> None:
        """Save NodeUpdateGRU to a file."""
        cfg = self.to_config()
        torch.save({"config": cfg, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device = torch.device("cpu")) -> "NodeUpdateGRU":
        """Load NodeUpdateGRU from a file."""
        modeldata = torch.load(path, map_location=device, weights_only=False)
        model = cls.from_config(modeldata["config"]).to(device)
        model.load_state_dict(modeldata["state_dict"])
        return model