from dataclasses import dataclass
from numbers import Integral
from typing import Any, Sequence
from pathlib import Path
import logging
import torch
from ..gnn_model import instantiate_type
from .node_update_GRU import NodeUpdateGRU, gru_config_for_validation
from .. import base
import logging
#
import jsonschema

@dataclass(frozen=True)
class GraphScore:
    """Teacher-forced links, optional node features, and total graph score."""

    links: torch.Tensor
    node_features: torch.Tensor | None
    log_prob: torch.Tensor
    decision_count: int


class AutoregressiveDecoder(torch.nn.Module, base.Configurable):
    """
    Autoregressive decoder for causal set generation.

    This module reconstructs a causal set link matrix (and optionally node
    features) from a latent vector. It operates sequentially: nodes are generated
    one at a time. This mirrors causal set sequential growth algorithms. The decoder consists 
    of several components:

        • node-state creator backbone:
            A one-step GRU transform of a node's aggregated parent states with
            zero initial hidden state. The decoder uses equal GRU input and
            hidden widths. Nodes without parents use the decoder initial state.

        • parent_logit_mlp:
            A module that computes logits for possible parents of the newly
            generated node. Inputs are:
                - states of existing nodes,
                - latent vector z.
                - optional normalized child step t / (N - 1), where N is the
                  known total size and t is the zero-based child index,
                - optional learned scalar from the mean of existing node states,
                - optional candidate birth index i / (N - 1).
            For t candidates the head returns a tensor of shape [t] or [t, 1].

        • decoder_init:
            Optional network mapping latent z to a vector of width hidden_dim.

        • cover selection:
            Accepting a parent blocks its strict ancestors as candidates for
            the same child, so each column contains only cover relations.

        • node_feature_decoder:
            Optional head that maps the full node state matrix to a feature
            matrix with one row per node.

    The module can operate in training mode using teacher forcing, or in evaluation
    mode by sampling parent sets autoregressively. It outputs:
        - link matrix L,
        - optional decoded node features,
        - optional total log‑likelihood (during teacher‑forcing training).

    This decoder is configured best through json‑schema–validated configs and
    supports modular substitution of all internal components.
    """

    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "DecoderModule Configuration",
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
            "gru_aggregation_method": {
                "type": "string",
                "description": "Aggregation method for NodeUpdateGRU",
                "enum": list(NodeUpdateGRU.aggregation_methods)
            },
            "gru_pooling_mlp_type": {
                "description": "Custom reducer of the full parent matrix when gru_aggregation_method='mlp'."
            },
            "gru_pooling_mlp_args": {
                "type": "array",
                "items": {},
                "description": "Arguments for pooling MLP"
            },
            "gru_pooling_mlp_kwargs": {
                "type": "object",
                "description": "Keyword arguments for pooling MLP"
            },

            "parent_logit_mlp_type": {
                "description": "Type of the MLP computing parent logits."
            },
            "parent_logit_mlp_args": {
                "type": "array",
                "items": {},
                "description": "Positional args for parent_logit_mlp_type."
            },
            "parent_logit_mlp_kwargs": {
                "type": "object",
                "description": "Keyword args for parent_logit_mlp_type."
            },
            "parent_step_context": {
                "type": "boolean",
                "description": "Append t / (N - 1) after the state and latent inputs."
            },
            "parent_prefix_context": {
                "type": "boolean",
                "description": "Append a learned scalar from the mean of existing node states."
            },

            "parent_birth_position": {
                "type": "boolean",
                "default": False,
                "description": "Append the candidate birth index i / (N - 1) as the last input.",
            },

            "decoder_init_type": {
                "description": "Optional initialization network mapping latent → decoder hidden state.",
                "anyOf": [{"type": "null"}, {}]
            },
            "decoder_init_args": {
                "anyOf": [{"type": "null"}, {"type": "array", "items": {}}],
                "description": "Positional args for decoder_init_type."
            },
            "decoder_init_kwargs": {
                "anyOf": [{"type": "null"}, {"type": "object"}],
                "description": "Keyword args for decoder_init_type."
            },

            "node_feature_decoder_type": {
                "description": "Optional head used to decode node features.",
                "anyOf": [{"type": "null"}, {}]
            },
            "node_feature_decoder_args": {
                "anyOf": [{"type": "null"}, {"type": "array", "items": {}}],
                "description": "Positional args for node_feature_decoder_type."
            },
            "node_feature_decoder_kwargs": {
                "anyOf": [{"type": "null"}, {"type": "object"}],
                "description": "Keyword args for node_feature_decoder_type."
            },

            "ancestor_suppression_strength": {
                "type": "number",
                "description": "Legacy config field. Omit it or use 1.0 to select exact cover sets."
            },
            "log_level": {
                "type": "integer",
                "description": "Logging level for the decoder logger."
            },
        },
        "required": ["gru_args", "parent_logit_mlp_type"],
        "additionalProperties": False
    }

    def __init__(
        self,
        parent_logit_mlp_type: type | torch.nn.Module,
        gru_args: Sequence[int],
        gru_kwargs: dict[str, Any] | None = None,
        gru_aggregation_method: str = "mean",
        gru_pooling_mlp_type: type | torch.nn.Module | None = None,
        gru_pooling_mlp_args: Sequence[Any] | None = None,
        gru_pooling_mlp_kwargs: dict[str, Any] | None = None,
        parent_logit_mlp_args: Sequence[Any] | None = None,
        parent_logit_mlp_kwargs: dict[str, Any] | None = None,
        decoder_init_type: type | torch.nn.Module | None = None,
        decoder_init_args: Sequence[Any] | None = None,
        decoder_init_kwargs: dict[str, Any] | None = None,
        ancestor_suppression_strength: float = 1.0,
        node_feature_decoder_type: type | torch.nn.Module | None = None,
        node_feature_decoder_args: Sequence[Any] | None = None,
        node_feature_decoder_kwargs: dict[str, Any] | None = None,
        log_level: int = logging.INFO,
        *,
        parent_step_context: bool = False,
        parent_prefix_context: bool = False,
        parent_birth_position: bool = False,
    ):
        """
        Initialize an autoregressive decoder.

        Args:
            parent_logit_mlp_type: type | torch.nn.Module
            Class or module producing parent logits.
            
            gru_args: Sequence[Any] | None = None
            Positional args for node updater GRU.
            gru_kwargs: dict[str, Any] | None = None
            Keyword args for node updater GRU.
            
            parent_logit_mlp_args: Sequence[Any] | None = None
            Positional args for parent logit MLP.
            parent_logit_mlp_kwargs: dict[str, Any] | None = None
            Keyword args for parent logit MLP.

            parent_step_context: bool = False
            Append one normalized child-step feature to the parent logit
            head's inputs. The supplied head must accept this extra column.

            parent_prefix_context: bool = False
            Append one learned feature from the existing node states. The
            supplied head must accept this extra column after any step feature.
            
            parent_birth_position: bool = False
            Append one normalized candidate birth index as the last input.
            The supplied head must accept this extra column.

            decoder_init_type: type | torch.nn.Module | None = None
            Optional class for initializing decoder state.
            decoder_init_args: Sequence[Any] | None = None
            Positional args for initialization module.
            decoder_init_kwargs: dict[str, Any] | None = None
            Keyword args for initialization module.
            
            ancestor_suppression_strength: float = 1.0
            Legacy argument accepted only at 1.0. Cover selection is always exact.
            
            node_feature_decoder_type: type | torch.nn.Module | None = None 
            Optional class decoding node features.
            node_feature_decoder_args: Sequence[Any] | None = None
            Positional args for node feature decoder.
            node_feature_decoder_kwargs: dict[str, Any] | None = None
            Keyword args for node feature decoder.

            log_level: int = logging.INFO
            Logging level for the decoder logger.
        """
        super().__init__()

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        # Store all inputs before building modules
        self.gru_args = gru_args
        self.gru_kwargs = gru_kwargs
        self.gru_aggregation_method = gru_aggregation_method
        object.__setattr__(self, "gru_pooling_mlp_type", gru_pooling_mlp_type)
        self.gru_pooling_mlp_args = gru_pooling_mlp_args
        self.gru_pooling_mlp_kwargs = gru_pooling_mlp_kwargs

        object.__setattr__(self, "parent_logit_mlp_type", parent_logit_mlp_type)
        self.parent_logit_mlp_args = parent_logit_mlp_args
        self.parent_logit_mlp_kwargs = parent_logit_mlp_kwargs
        if not isinstance(parent_step_context, bool):
            raise TypeError("parent_step_context must be a bool.")
        self.parent_step_context = parent_step_context
        if not isinstance(parent_prefix_context, bool):
            raise TypeError("parent_prefix_context must be a bool.")
        if not isinstance(parent_birth_position, bool):
            raise TypeError("parent_birth_position must be a bool.")
        self.parent_birth_position = parent_birth_position

        object.__setattr__(self, "decoder_init_type", decoder_init_type)
        self.decoder_init_args = decoder_init_args
        self.decoder_init_kwargs = decoder_init_kwargs

        if isinstance(ancestor_suppression_strength, bool) or ancestor_suppression_strength != 1.0:
            raise ValueError(
                "Remove ancestor_suppression_strength from the decoder configuration "
                "or set it to 1.0. The decoder now uses exact cover-set scoring and sampling."
            )
        self.ancestor_suppression_strength = ancestor_suppression_strength

        object.__setattr__(self, "node_feature_decoder_type", node_feature_decoder_type)
        self.node_feature_decoder_args = node_feature_decoder_args
        self.node_feature_decoder_kwargs = node_feature_decoder_kwargs

        # decoder backbone (NodeUpdateGRU)
        self.node_updater = NodeUpdateGRU(
            gru_args=gru_args,
            gru_kwargs=gru_kwargs or {},
            aggregation_method=gru_aggregation_method,
            pooling_mlp_type=gru_pooling_mlp_type,
            pooling_mlp_args=gru_pooling_mlp_args,
            pooling_mlp_kwargs=gru_pooling_mlp_kwargs,
        )

        if self.node_updater.in_dim != self.node_updater.hidden_dim:
            raise ValueError(
                "AutoregressiveDecoder gru_args must specify equal input_dim and hidden_dim."
            )

        # parent logits
        self.parent_logit_mlp = instantiate_type(
            parent_logit_mlp_type,
            parent_logit_mlp_args,
            parent_logit_mlp_kwargs,
        )

        # decoder initial state
        self.decoder_init = (
            instantiate_type(decoder_init_type, decoder_init_args, decoder_init_kwargs)
            if decoder_init_type is not None else None
        )

        # node feature decoder
        self.node_feature_decoder = (
            instantiate_type(
                node_feature_decoder_type,
                node_feature_decoder_args,
                node_feature_decoder_kwargs,
            ) if node_feature_decoder_type is not None else None
        )
        self.prefix_projection = None
        if parent_prefix_context:
            gru_weight = self.node_updater.gru.weight_ih
            self.prefix_projection = torch.nn.Linear(
                self.node_updater.hidden_dim, 1, bias=False,
                device=gru_weight.device, dtype=gru_weight.dtype,
            )


    def init_state(self, z: torch.Tensor) -> torch.Tensor:
        """Initialize decoder hidden state from latent z."""
        state = z if self.decoder_init is None else self.decoder_init(z)
        width = self.node_updater.hidden_dim
        if not isinstance(state, torch.Tensor) or state.shape != (width,):
            raise ValueError(
                f"AutoregressiveDecoder decoder_init must produce a hidden vector of shape [{width}]. "
                "Provide an explicit initializer when the latent width differs."
            )
        return state

    def forward(
        self,
        z: torch.Tensor,
        teacher_forcing_targets: torch.Tensor | Sequence[torch.Tensor] | None = None,
        atom_count: int | Sequence[int] | None = None,
        *,
        generator: torch.Generator | None = None,
    ):
        """Decode a single latent [D] or a batch [B, D].

        A single latent accepts one dense [N, N] target and an optional integer
        count. Batched latents accept dense [B, N, N] targets or a sequence of
        unpadded matrices, and a shared count or one count per graph. Counts,
        when given with targets, must match the target sizes. Batched inputs
        return a list of the same (links, features, log probability) tuples
        returned for a single latent. Free draws use the optional generator.
        """
        decoded = self._decode(z, teacher_forcing_targets, atom_count, generator)
        if z.ndim == 1:
            return decoded[:3]
        return [result[:3] for result in decoded]

    def score(
        self,
        z: torch.Tensor,
        teacher_forcing_targets: torch.Tensor | Sequence[torch.Tensor],
        atom_count: int | Sequence[int] | None = None,
    ) -> GraphScore | list[GraphScore]:
        """Score observed cover matrices, with one result per input graph."""
        if teacher_forcing_targets is None:
            raise ValueError("Decoder score requires teacher_forcing_targets.")
        decoded = self._decode(z, teacher_forcing_targets, atom_count)
        if z.ndim == 1:
            return GraphScore(*decoded)
        return [GraphScore(*result) for result in decoded]

    def _decode(self, z, teacher_forcing_targets, atom_count, generator=None):
        self._validate_latent(z, (1, 2))
        if z.ndim == 1:
            target, count = self._validate_graph_inputs(z, teacher_forcing_targets, atom_count, "graph 0")
            return self._decode_graph(z, target, count, 0, generator)

        batch_size = z.shape[0]
        if teacher_forcing_targets is None:
            targets = [None] * batch_size
        else:
            targets = teacher_forcing_targets
            if isinstance(targets, torch.Tensor):
                self._validate_target_layout(targets, "teacher_forcing_targets")
                if targets.ndim != 3:
                    raise ValueError("Batched teacher_forcing_targets must have shape [B, N, N].")
            elif not isinstance(targets, Sequence) or isinstance(targets, (str, bytes)):
                raise ValueError("Batched teacher_forcing_targets must be a tensor or sequence of matrices.")
            if len(targets) != batch_size:
                raise ValueError(
                    f"Expected {batch_size} teacher-forcing targets, got {len(targets)}."
                )
            if not isinstance(targets, torch.Tensor) and any(target is None for target in targets):
                raise ValueError("Provide a dense teacher-forcing target for every graph in the batch.")

        if isinstance(atom_count, Sequence) and not isinstance(atom_count, (str, bytes)):
            if len(atom_count) != batch_size:
                raise ValueError(f"Expected {batch_size} atom counts, got {len(atom_count)}.")
            if any(count is None for count in atom_count):
                raise ValueError("Every atom_count in a batch sequence must be a positive integer.")
            counts = atom_count
        else:
            counts = [atom_count] * batch_size

        inputs = [
            self._validate_graph_inputs(latent, target, count, f"graph {i}")
            for i, (latent, target, count) in enumerate(zip(z, targets, counts))
        ]
        return [
            self._decode_graph(latent, target, count, i, generator)
            for i, (latent, (target, count)) in enumerate(zip(z, inputs))
        ]

    def autoregressive_decode(
        self,
        z: torch.Tensor,
        teacher_forcing_targets: torch.Tensor | None = None,
        atom_count: int | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Decode one graph from a floating latent vector.

        A dense binary target uses source rows and destination columns, with
        links only above the diagonal. In eval mode, supplying the atom count
        alone samples a graph. The returned sparse links use the same
        orientation as the target.
        """
        self._validate_latent(z, (1,))
        target, count = self._validate_graph_inputs(z, teacher_forcing_targets, atom_count, "graph 0")
        return self._decode_graph(z, target, count, 0, generator)[:3]

    @staticmethod
    def _validate_latent(z, allowed_ranks):
        if not isinstance(z, torch.Tensor) or not z.is_floating_point():
            raise ValueError("Decoder latent z must be a floating-point tensor.")
        if z.layout != torch.strided or z.ndim not in allowed_ranks:
            shapes = "[D] or [B, D]" if len(allowed_ranks) == 2 else "[D]"
            raise ValueError(f"Decoder expected a dense latent z of shape {shapes}, got {tuple(z.shape)}.")
        if z.numel() == 0:
            raise ValueError("Decoder latent z must contain a nonempty vector for each graph in a nonempty batch.")

    @staticmethod
    def _validate_target_layout(target, label):
        if not isinstance(target, torch.Tensor):
            raise ValueError(f"{label} must be a dense tensor.")
        if target.layout != torch.strided:
            raise ValueError(f"{label} must be dense. Convert sparse targets with .to_dense().")

    def _validate_graph_inputs(self, z, target, count, label):
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, Integral) or count <= 0
        ):
            raise ValueError(f"{label}: atom_count must be a positive integer, got {count!r}.")
        if target is None:
            if self.training:
                raise ValueError(
                    "Training the autoregressive decoder requires teacher_forcing_targets. "
                    "Use eval() mode for sampling/generation."
                )
            if count is None:
                raise ValueError("Decoder requires atom_count when teacher_forcing_targets is not provided.")
            return None, int(count)

        target_label = f"{label}: teacher_forcing_targets"
        self._validate_target_layout(target, target_label)
        if target.ndim != 2 or target.shape[0] != target.shape[1] or target.shape[0] == 0:
            raise ValueError(f"{target_label} must have nonempty square shape [N, N].")
        size = target.shape[0]
        if count is not None and count != size:
            raise ValueError(f"{label}: atom_count {count} does not match target size {size}.")
        if target.is_complex() or target.is_quantized or not ((target == 0) | (target == 1)).all():
            raise ValueError(f"{target_label} must contain finite binary values (0 or 1).")
        if (target != 0).tril().any():
            raise ValueError(
                f"{target_label} has invalid orientation. Links must be strictly upper triangular "
                "with parent rows, child columns, and a zero diagonal."
            )
        return target.to(device=z.device, dtype=torch.bool), size

    def _decode_graph(self, z, teacher_forcing_targets, N_max, graph_index, generator):
        h0 = self.init_state(z)
        node_states = [h0]
        edge_index = []
        step_logprobs = []
        # ancestors[child, parent] denotes strict reachability.
        ancestors = torch.zeros((N_max, N_max), dtype=torch.bool, device=h0.device)
        decision_count = 0

        if self.parent_birth_position and N_max > 1:
            position_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
            birth_positions = torch.arange(N_max - 1, device=z.device, dtype=position_dtype)
            birth_positions = (birth_positions / (N_max - 1)).to(z.dtype).unsqueeze(1)

        for t in range(1, N_max):
            previous_states = torch.stack(node_states, dim=0)
            parent_inputs = [previous_states, z.expand(t, -1)]
            if self.parent_step_context:
                parent_inputs.append(z.new_full((t, 1), t / (N_max - 1)))
            if self.prefix_projection is not None:
                context = self.prefix_projection(previous_states.mean(dim=0)).tanh()
                parent_inputs.append(context.expand(t, 1))
            if self.parent_birth_position:
                parent_inputs.append(birth_positions[:t])
            parent_mlp_in = torch.cat(parent_inputs, dim=1)
            logits = self.parent_logit_mlp(parent_mlp_in)
            if not isinstance(logits, torch.Tensor) or logits.shape not in ((t,), (t, 1)):
                raise ValueError(
                    f"AutoregressiveDecoder parent_logit_mlp must return shape [{t}] or [{t}, 1]."
                )
            if logits.ndim == 2:
                logits = logits[:, 0]
            if logits.dtype in (torch.float16, torch.bfloat16):
                logits = logits.float()
            target = None if teacher_forcing_targets is None else teacher_forcing_targets[:t, t]
            if target is None:
                probs = torch.sigmoid(logits)
                blocked = torch.zeros_like(ancestors[t])
                parent_mask = torch.zeros(t, dtype=torch.bool, device=h0.device)
                for candidate in range(t - 1, -1, -1):
                    if not blocked[candidate] and torch.bernoulli(
                        probs[candidate], generator=generator
                    ):
                        parent_mask[candidate] = True
                        blocked |= ancestors[candidate]
                parent_indices = parent_mask.nonzero(as_tuple=False).flatten()
            else:
                parent_indices = target.nonzero(as_tuple=False).flatten()
                # For a cover column, the observed parents form an antichain.
                # Their strict ancestors are exactly the skipped decisions.
                # Gather only the selected rows of the current graph prefix.
                blocked = ancestors[:t, :t].index_select(0, parent_indices).any(dim=0)
                redundant = target & blocked
                if redundant.any():
                    # Descending traversal encounters the largest redundant
                    # parent first, even if this column contains several.
                    candidate = redundant.nonzero(as_tuple=False)[-1, 0].item()
                    raise ValueError(
                        f"graph {graph_index}, column {t}: redundant parent {candidate}; "
                        "teacher_forcing_targets must contain only cover relations."
                    )

                eligible = ~blocked
                eligible_logits = logits[eligible]
                signed_logits = torch.where(target[eligible], eligible_logits, -eligible_logits)
                step_logprobs.append(torch.nn.functional.logsigmoid(signed_logits).sum())
                decision_count += eligible_logits.numel()

            edge_index.extend((parent, t) for parent in parent_indices.tolist())

            # The blocked set contains the parents' strict ancestors.
            ancestors[t, :t] = blocked[:t]
            ancestors[t, parent_indices] = True

            if t < N_max - 1 or self.node_feature_decoder is not None:
                new_state = h0
                if parent_indices.numel():
                    new_state = self.node_updater(previous_states[parent_indices])
                node_states.append(new_state)

        X_out = None
        if self.node_feature_decoder is not None:
            X_out = self.node_feature_decoder(torch.stack(node_states, dim=0))
            if not isinstance(X_out, torch.Tensor) or X_out.ndim != 2 or X_out.shape[0] != N_max:
                raise ValueError(
                    f"AutoregressiveDecoder node_feature_decoder must return a matrix "
                    f"with one row per node (expected {N_max})."
                )
        # Determine whether to compute log-likelihood
        if teacher_forcing_targets is None:
            total_logprob = None
        elif step_logprobs:
            total_logprob = torch.stack(step_logprobs).sum()
        else:
            score_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
            total_logprob = z.new_zeros((), dtype=score_dtype)

        if edge_index:
            idx = torch.tensor(edge_index, device=h0.device).T
            vals = torch.ones(idx.size(1), device=h0.device)
        else:
            idx = torch.empty((2, 0), dtype=torch.long, device=h0.device)
            vals = torch.empty((0,), device=h0.device)

        links = torch.sparse_coo_tensor(
            idx, vals, size=(N_max, N_max)
        )


        return links, X_out, total_logprob, decision_count

    def reconstruct_link_matrix(self, z, atom_count, *, generator=None):
        out = self.forward(z, atom_count=atom_count, generator=generator)
        if z.dim() == 1:
            L, _, _ = out
            return L
        else:
            return [L for (L, _, _) in out]

    def reconstruct_node_features(self, z, atom_count, *, generator=None):
        if self.node_feature_decoder is None:
            raise RuntimeError("Decoder not configured with node_feature_decoder.")

        out = self.forward(z, atom_count=atom_count, generator=generator)

        if z.dim() == 1:
            L, X, _ = out
            return L, X

        else:
            return [(L, X) for (L, X, _) in out]

    def compute_normalized_log_likelihood(self, z, teacher_forcing_targets):
        """Return log likelihood per eligible parent decision, with zero for a singleton."""
        out = self.score(z, teacher_forcing_targets)

        def normalize(result):
            return result.log_prob / max(1, result.decision_count)

        if z.ndim == 1:
            return normalize(out)
        return torch.stack([normalize(result) for result in out])

    @classmethod
    def from_config(cls, config: dict) -> "AutoregressiveDecoder":
        """
        Instantiate an AutoregressiveDecoder from a configuration dictionary.

        The config must satisfy the class schema. This method validates the
        config using jsonschema before constructing the decoder.
        """
        jsonschema.validate(instance=gru_config_for_validation(config), schema=cls.schema)

        pl_type  = config["parent_logit_mlp_type"]
        pl_args  = config.get("parent_logit_mlp_args", None)
        pl_kwargs = config.get("parent_logit_mlp_kwargs", None)

        init_type  = config.get("decoder_init_type", None)
        init_args  = config.get("decoder_init_args", None)
        init_kwargs = config.get("decoder_init_kwargs", None)

        nf_type  = config.get("node_feature_decoder_type", None)
        nf_args  = config.get("node_feature_decoder_args", None)
        nf_kwargs = config.get("node_feature_decoder_kwargs", None)

        gru_agg = config.get("gru_aggregation_method", "mean")
        gru_p_mlp_type = config.get("gru_pooling_mlp_type", None)
        gru_p_mlp_args = config.get("gru_pooling_mlp_args", None)
        gru_p_mlp_kwargs = config.get("gru_pooling_mlp_kwargs", None)

        return cls(
            parent_logit_mlp_type=pl_type,

            gru_args=config.get("gru_args", None),
            gru_kwargs=config.get("gru_kwargs", None),
            gru_aggregation_method=gru_agg,
            gru_pooling_mlp_type=gru_p_mlp_type,
            gru_pooling_mlp_args=gru_p_mlp_args,
            gru_pooling_mlp_kwargs=gru_p_mlp_kwargs,

            parent_logit_mlp_args=pl_args,
            parent_logit_mlp_kwargs=pl_kwargs,
            parent_step_context=config.get("parent_step_context", False),
            parent_prefix_context=config.get("parent_prefix_context", False),
            parent_birth_position=config.get("parent_birth_position", False),

            decoder_init_type=init_type,
            decoder_init_args=init_args,
            decoder_init_kwargs=init_kwargs,

            ancestor_suppression_strength=config.get("ancestor_suppression_strength", 1.0),

            node_feature_decoder_type=nf_type,
            node_feature_decoder_args=nf_args,
            node_feature_decoder_kwargs=nf_kwargs,
            log_level=config.get("log_level", logging.INFO),
        )
    
    def save(self, path: str | Path) -> None:
        """Save only decoder weights."""
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, config: dict, device=torch.device("cpu")) -> "AutoregressiveDecoder":
        """Restore standalone weights using the supplied config and current exact semantics.

        Use a versioned CausalSetAutoencoder checkpoint to verify score semantics.
        """
        model = cls.from_config(config).to(device)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model
