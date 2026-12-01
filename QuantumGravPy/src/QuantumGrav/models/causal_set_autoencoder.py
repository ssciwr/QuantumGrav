"""Batch-aware composition and trainer adapters for causal-set reconstruction."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch_geometric.data import Batch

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

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CausalSetAutoencoder":
        return cls(
            encoder=GNNBlock.from_config(config["encoder"]),
            latent=GraphEmbeddingToLatent.from_config(config["latent"]),
            decoder=AutoregressiveDecoder.from_config(config["decoder"]),
        )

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
        """Save the model weights."""
        torch.save(self.state_dict(), path)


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
