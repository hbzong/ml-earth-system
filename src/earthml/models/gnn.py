"""Encode–process–decode GNN on an icosahedral multi-mesh (mini-GraphCast).

STUB — to be implemented by the repo owner.

Structure:

* Encoder: grid node features → mesh node latents via grid→mesh edges.
* Processor: ``n_processor_layers`` rounds of message passing on the multi-mesh
  (residual, LayerNorm'd MLPs on edges and nodes).
* Decoder: mesh latents → grid node outputs via mesh→grid edges; predict the
  residual ``x_{t+1} - x_t`` in normalized units.

Graph construction lives in :mod:`earthml.models.mesh`.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class MLP(nn.Module):
    """Multi-layer perceptron with optional output LayerNorm.

    Args:
        in_dim: Input feature size.
        out_dim: Output feature size.
        hidden_dim: Hidden layer size.
        n_hidden: Number of hidden layers.
        layer_norm: Apply LayerNorm to the output.
    """

    def __init__(
        self, in_dim: int, out_dim: int, hidden_dim: int, n_hidden: int = 1, layer_norm: bool = True
    ) -> None:
        super().__init__()
        raise NotImplementedError("MLP.__init__ — owner implements")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x: (..., in_dim) -> (..., out_dim)``."""
        raise NotImplementedError("MLP.forward — owner implements")


class InteractionLayer(nn.Module):
    """One message-passing step: update edges, aggregate to receivers, update nodes.

    Args:
        latent_dim: Size of node and edge latents.
    """

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        raise NotImplementedError("InteractionLayer.__init__ — owner implements")

    def forward(
        self,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
        edges: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one interaction.

        Args:
            src_nodes: ``(batch, n_src, latent_dim)``.
            dst_nodes: ``(batch, n_dst, latent_dim)``.
            edges: ``(batch, n_edges, latent_dim)``.
            edge_index: ``(2, n_edges)`` (source, receiver).

        Returns:
            Updated ``(dst_nodes, edges)`` with the same shapes.
        """
        raise NotImplementedError("InteractionLayer.forward — owner implements")


class GraphCastLike(nn.Module):
    """Grid → mesh → grid GNN forecaster.

    Args:
        n_channels: Number of physical variables ``C``.
        history: Number of input time steps ``T_in``.
        lat: ``(n_lat,)`` grid latitudes (degrees); injected by ``train.py`` from data.
        lon: ``(n_lon,)`` grid longitudes (degrees); injected by ``train.py`` from data.
        latent_dim: Size of node/edge latents.
        n_processor_layers: Message-passing steps on the multi-mesh.
        mesh_refinement: Icosahedron refinement level of the finest mesh.
    """

    def __init__(
        self,
        n_channels: int,
        history: int,
        lat: Sequence[float],
        lon: Sequence[float],
        latent_dim: int = 128,
        n_processor_layers: int = 8,
        mesh_refinement: int = 4,
    ) -> None:
        super().__init__()
        raise NotImplementedError("GraphCastLike.__init__ — owner implements")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the next normalized state.

        Args:
            x: ``(batch, history, channel, lat, lon)`` normalized inputs.

        Returns:
            ``(batch, channel, lat, lon)`` normalized state at ``t + 6 h``.
        """
        raise NotImplementedError("GraphCastLike.forward — owner implements")
