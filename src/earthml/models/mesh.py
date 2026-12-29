"""Icosahedral multi-mesh and grid↔mesh connectivity (GraphCast-style).

STUB — to be implemented by the repo owner.

Pipeline:

1. Build an icosahedron and refine it ``refinement`` times (each face -> 4).
2. The *multi-mesh* is the union of edges from all refinement levels on the
   finest-level vertices.
3. Grid→mesh edges connect each grid point to mesh vertices within a radius.
4. Mesh→grid edges connect each grid point to the vertices of the mesh face
   containing it.

Edge index convention (PyTorch Geometric): ``edge_index[0]`` = source,
``edge_index[1]`` = receiver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Mesh:
    """A triangulated sphere.

    Attributes:
        vertices: ``(n_vertices, 3)`` unit-sphere Cartesian coordinates.
        faces: ``(n_faces, 3)`` vertex indices, counter-clockwise seen from outside.
    """

    vertices: np.ndarray
    faces: np.ndarray


def latlon_to_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Convert degrees to unit-sphere Cartesian coordinates.

    Args:
        lat, lon: ``(n,)`` in degrees.

    Returns:
        ``(n, 3)``.
    """
    raise NotImplementedError("latlon_to_xyz — owner implements")


def icosahedron() -> Mesh:
    """Regular icosahedron: 12 vertices, 20 faces, on the unit sphere."""
    raise NotImplementedError("icosahedron — owner implements")


def refine(mesh: Mesh) -> Mesh:
    """Split each triangle into 4 and project new vertices onto the sphere."""
    raise NotImplementedError("refine — owner implements")


def mesh_hierarchy(refinement: int) -> list[Mesh]:
    """Meshes at levels ``0..refinement``; level ``k`` vertices are a prefix of level ``k+1``'s.

    Returns:
        List of length ``refinement + 1``.
    """
    raise NotImplementedError("mesh_hierarchy — owner implements")


def faces_to_edges(faces: np.ndarray) -> torch.Tensor:
    """Bidirectional, de-duplicated edges from triangle faces.

    Args:
        faces: ``(n_faces, 3)``.

    Returns:
        ``edge_index``: ``(2, n_edges)`` long tensor.
    """
    raise NotImplementedError("faces_to_edges — owner implements")


def multimesh_edges(hierarchy: list[Mesh]) -> torch.Tensor:
    """Union of edges from every level, indexed on the finest mesh's vertices.

    Returns:
        ``(2, n_edges)``.
    """
    raise NotImplementedError("multimesh_edges — owner implements")


def grid_to_mesh_edges(lat: np.ndarray, lon: np.ndarray, mesh: Mesh, radius: float) -> torch.Tensor:
    """Connect grid points (sources) to mesh vertices (receivers) within ``radius``.

    Args:
        lat: ``(n_lat,)`` degrees.
        lon: ``(n_lon,)`` degrees. Grid nodes are flattened lat-major:
            ``node = i_lat * n_lon + i_lon``.
        mesh: Finest mesh.
        radius: Chord-length radius on the unit sphere.

    Returns:
        ``(2, n_edges)`` with row 0 = grid node index, row 1 = mesh vertex index.
    """
    raise NotImplementedError("grid_to_mesh_edges — owner implements")


def mesh_to_grid_edges(lat: np.ndarray, lon: np.ndarray, mesh: Mesh) -> torch.Tensor:
    """Connect the 3 vertices of the face containing each grid point to that point.

    Returns:
        ``(2, 3 * n_lat * n_lon)`` with row 0 = mesh vertex index, row 1 = grid node index.
    """
    raise NotImplementedError("mesh_to_grid_edges — owner implements")


def edge_features(
    src_xyz: np.ndarray, dst_xyz: np.ndarray, edge_index: torch.Tensor
) -> torch.Tensor:
    """Geometric edge features, e.g. edge length and relative position.

    Args:
        src_xyz: ``(n_src, 3)``.
        dst_xyz: ``(n_dst, 3)``.
        edge_index: ``(2, n_edges)``.

    Returns:
        ``(n_edges, n_edge_features)``.
    """
    raise NotImplementedError("edge_features — owner implements")
