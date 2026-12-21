"""Pseudo-trajectory construction for geometry self-supervised pretraining.

Given atomic positions, velocities, and a graph edge list, these utilities build a
short pseudo trajectory by moving atoms linearly with a sampled pseudo velocity and
compute per-edge edge vectors, edge lengths, and undirected three-body angles.
"""

from typing import Dict, Optional

import torch

from trajcast.data._keys import (
    PSEUDO_EDGE_LENGTHS_KEY,
    PSEUDO_EDGE_VECTORS_KEY,
    PSEUDO_THREE_BODY_ANGLES_KEY,
    THREE_BODY_EDGE_INDEX_KEY,
)


def sample_pseudo_velocities(
    velocities: torch.Tensor,
    v_scale: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample pseudo velocities ``v' = v + sigma * eps`` per atom and component.

    Args:
        velocities: Tensor of shape ``[N, 3]`` with original atomic velocities.
        v_scale: Non-negative scale multiplying ``||v_i||_2``.
        generator: Optional random generator for reproducible sampling.

    Returns:
        Pseudo velocities with shape ``[N, 3]``.
    """
    if velocities.ndim != 2 or velocities.shape[-1] != 3:
        raise ValueError("velocities must have shape [N, 3].")
    if v_scale < 0:
        raise ValueError("v_scale must be non-negative.")

    sigma = torch.linalg.norm(velocities, dim=-1, keepdim=True) * v_scale
    if generator is None:
        noise = torch.randn_like(velocities)
    else:
        noise = torch.randn(
            velocities.shape,
            dtype=velocities.dtype,
            device=velocities.device,
            generator=generator,
        )
    return velocities + sigma * noise


def pseudo_trajectory_positions(
    positions: torch.Tensor,
    pseudo_velocities: torch.Tensor,
    tau: int,
    time_step: float = 1.0,
) -> torch.Tensor:
    """Positions along the pseudo trajectory for ``t_pseudo = 0, ..., tau``.

    Returns:
        Tensor of shape ``[N, tau + 1, 3]``.
    """
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [N, 3].")
    if pseudo_velocities.shape != positions.shape:
        raise ValueError("pseudo_velocities must have the same shape as positions.")
    if tau < 0:
        raise ValueError("tau must be non-negative.")

    steps = torch.arange(tau + 1, device=positions.device, dtype=positions.dtype)
    return (
        positions[:, None, :]
        + steps[None, :, None] * time_step * pseudo_velocities[:, None, :]
    )


def build_three_body_triples(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Build unordered neighbor-pair triples for three-body angles.

    ``edge_index[0]`` is the destination/center node ``i`` and ``edge_index[1]`` is
    the neighbor ``j``. For each center ``i`` with neighbors ``j, k`` all unordered
    pairs ``{j, k}`` are returned once.

    Returns:
        Tensor of shape ``[2, T]`` holding edge indices of ``(i -> j)`` and
        ``(i -> k)``.
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, M].")
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative.")

    device = edge_index.device
    num_edges = edge_index.shape[1]
    if num_edges < 2 or num_nodes == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    receiver = edge_index[0]
    order = torch.argsort(receiver, stable=True)
    sorted_receiver = receiver[order]
    degrees = torch.bincount(sorted_receiver, minlength=num_nodes)
    starts = torch.cumsum(degrees, dim=0) - degrees
    pair_counts = degrees * (degrees - 1) // 2

    total_pairs = int(pair_counts.sum().item())
    if total_pairs == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    node_ids = torch.arange(num_nodes, dtype=torch.long, device=device)
    centers = torch.repeat_interleave(node_ids, pair_counts)
    pair_offsets = torch.cumsum(pair_counts, dim=0) - pair_counts
    pair_pos = torch.arange(total_pairs, dtype=torch.long, device=device)
    pair_pos = pair_pos - pair_offsets[centers]
    degree = degrees[centers]

    # Invert the triangular enumeration: pair_pos -> (a, b), 0 <= a < b < degree.
    degree_f = degree.to(torch.float64)
    pair_pos_f = pair_pos.to(torch.float64)
    discriminant = ((2.0 * degree_f - 1.0) ** 2 - 8.0 * pair_pos_f).clamp(min=0.0)
    a = torch.floor(
        (2.0 * degree_f - 1.0 - torch.sqrt(discriminant)) / 2.0
    ).to(torch.long)
    a = a.clamp(min=0)
    a = torch.minimum(a, degree - 2)

    cum_a = a * (2 * degree - a - 1) // 2
    a = torch.where(cum_a > pair_pos, a - 1, a)
    cum_a = a * (2 * degree - a - 1) // 2
    next_cum = (a + 1) * (2 * degree - (a + 1) - 1) // 2
    a = torch.where(next_cum <= pair_pos, a + 1, a)
    cum_a = a * (2 * degree - a - 1) // 2
    b = a + 1 + (pair_pos - cum_a)

    local_start = starts[centers]
    edge_ij = order[local_start + a]
    edge_ik = order[local_start + b]
    return torch.stack((edge_ij, edge_ik), dim=0)


def compute_pseudo_geometry_targets(
    positions: torch.Tensor,
    pseudo_velocities: torch.Tensor,
    edge_index: torch.Tensor,
    shifts: Optional[torch.Tensor] = None,
    num_nodes: Optional[int] = None,
    tau: int = 1,
    time_step: float = 1.0,
    include_three_body: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute pseudo-trajectory geometry targets from a fixed initial graph.

    Args:
        positions: Initial atomic positions ``[N, 3]``.
        pseudo_velocities: Sampled pseudo velocities ``[N, 3]`` (constant over the
            pseudo trajectory).
        edge_index: Directed edge list ``[2, M]`` with center ``i = edge_index[0]``
            and neighbor ``j = edge_index[1]``.
        shifts: Optional periodic cell shifts ``[M, 3]`` added to ``r_j - r_i``.
        num_nodes: Number of nodes; defaults to ``positions.shape[0]``.
        tau: Maximum pseudo timestep; targets have ``tau + 1`` steps.
        time_step: Duration of one pseudo step in the units of velocity (1 fs).
        include_three_body: Whether to build three-body triples and angle targets.

    Returns:
        Dictionary with:
        - ``pseudo_edge_vectors``: ``[M, 3, tau + 1]``
        - ``pseudo_edge_lengths``: ``[M, tau + 1]``
        - if ``include_three_body``:
          - ``three_body_edge_index``: ``[2, T]``
          - ``pseudo_three_body_angles``: ``[T, tau + 1]``
    """
    if tau < 0:
        raise ValueError("tau must be non-negative.")
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [N, 3].")
    if pseudo_velocities.shape != positions.shape:
        raise ValueError("pseudo_velocities must have the same shape as positions.")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, M].")
    if num_nodes is None:
        num_nodes = positions.shape[0]

    receiver = edge_index[0]
    sender = edge_index[1]
    base_edge_vectors = positions[sender] - positions[receiver]
    if shifts is not None:
        base_edge_vectors = base_edge_vectors + shifts
    delta_velocities = pseudo_velocities[sender] - pseudo_velocities[receiver]

    steps = torch.arange(tau + 1, device=positions.device, dtype=positions.dtype)
    edge_vectors = (
        base_edge_vectors[:, None, :]
        + steps[None, :, None] * time_step * delta_velocities[:, None, :]
    )
    edge_lengths = torch.linalg.norm(edge_vectors, dim=-1)
    targets = {
        PSEUDO_EDGE_VECTORS_KEY: edge_vectors.permute(0, 2, 1).contiguous(),
        PSEUDO_EDGE_LENGTHS_KEY: edge_lengths,
    }

    if include_three_body:
        triple_edge_index = build_three_body_triples(edge_index, num_nodes)
        if triple_edge_index.shape[1] > 0:
            vec_ij = edge_vectors[triple_edge_index[0]]
            vec_ik = edge_vectors[triple_edge_index[1]]
            dot = (vec_ij * vec_ik).sum(dim=-1)
            norm_ij = torch.linalg.norm(vec_ij, dim=-1).clamp_min(1e-12)
            norm_ik = torch.linalg.norm(vec_ik, dim=-1).clamp_min(1e-12)
            cos_angle = (dot / (norm_ij * norm_ik)).clamp(-1.0, 1.0)
            angles = torch.arccos(cos_angle)
        else:
            angles = torch.zeros(
                (0, tau + 1), dtype=positions.dtype, device=positions.device
            )
        targets[THREE_BODY_EDGE_INDEX_KEY] = triple_edge_index
        targets[PSEUDO_THREE_BODY_ANGLES_KEY] = angles

    return targets


def compute_pseudo_geometry_targets_from_graph(
    data,
    pseudo_velocities: torch.Tensor,
    tau: int = 1,
    time_step: float = 1.0,
    include_three_body: bool = True,
) -> Dict[str, torch.Tensor]:
    """Convenience wrapper reading graph fields from an ``AtomicGraph``/batch."""
    shifts = getattr(data, "shifts", None)
    return compute_pseudo_geometry_targets(
        positions=data.pos,
        pseudo_velocities=pseudo_velocities,
        edge_index=data.edge_index,
        shifts=shifts,
        num_nodes=data.num_nodes,
        tau=tau,
        time_step=time_step,
        include_three_body=include_three_body,
    )
