"""Evolutionary ploidy coupling on shared callable intervals."""

from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count

import numpy as np

from .config import CNASeekConfig


@dataclass
class PloidyMode:
    ploidy: float
    a: np.ndarray
    b: np.ndarray
    data_ll: float
    auxiliary_ll: float = 0.0
    tie_break: float = 0.0

    @property
    def score(self) -> float:
        return self.data_ll + self.auxiliary_ll


def _find_cycle(parents: np.ndarray) -> list[int]:
    visited = {0}
    for start in range(1, len(parents)):
        path = {}
        node = start
        while node not in visited and node not in path:
            path[node] = len(path)
            node = int(parents[node])
        if node in path:
            return list(path)[path[node]:]
        visited.update(path)
    return []


def _minimum_arborescence(cost: np.ndarray) -> np.ndarray | None:
    """Chu-Liu-Edmonds on directed costs indexed by parent, child, with root 0."""
    parents = np.argmin(cost, axis=0)
    nodes = np.arange(1, len(cost))
    if not np.isfinite(cost[parents[1:], nodes]).all():
        return None
    cycle = _find_cycle(parents)
    if not cycle:
        return parents

    outside = np.ones(len(cost), dtype=bool)
    outside[cycle] = False
    remaining = np.flatnonzero(outside)
    chosen = cost[parents[cycle], cycle]
    incoming = cost[np.ix_(remaining, cycle)] - chosen
    outgoing = cost[np.ix_(cycle, remaining)]
    entry = np.argmin(incoming, axis=1)
    exit_ = np.argmin(outgoing, axis=0)
    supernode = len(remaining)
    reduced = np.full((supernode + 1, supernode + 1), np.inf)
    reduced[:-1, :-1] = cost[np.ix_(remaining, remaining)]
    reduced[:-1, -1] = incoming.min(axis=1)
    reduced[-1, :-1] = outgoing.min(axis=0)
    contracted = _minimum_arborescence(reduced)
    if contracted is None:
        return None
    for i in range(1, supernode):
        parent = contracted[i]
        parents[remaining[i]] = cycle[exit_[i]] if parent == supernode else remaining[parent]
    parent = contracted[supernode]
    parents[cycle[entry[parent]]] = remaining[parent]
    return parents


def _second_wgd_path(parents: np.ndarray, doubled: np.ndarray) -> list[tuple[int, int, int]]:
    """Find a path containing two WGD edges, including the intervening ordinary edges."""
    for child in np.flatnonzero(doubled):
        node = int(child)
        path = []
        while node:
            parent = int(parents[node])
            edge_type = int(doubled[node])
            path.append((parent, node, edge_type))
            if edge_type and node != child:
                return path
            node = parent
    return []


def _lineage_arborescence(cost: np.ndarray, max_nodes: int = 512) -> tuple[float, np.ndarray]:
    """Find the cheapest rooted tree with at most one WGD on each lineage.

    Each unconstrained arborescence is a lower bound. A violating path must lose
    at least one of its typed edges. If the search budget is exhausted, return
    the best feasible tree found or a tree restricted to root-only WGD edges.
    """
    nodes = np.arange(1, len(cost))
    queue = []
    sequence = count()
    seen = set()
    best_cost = np.inf
    best_parents = None

    def enqueue(forbidden: frozenset) -> None:
        nonlocal best_cost, best_parents
        if forbidden in seen:
            return
        seen.add(forbidden)
        options = cost.copy()
        for edge in forbidden:
            options[edge] = np.inf
        cheapest = options.min(axis=2)
        parents = _minimum_arborescence(cheapest)
        if parents is not None:
            total = float(cheapest[parents[1:], nodes].sum())
            if total >= best_cost:
                return
            edge_types = np.zeros(len(cost), dtype=bool)
            edge_types[1:] = np.argmin(options[parents[1:], nodes], axis=1)
            path = _second_wgd_path(parents, edge_types)
            if path:
                heappush(queue, (total, next(sequence), forbidden, path))
            else:
                best_cost, best_parents = total, parents

    enqueue(frozenset())
    for _ in range(max_nodes):
        if not queue or queue[0][0] >= best_cost:
            break
        _, _, forbidden, path = heappop(queue)
        for edge in path:
            enqueue(forbidden | {edge})
    if queue and queue[0][0] < best_cost:
        restricted = cost[:, :, 0].copy()
        restricted[0] = np.minimum(restricted[0], cost[0, :, 1])
        parents = _minimum_arborescence(restricted)
        if parents is not None:
            total = float(restricted[parents[1:], nodes].sum())
            if total < best_cost:
                best_cost, best_parents = total, parents
    if best_parents is not None:
        return best_cost, best_parents
    raise ValueError("No diploid-rooted arborescence")


def _interval_edit_distance(
    parent_a: np.ndarray, parent_b: np.ndarray, child_a: np.ndarray, child_b: np.ndarray,
    contiguous: np.ndarray, scale: int,
) -> np.ndarray:
    """Count allele-copy edits once per contiguous run of identical copy differences."""
    da = child_a[None, :, :] - scale * parent_a[:, None, :]
    db = child_b[None, :, :] - scale * parent_b[:, None, :]
    starts = np.ones_like(da, dtype=bool)
    starts[..., 1:] = (~contiguous[1:] | (da[..., 1:] != da[..., :-1])
                       | (db[..., 1:] != db[..., :-1]))
    return np.sum((np.abs(da) + np.abs(db)) * starts, axis=-1)


def _resolve_tree_coherent_ploidies(
    modes: list[list[PloidyMode]],
    interval_segments: np.ndarray,
    contiguous: np.ndarray,
    cfg: CNASeekConfig,
) -> list[int]:
    """Optimize clone modes around a diploid root using single and clade scale moves."""
    if not modes:
        return []
    ones = np.ones(len(modes[0][0].a), dtype=int)
    all_modes = [[PloidyMode(2.0, ones, ones, 0.0)], *modes]
    size = len(all_modes)
    offsets = np.cumsum([0, *map(len, all_modes)])
    states = [mode for group in all_modes for mode in group]
    alleles_a = np.stack([mode.a[interval_segments] for mode in states])
    alleles_b = np.stack([mode.b[interval_segments] for mode in states])
    # Cache the edit costs for every pair of retained modes once across all moves.
    pair_cost = np.empty((len(states), len(states), 2))
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        for kind, scale in enumerate((1, 2)):
            distances = _interval_edit_distance(
                alleles_a[lo:hi], alleles_b[lo:hi], alleles_a, alleles_b, contiguous, scale,
            )
            pair_cost[lo:hi, :, kind] = cfg.tree_edit_penalty * distances + kind * cfg.tree_wgd_penalty

    @lru_cache(maxsize=1024)
    def evaluate(assignment: tuple[int, ...]) -> tuple[float, float, np.ndarray]:
        idx = offsets[:-1] + assignment
        costs = pair_cost[idx[:, None], idx[None, :]]
        costs[np.arange(size), np.arange(size)] = np.inf
        costs[:, 0] = np.inf
        edit_cost, parents = _lineage_arborescence(costs)
        return (sum(states[i].score for i in idx) - edit_cost,
                sum(states[i].tie_break for i in idx), parents)

    def better(new: tuple[float, float, np.ndarray], old: tuple[float, float, np.ndarray]) -> bool:
        return new[0] > old[0] + 1e-9 or (abs(new[0] - old[0]) <= 1e-9 and new[1] > old[1])

    allowed = []
    for group in all_modes:
        cutoff = max(mode.score for mode in group) - cfg.ploidy_lock_margin
        allowed.append([i for i, mode in enumerate(group) if mode.score >= cutoff])
    assignment = tuple(group[0] for group in allowed)
    current = evaluate(assignment)
    while True:
        best_assignment, best = assignment, current
        for node in range(1, size):
            for candidate in allowed[node]:
                if candidate != assignment[node]:
                    move = assignment[:node] + (candidate,) + assignment[node + 1:]
                    trial = evaluate(move)
                    if better(trial, best):
                        best_assignment, best = move, trial

        # Try coordinated scale changes on the current tree's clades and on all
        # unlocked clones. This can cross a barrier where each single flip costs edits.
        parents = current[2]
        clades = [{node} for node in range(size)]
        for node in range(1, size):
            ancestor = int(parents[node])
            while ancestor:
                clades[ancestor].add(node)
                ancestor = int(parents[ancestor])
        for group in [set(range(1, size)), *clades[1:]]:
            if len(group) < 2:
                continue
            for scale in (0.5, 2.0):
                move_list = list(assignment)
                for node in sorted(group):
                    target = scale * all_modes[node][assignment[node]].ploidy
                    closest = min(allowed[node], key=lambda i: abs(all_modes[node][i].ploidy - target))
                    if abs(all_modes[node][closest].ploidy - target) <= 0.20:
                        move_list[node] = closest
                move = tuple(move_list)
                if move != assignment:
                    trial = evaluate(move)
                    if better(trial, best):
                        best_assignment, best = move, trial
        if best_assignment == assignment:
            return list(assignment[1:])
        assignment, current = best_assignment, best
