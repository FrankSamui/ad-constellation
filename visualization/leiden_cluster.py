from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


class LeidenClusterer:
    """Small-graph community detection on a family graph with distance-constrained moves."""

    def __init__(self, distance_limit: float = 12.0, min_cluster_nodes: int = 3, resolution: float = 1.0, max_levels: int = 6, max_local_iterations: int = 24, granularity_value: int = 2) -> None:
        self.distance_limit = float(distance_limit)
        self.min_cluster_nodes = int(min_cluster_nodes)
        self.resolution = float(resolution)
        self.max_levels = int(max_levels)
        self.max_local_iterations = int(max_local_iterations)
        self.granularity_value = int(granularity_value)
        self._apply_granularity_parameters(self.granularity_value)

    def set_granularity(self, value: int) -> None:
        self.granularity_value = int(max(1, min(5, value)))
        self._apply_granularity_parameters(self.granularity_value)

    def _apply_granularity_parameters(self, value: int) -> None:
        resolution_map = {1: 1.55, 2: 1.15, 3: 0.90, 4: 0.68, 5: 0.50}
        self.resolution = float(resolution_map.get(int(value), 1.15))

    def cluster(
        self,
        node_items: Sequence[dict],
        edge_index: Optional[np.ndarray],
        edge_weight: Optional[np.ndarray],
    ) -> List[List[dict]]:
        nodes = list(node_items)
        if not nodes:
            return []
        if len(nodes) == 1:
            return [nodes]
        coords = np.asarray([node['coord'] for node in nodes], dtype=np.float64)
        scores = np.asarray([float(node.get('score_abs', 0.0)) for node in nodes], dtype=np.float64)
        node_ids = np.asarray([int(node['node_index']) for node in nodes], dtype=np.int64)
        index_map = {int(node_id): idx for idx, node_id in enumerate(node_ids)}
        adjacency = self._build_family_adjacency(index_map, edge_index, edge_weight)
        labels = self._run_leiden_style(adjacency, coords, scores)
        clusters = self._labels_to_clusters(labels, nodes)
        return clusters

    def _build_family_adjacency(self, index_map: Dict[int, int], edge_index: Optional[np.ndarray], edge_weight: Optional[np.ndarray]) -> np.ndarray:
        n_nodes = len(index_map)
        adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        if edge_index is None or edge_weight is None:
            return adjacency
        edge_index = np.asarray(edge_index, dtype=np.int64)
        edge_weight = np.asarray(edge_weight, dtype=np.float64).reshape(-1)
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            return adjacency
        for edge_id, (src, dst) in enumerate(edge_index.T):
            i = index_map.get(int(src))
            j = index_map.get(int(dst))
            if i is None or j is None or i == j:
                continue
            w = float(max(edge_weight[edge_id], 0.0)) if edge_id < edge_weight.size else 0.0
            if w <= 0.0:
                continue
            adjacency[i, j] += w
            adjacency[j, i] += w
        np.fill_diagonal(adjacency, 0.0)
        return adjacency

    def _run_leiden_style(self, adjacency: np.ndarray, coords: np.ndarray, scores: np.ndarray) -> np.ndarray:
        n_nodes = adjacency.shape[0]
        labels = np.arange(n_nodes, dtype=np.int64)
        if not np.any(adjacency > 0):
            return labels
        degree = adjacency.sum(axis=1)
        total_weight = max(float(degree.sum() / 2.0), 1e-8)
        for _ in range(self.max_local_iterations):
            moved = False
            order = np.argsort(-scores)
            for node in order:
                current = int(labels[node])
                neighbors = np.where(adjacency[node] > 0)[0].tolist()
                candidate_labels = {int(labels[idx]) for idx in neighbors}
                candidate_labels.add(current)
                best_label = current
                best_gain = 0.0
                for candidate in candidate_labels:
                    if candidate != current and not self._is_move_allowed(node, candidate, labels, coords):
                        continue
                    gain = self._modularity_gain(node, candidate, labels, adjacency, degree, total_weight)
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_label = candidate
                if best_label != current:
                    labels[node] = best_label
                    moved = True
            labels = self._compress_labels(labels)
            if not moved:
                break
        return self._refine(labels, adjacency, coords)

    def _modularity_gain(self, node: int, candidate: int, labels: np.ndarray, adjacency: np.ndarray, degree: np.ndarray, total_weight: float) -> float:
        candidate_mask = labels == candidate
        if candidate_mask[node]:
            candidate_mask = candidate_mask.copy()
            candidate_mask[node] = False
        weight_to_comm = float(adjacency[node, candidate_mask].sum())
        candidate_degree = float(degree[candidate_mask].sum())
        return weight_to_comm - self.resolution * degree[node] * candidate_degree / max(2.0 * total_weight, 1e-8)

    def _is_move_allowed(self, node: int, candidate: int, labels: np.ndarray, coords: np.ndarray) -> bool:
        member_indices = np.where(labels == candidate)[0]
        if member_indices.size == 0:
            return True
        node_coord = coords[node]
        distances = np.linalg.norm(coords[member_indices] - node_coord[None, :], axis=1)
        return bool(np.any(distances <= max(self.distance_limit, 1.0)))

    def _refine(self, labels: np.ndarray, adjacency: np.ndarray, coords: np.ndarray) -> np.ndarray:
        refined = labels.copy()
        next_label = int(refined.max()) + 1
        for label in np.unique(labels):
            members = np.where(labels == label)[0]
            if members.size <= 1:
                continue
            components = self._find_components(adjacency[np.ix_(members, members)], coords[members])
            if len(components) <= 1:
                continue
            for component in components[1:]:
                refined[members[np.asarray(component, dtype=np.int64)]] = next_label
                next_label += 1
        return self._compress_labels(refined)

    def _find_components(self, sub_adjacency: np.ndarray, sub_coords: np.ndarray) -> List[List[int]]:
        visited = np.zeros(sub_adjacency.shape[0], dtype=bool)
        components: List[List[int]] = []
        for start in range(sub_adjacency.shape[0]):
            if visited[start]:
                continue
            stack = [start]
            component: List[int] = []
            visited[start] = True
            while stack:
                node = stack.pop()
                component.append(node)
                neighbors = np.where(sub_adjacency[node] > 0)[0].tolist()
                for neighbor in neighbors:
                    if visited[neighbor]:
                        continue
                    if np.linalg.norm(sub_coords[node] - sub_coords[neighbor]) > max(self.distance_limit * 1.2, 1.0):
                        continue
                    visited[neighbor] = True
                    stack.append(neighbor)
            components.append(component)
        return components

    @staticmethod
    def _compress_labels(labels: np.ndarray) -> np.ndarray:
        unique = np.unique(labels)
        mapping = {int(label): idx for idx, label in enumerate(unique.tolist())}
        return np.asarray([mapping[int(label)] for label in labels], dtype=np.int64)

    def _labels_to_clusters(self, labels: np.ndarray, nodes: Sequence[dict]) -> List[List[dict]]:
        groups: List[List[dict]] = []
        for label in np.unique(labels):
            cluster = [nodes[idx] for idx in np.where(labels == label)[0].tolist()]
            if len(cluster) < self.min_cluster_nodes:
                continue
            groups.append(sorted(cluster, key=lambda item: float(item.get('score_abs', 0.0)), reverse=True))
        groups.sort(key=lambda cluster: float(np.mean([item.get('score_abs', 0.0) for item in cluster])), reverse=True)
        return groups
