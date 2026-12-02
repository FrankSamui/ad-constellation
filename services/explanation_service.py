"""Service for generating attribution summaries from inference outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np
import torch

from explain.aggregation import (
    aggregate_tab_by_roi,
    aggregate_tab_categories,
    attribution_alpha_denominator,
    normalized_attribution_alpha,
)
from explain.ig import IntegratedGradientsRunner
from explain.stats import evaluate_significance
from services.inference_service import InferenceResult


ProgressCallback = Callable[[int, str, Mapping[str, object]], None]


def _report_progress(callback: Optional[ProgressCallback], value: int, key: str, **kwargs: object) -> None:
    if callback is not None:
        callback(int(value), str(key), dict(kwargs))


@dataclass
class ExplanationResult:
    """Container holding tabular, graph, and display-space explanation artifacts."""
    tab_attributions: np.ndarray
    tab_significance_mask: np.ndarray
    gat_attributions: np.ndarray
    gat_significance_mask: np.ndarray
    roi_items: List[Dict[str, Any]]
    category_items: List[Dict[str, Any]]
    gat_nodes: List[Dict[str, Any]]
    significant_node_count: int
    graph_mean_score: float
    analysis_precision_label: str
    tab_alpha_denominator: float
    graph_alpha_denominator: float
    classification_target: str = 'pMCI/sMCI'
    display_gat_nodes: List[Dict[str, Any]] = field(default_factory=list)
    gm_display_gat_nodes: List[Dict[str, Any]] = field(default_factory=list)
    native_roi_masks: Dict[int, np.ndarray] = field(default_factory=dict)
    gm_roi_masks: Dict[int, np.ndarray] = field(default_factory=dict)
    display_node_voxel_sets: Dict[int, Any] = field(default_factory=dict)
    gm_display_node_voxel_sets: Dict[int, Any] = field(default_factory=dict)


class ExplanationService:
    """Run integrated gradients and aggregate the resulting explanation signals."""

    def __init__(
        self,
        repeats: int = 64,
        n_steps: int = 64,
        sigma_tab: float = 0.05,
        sigma_gat: float = 0.03,
        alpha: float = 0.05,
        min_abs_t: float = 2.0,
    ) -> None:
        """Configure the explanation backend and significance thresholds."""
        self.repeats = int(repeats)
        self.n_steps = int(n_steps)
        self.sigma_tab = float(sigma_tab)
        self.sigma_gat = float(sigma_gat)
        self.alpha = float(alpha)
        self.min_abs_t = float(min_abs_t)
        self.ig_runner = IntegratedGradientsRunner(n_steps=self.n_steps)

    def _resolve_runtime_ig_params(self, device: torch.device) -> tuple[int, int]:
        _ = device
        return self.repeats, self.n_steps

    def configure_precision(self, repeats: int, n_steps: int) -> None:
        self.repeats = int(repeats)
        self.n_steps = int(n_steps)
        self.ig_runner.n_steps = int(n_steps)

    def explain(
        self,
        inference_result: InferenceResult,
        progress_callback: Optional[ProgressCallback] = None,
        analysis_precision_label: str = 'Medium',
    ) -> ExplanationResult:
        """Generate tabular and graph explanations for one inference result."""
        bundle = inference_result.bundle
        model = bundle.model
        edge_index = bundle.edge_index.to(bundle.device)
        edge_attr = bundle.edge_attr.to(bundle.device)
        batch = torch.zeros(inference_result.graph_input.size(0), dtype=torch.long, device=bundle.device)
        runtime_repeats, runtime_n_steps = self._resolve_runtime_ig_params(bundle.device)
        self.ig_runner.n_steps = int(runtime_n_steps)

        def score_from_tab(x_tab: torch.Tensor) -> torch.Tensor:
            logits, _, _ = model(inference_result.graph_input, x_tab, edge_index, edge_attr, batch)
            return torch.sigmoid(logits.squeeze())

        def score_from_graph(x_img: torch.Tensor) -> torch.Tensor:
            logits, _, _ = model(x_img, inference_result.tab_input, edge_index, edge_attr, batch)
            return torch.sigmoid(logits.squeeze())

        tab_baseline = torch.zeros_like(inference_result.tab_input)
        graph_baseline = torch.zeros_like(inference_result.graph_input)

        _report_progress(progress_callback, 78, 'progress_computing_tabular_attributions')
        tab_ig = self.ig_runner.run_repeated(
            inference_result.tab_input,
            tab_baseline,
            runtime_repeats,
            self.sigma_tab,
            score_from_tab,
            progress_callback=(
                None
                if progress_callback is None
                else lambda done, total: _report_progress(
                    progress_callback,
                    78 + int(6 * done / max(total, 1)),
                    'progress_computing_tabular_attributions_count',
                    current=done,
                    total=total,
                )
            ),
        )

        _report_progress(progress_callback, 84, 'progress_computing_graph_attributions')
        graph_ig = self.ig_runner.run_repeated(
            inference_result.graph_input,
            graph_baseline,
            runtime_repeats,
            self.sigma_gat,
            score_from_graph,
            progress_callback=(
                None
                if progress_callback is None
                else lambda done, total: _report_progress(
                    progress_callback,
                    84 + int(8 * done / max(total, 1)),
                    'progress_computing_graph_attributions_count',
                    current=done,
                    total=total,
                )
            ),
        )

        _report_progress(progress_callback, 92, 'progress_evaluating_significance')
        tab_stats = evaluate_significance(tab_ig.samples.squeeze(1), alpha=self.alpha, min_abs_t=self.min_abs_t)
        graph_stats = evaluate_significance(graph_ig.samples.squeeze(-1), alpha=self.alpha, min_abs_t=self.min_abs_t)

        tab_attr = tab_stats.mean_ig.squeeze(0) if tab_stats.mean_ig.ndim > 1 else tab_stats.mean_ig
        gat_attr = graph_stats.mean_ig
        tab_mask = tab_stats.significant_mask.squeeze(0) if tab_stats.significant_mask.ndim > 1 else tab_stats.significant_mask
        gat_mask = graph_stats.significant_mask

        _report_progress(progress_callback, 96, 'progress_aggregating_explanation_outputs')
        tab_alpha_denominator = attribution_alpha_denominator(tab_attr)
        graph_alpha_denominator = attribution_alpha_denominator(gat_attr)
        roi_items = aggregate_tab_by_roi(
            bundle.feature_columns,
            tab_attr,
            tab_mask,
            bundle.roi_feature_map,
            alpha_denominator=tab_alpha_denominator,
        )
        category_items = aggregate_tab_categories(
            bundle.feature_columns,
            tab_attr,
            tab_mask,
            bundle.roi_feature_map,
            alpha_denominator=tab_alpha_denominator,
        )
        gat_nodes = self._collect_gat_nodes(
            bundle.node_coords,
            bundle.node_roi_ids,
            gat_attr,
            gat_mask,
            alpha_denominator=graph_alpha_denominator,
        )

        _report_progress(progress_callback, 98, 'progress_preparing_visualization_payloads')
        return ExplanationResult(
            tab_attributions=np.asarray(tab_attr),
            tab_significance_mask=np.asarray(tab_mask),
            gat_attributions=np.asarray(gat_attr),
            gat_significance_mask=np.asarray(gat_mask),
            roi_items=roi_items,
            category_items=category_items,
            gat_nodes=gat_nodes,
            significant_node_count=len(gat_nodes),
            graph_mean_score=float(np.mean(np.abs(np.asarray(gat_attr).reshape(-1)))) if np.asarray(gat_attr).size else 0.0,
            analysis_precision_label=str(analysis_precision_label),
            tab_alpha_denominator=float(tab_alpha_denominator),
            graph_alpha_denominator=float(graph_alpha_denominator),
            classification_target=str(getattr(inference_result, 'classification_target', 'pMCI/sMCI')),
        )

    @staticmethod
    def _collect_gat_nodes(
        node_coords: np.ndarray,
        node_roi_ids: np.ndarray,
        attributions: np.ndarray,
        significance_mask: np.ndarray,
        alpha_denominator: float | None = None,
    ) -> List[Dict[str, Any]]:
        items = []
        flat_attr = np.asarray(attributions).reshape(-1)
        flat_mask = np.asarray(significance_mask).reshape(-1)
        denominator = attribution_alpha_denominator(flat_attr) if alpha_denominator is None else float(alpha_denominator)
        for idx, coord in enumerate(np.asarray(node_coords)):
            if idx >= len(flat_mask) or not bool(flat_mask[idx]):
                continue
            score_signed = float(flat_attr[idx])
            score_abs = float(abs(flat_attr[idx]))
            items.append(
                {
                    'node_index': int(idx),
                    'coord': [int(coord[0]), int(coord[1]), int(coord[2])],
                    'roi_id': int(node_roi_ids[idx]),
                    'score_signed': score_signed,
                    'score_abs': score_abs,
                    'score_alpha': normalized_attribution_alpha(score_signed, denominator),
                }
            )
        items.sort(key=lambda item: abs(float(item.get('score_signed', 0.0))), reverse=True)
        return items
