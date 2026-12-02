"""Service for running one case through the deployed classification model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

import numpy as np
import torch

from model_runtime.runtime_bundle import RuntimeBundle, RuntimeBundleLoader
from services.case_loader import LoadedCase
from utils.classification_targets import get_target_labels
from utils.excel_utils import reorder_feature_vector
from utils.nii_utils import validate_expected_shape


ProgressCallback = Callable[[int, str, Mapping[str, object]], None]


def _report_progress(callback: Optional[ProgressCallback], value: int, key: str, **kwargs: object) -> None:
    if callback is not None:
        callback(int(value), str(key), dict(kwargs))


@dataclass
class InferenceResult:
    """Structured inference outputs required by the UI and explanation pipeline."""
    subject: str
    probability: float
    predicted_label: str
    classification_target: str
    confidence: float
    tab_input: torch.Tensor
    graph_input: torch.Tensor
    raw_logits: float
    bundle: RuntimeBundle
    feature_frame: Dict[str, float]
    model_key: str
    explain_graph_payload: Dict[str, Any]


class InferenceService:
    """Coordinate runtime bundle loading, tensor preparation, and prediction."""

    def __init__(self, bundle_loader: RuntimeBundleLoader) -> None:
        """Store the runtime bundle loader used for subsequent case evaluation."""
        self.bundle_loader = bundle_loader

    @staticmethod
    def build_model_key(bundle: RuntimeBundle) -> str:
        """Return the canonical model key embedded in the runtime bundle."""
        bundle_key = str(getattr(bundle, 'model_key', '')).strip()
        if not bundle_key:
            raise ValueError('Runtime bundle is missing model_key.')
        return bundle_key

    @staticmethod
    def compute_frontend_confidence(probability: float, threshold: float) -> float:
        """Convert the raw probability into the symmetric UI confidence score."""
        p = float(probability)
        t = float(threshold)
        if not 0.0 < t < 1.0:
            raise ValueError('The decision threshold must be within (0, 1).')
        if p >= t:
            value = 0.5 + 0.5 * (p - t) / max(1.0 - t, 1e-8)
        else:
            value = 0.5 + 0.5 * (t - p) / max(t, 1e-8)
        return float(min(max(value, 0.5), 1.0))

    def run_case(
        self,
        loaded_case: LoadedCase,
        progress_callback: Optional[ProgressCallback] = None,
        classification_target: str = 'pMCI/sMCI',
    ) -> InferenceResult:
        """Run the full inference pipeline for one validated subject case."""
        _report_progress(progress_callback, 5, 'progress_loading_model_resources')
        bundle = self.bundle_loader.get_bundle()

        _report_progress(progress_callback, 15, 'progress_validating_input_data')
        validate_expected_shape(loaded_case.gm_array, bundle.model_config['expected_nii_shape'])

        _report_progress(progress_callback, 28, 'progress_preparing_tabular_features')
        feature_df = reorder_feature_vector(loaded_case.excel_row, bundle.feature_columns)
        tab_scaled = bundle.tab_scaler.transform(feature_df.values)

        _report_progress(progress_callback, 40, 'progress_sampling_voxel_nodes')
        node_values = self._sample_nodes(loaded_case.gm_array, bundle.node_coords)
        graph_scaled = bundle.voxel_scaler.transform(node_values.reshape(1, -1))

        _report_progress(progress_callback, 55, 'progress_building_model_tensors')
        tab_tensor = torch.tensor(tab_scaled, dtype=torch.float32, device=bundle.device)
        graph_tensor = torch.tensor(graph_scaled.reshape(-1, 1), dtype=torch.float32, device=bundle.device)
        batch = torch.zeros(graph_tensor.size(0), dtype=torch.long, device=bundle.device)
        edge_index = bundle.edge_index.to(bundle.device)
        edge_attr = bundle.edge_attr.to(bundle.device)

        _report_progress(progress_callback, 68, 'progress_running_classification')
        with torch.no_grad():
            logits, _, _ = bundle.model(graph_tensor, tab_tensor, edge_index, edge_attr, batch)
            probability = float(torch.sigmoid(logits.squeeze()).item())

        if hasattr(bundle.model, 'explain_graph_payload'):
            with torch.no_grad():
                explain_graph_payload = bundle.model.explain_graph_payload(graph_tensor, edge_index, edge_attr, batch)
        else:
            base_edge_attr = edge_attr[:, 0] if edge_attr is not None and edge_attr.dim() > 1 else edge_attr
            explain_graph_payload = {
                'graph_encoder_type': str(bundle.model_config.get('graph_encoder_type', 'gcn')).lower().strip(),
                'edge_index': edge_index,
                'base_edge_attr': base_edge_attr,
                'effective_edge_weight': base_edge_attr,
                'node_embedding_l1': None,
                'node_embedding_l2': None,
                'attention_payload': None,
                'relation_payload': None,
                'family_edge_weight': None,
                'graph_embedding': None,
            }

        _report_progress(progress_callback, 75, 'progress_packaging_outputs')
        confidence = self.compute_frontend_confidence(probability, bundle.threshold)
        positive_label, negative_label = get_target_labels(classification_target)
        predicted_label = positive_label if probability >= bundle.threshold else negative_label
        return InferenceResult(
            subject=loaded_case.subject,
            probability=probability,
            predicted_label=predicted_label,
            classification_target=str(classification_target),
            confidence=confidence,
            tab_input=tab_tensor,
            graph_input=graph_tensor,
            raw_logits=float(logits.squeeze().item()),
            bundle=bundle,
            feature_frame={col: float(feature_df.iloc[0][col]) for col in feature_df.columns},
            model_key=self.build_model_key(bundle),
            explain_graph_payload=explain_graph_payload,
        )

    @staticmethod
    def _sample_nodes(nii_array: np.ndarray, node_coords: np.ndarray) -> np.ndarray:
        """Sample GM voxel values at the trained graph-node coordinates."""
        values = []
        max_x, max_y, max_z = np.array(nii_array.shape) - 1
        for coord in np.asarray(node_coords, dtype=int):
            x = int(min(max(coord[0], 0), max_x))
            y = int(min(max(coord[1], 0), max_y))
            z = int(min(max(coord[2], 0), max_z))
            values.append(float(nii_array[x, y, z]))
        return np.asarray(values, dtype=np.float32)
