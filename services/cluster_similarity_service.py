"""Cluster-level similarity scoring for constellation macro-patterns."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np

from utils.classification_targets import map_binary_label_to_target


DEFAULT_FEATURE_NAMES: List[str] = [
    'node_count',
    'family_density',
    'mean_abs_score',
    'sign_balance',
    'mean_edge_weight',
    'center_x',
    'center_y',
    'center_z',
]


class ClusterSimilarityService:
    """Load pre-trained cluster similarity bundles and score cluster records."""

    @staticmethod
    def _display_cluster_label(label: object, classification_target: str = 'pMCI/sMCI') -> str:
        return map_binary_label_to_target(label, classification_target)

    def __init__(self, cluster_similarity_root: str) -> None:
        """Initialize the bundle root and in-memory bundle cache."""
        self.cluster_similarity_root = Path(cluster_similarity_root)
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _cache_key(self, model_key: str, combo_key: str) -> str:
        return f'{str(model_key).strip()}::{str(combo_key).strip()}'

    def _bundle_dir(self, model_key: str, combo_key: str) -> Path:
        return self.cluster_similarity_root / str(model_key).strip() / str(combo_key).strip()

    @staticmethod
    def _required_paths(model_dir: Path) -> List[Path]:
        return [
            model_dir / 'selected_model.joblib',
            model_dir / 'selected_model_meta.json',
            model_dir / 'evaluation.json',
            model_dir / 'feature_spec.json',
        ]

    def has_bundle(self, model_key: str, combo_key: str) -> bool:
        """Return whether all required files exist for one cluster bundle."""
        model_dir = self._bundle_dir(model_key, combo_key)
        return all(path.exists() for path in self._required_paths(model_dir))

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            if value is None:
                return float(default)
            if isinstance(value, str) and not value.strip():
                return float(default)
            return float(value)
        except Exception:
            return float(default)

    @staticmethod
    def _get_nodes(record: Dict[str, Any]) -> List[Dict[str, Any]]:
        nodes = record.get('nodes')
        if isinstance(nodes, list):
            return [node for node in nodes if isinstance(node, dict)]
        return []

    @staticmethod
    def _get_edges(record: Dict[str, Any]) -> List[Dict[str, Any]]:
        edges = record.get('edges')
        if isinstance(edges, list):
            return [edge for edge in edges if isinstance(edge, dict)]
        return []

    def _compute_node_count(self, record: Dict[str, Any], nodes: List[Dict[str, Any]]) -> float:
        if 'node_count' in record:
            return self._safe_float(record.get('node_count'), float(len(nodes)))
        return float(len(nodes))

    def _compute_family_density(self, record: Dict[str, Any], nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> float:
        if 'family_density' in record:
            return self._safe_float(record.get('family_density'), 0.0)
        node_count = max(self._compute_node_count(record, nodes), 0.0)
        denominator = max(node_count * max(node_count - 1.0, 1.0) / 2.0, 1.0)
        return float(len(edges)) / denominator

    def _compute_mean_abs_score(self, record: Dict[str, Any], nodes: List[Dict[str, Any]]) -> float:
        if 'mean_abs_score' in record:
            return self._safe_float(record.get('mean_abs_score'), 0.0)
        values = [self._safe_float(node.get('score_abs'), 0.0) for node in nodes]
        return float(np.mean(values)) if values else 0.0

    def _compute_mean_signed_score(self, record: Dict[str, Any], nodes: List[Dict[str, Any]]) -> float:
        if 'mean_signed_score' in record:
            return self._safe_float(record.get('mean_signed_score'), 0.0)
        values = [self._safe_float(node.get('score_signed'), 0.0) for node in nodes]
        return float(np.mean(values)) if values else 0.0

    def _compute_mean_edge_weight(self, edges: List[Dict[str, Any]]) -> float:
        values = [self._safe_float(edge.get('family_weight'), 0.0) for edge in edges]
        return float(np.mean(values)) if values else 0.0

    def _compute_center(self, record: Dict[str, Any], nodes: List[Dict[str, Any]]) -> Tuple[float, float, float]:
        center = record.get('center')
        if isinstance(center, (list, tuple)) and len(center) >= 3:
            return (
                self._safe_float(center[0], 0.0),
                self._safe_float(center[1], 0.0),
                self._safe_float(center[2], 0.0),
            )
        coords: List[Tuple[float, float, float]] = []
        for node in nodes:
            coord = node.get('coord')
            if isinstance(coord, (list, tuple)) and len(coord) >= 3:
                coords.append(
                    (
                        self._safe_float(coord[0], 0.0),
                        self._safe_float(coord[1], 0.0),
                        self._safe_float(coord[2], 0.0),
                    )
                )
        if not coords:
            return 0.0, 0.0, 0.0
        array = np.asarray(coords, dtype=float)
        mean_coord = array.mean(axis=0)
        return float(mean_coord[0]), float(mean_coord[1]), float(mean_coord[2])

    def _extract_feature_row(self, record: Dict[str, Any]) -> Dict[str, float]:
        nodes = self._get_nodes(record)
        edges = self._get_edges(record)
        node_count = self._compute_node_count(record, nodes)
        family_density = self._compute_family_density(record, nodes, edges)
        mean_abs_score = self._compute_mean_abs_score(record, nodes)
        mean_signed_score = self._compute_mean_signed_score(record, nodes)
        sign_balance = mean_signed_score / max(abs(mean_abs_score), 1e-6)
        mean_edge_weight = self._compute_mean_edge_weight(edges)
        center_x, center_y, center_z = self._compute_center(record, nodes)
        return {
            'node_count': float(node_count),
            'family_density': float(family_density),
            'mean_abs_score': float(mean_abs_score),
            'sign_balance': float(sign_balance),
            'mean_edge_weight': float(mean_edge_weight),
            'center_x': float(center_x),
            'center_y': float(center_y),
            'center_z': float(center_z),
        }

    @staticmethod
    def _read_json_object(path: Path) -> Dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except Exception as exc:
            raise ValueError(f'Failed to read JSON file {path}: {exc}') from exc
        if not isinstance(payload, dict):
            raise ValueError(f'JSON file must contain an object: {path}')
        return payload

    @staticmethod
    def _read_joblib_object(path: Path) -> Any:
        try:
            return joblib.load(path)
        except Exception as exc:
            raise ValueError(f'Failed to read joblib file {path}: {exc}') from exc

    @staticmethod
    def _validate_model_artifact(model_artifact: Any, model_dir: Path) -> Dict[str, Any]:
        if not isinstance(model_artifact, dict):
            raise ValueError(f'selected_model.joblib must contain a dictionary in {model_dir}.')
        estimator = model_artifact.get('estimator')
        if estimator is None:
            raise ValueError(f'selected_model.joblib is missing estimator in {model_dir}.')
        if not hasattr(estimator, 'predict_proba') and not hasattr(estimator, 'decision_function'):
            raise ValueError(f'estimator must provide predict_proba or decision_function in {model_dir}.')
        return model_artifact

    @staticmethod
    def _validate_feature_names(feature_names: Any, model_dir: Path) -> List[str]:
        if feature_names is None:
            return list(DEFAULT_FEATURE_NAMES)
        if not isinstance(feature_names, (list, tuple)):
            raise ValueError(f'feature_names must be a list in {model_dir}.')
        normalized = [str(name).strip() for name in feature_names if str(name).strip()]
        if not normalized:
            return list(DEFAULT_FEATURE_NAMES)
        if len(normalized) != len(feature_names):
            raise ValueError(f'feature_names contains empty entries in {model_dir}.')
        return normalized

    def require_bundle(self, model_key: str, combo_key: str) -> Dict[str, Any]:
        """Load and cache the cluster similarity bundle for one parameter pair."""
        cache_key = self._cache_key(model_key, combo_key)
        if cache_key in self._cache:
            return self._cache[cache_key]

        model_dir = self._bundle_dir(model_key, combo_key)
        required = self._required_paths(model_dir)
        missing = [str(path.name) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f'Cluster macro bundle for {model_key}/{combo_key} is incomplete under {model_dir}: ' + ', '.join(missing)
            )

        try:
            model_artifact = self._validate_model_artifact(self._read_joblib_object(model_dir / 'selected_model.joblib'), model_dir)
            selected_model_meta = self._read_json_object(model_dir / 'selected_model_meta.json')
            evaluation = self._read_json_object(model_dir / 'evaluation.json')
            feature_spec = self._read_json_object(model_dir / 'feature_spec.json')
            experiment_config_path = model_dir / 'experiment_config.json'
            experiment_config = self._read_json_object(experiment_config_path) if experiment_config_path.exists() else {}
            feature_names = self._validate_feature_names(
                model_artifact.get('feature_names') or selected_model_meta.get('feature_names') or DEFAULT_FEATURE_NAMES,
                model_dir,
            )
            classification_threshold = self._safe_float(
                model_artifact.get('classification_threshold', selected_model_meta.get('classification_threshold', 0.5)),
                0.5,
            )
            if not 0.0 < classification_threshold < 1.0:
                raise ValueError('classification_threshold must be within (0, 1).')
        except Exception as exc:
            raise RuntimeError(f'Cluster macro bundle for {model_key}/{combo_key} is invalid under {model_dir}: {exc}') from exc

        bundle = {
            'model_artifact': model_artifact,
            'selected_model_meta': selected_model_meta,
            'evaluation': evaluation,
            'feature_spec': feature_spec,
            'experiment_config': experiment_config,
            'feature_names': feature_names,
            'classification_threshold': classification_threshold,
            'positive_label': str(model_artifact.get('positive_label', evaluation.get('positive_label', 'positive'))),
            'negative_label': str(model_artifact.get('negative_label', evaluation.get('negative_label', 'negative'))),
            'selected_model_family': str(model_artifact.get('selected_model_family', evaluation.get('selected_model_family', 'unknown'))),
            'selected_family_variant': str(model_artifact.get('selected_family_variant', evaluation.get('selected_family_variant', 'unknown'))),
            'model_dir': str(model_dir),
        }
        self._cache[cache_key] = bundle
        return bundle

    @staticmethod
    def _predict_positive_probability(estimator: Any, x: np.ndarray) -> np.ndarray:
        if hasattr(estimator, 'predict_proba'):
            proba = estimator.predict_proba(x)
            if getattr(proba, 'ndim', 0) != 2 or proba.shape[1] != 2:
                raise ValueError('Binary classification probability output is required.')
            return np.asarray(proba[:, 1], dtype=float)
        if hasattr(estimator, 'decision_function'):
            decision = np.asarray(estimator.decision_function(x), dtype=float)
            return 1.0 / (1.0 + np.exp(-decision))
        raise ValueError('The estimator does not provide predict_proba or decision_function.')

    @staticmethod
    def _ordered_feature_values(feature_names: Sequence[str], feature_row: Dict[str, float]) -> List[float]:
        return [float(feature_row.get(name, 0.0)) for name in feature_names]

    def annotate_clusters(
        self,
        model_key: str,
        combo_key: str,
        cluster_records: Iterable[Dict[str, Any]],
        classification_target: str = 'pMCI/sMCI',
    ) -> List[Dict[str, Any]]:
        """Annotate cluster records with similarity-model probabilities and labels."""
        bundle = self.require_bundle(model_key, combo_key)
        try:
            model_artifact = dict(bundle['model_artifact'])
            estimator = model_artifact['estimator']
        except Exception as exc:
            raise RuntimeError(f'Cluster macro bundle for {model_key}/{combo_key} has an invalid model artifact: {exc}') from exc
        feature_names = list(bundle['feature_names'])
        threshold = float(bundle['classification_threshold'])
        positive_label = str(bundle['positive_label'])
        negative_label = str(bundle['negative_label'])
        evaluation = dict(bundle.get('evaluation', {}))

        annotated: List[Dict[str, Any]] = []
        for cluster in cluster_records:
            try:
                feature_row = self._extract_feature_row(cluster)
                feature_values = self._ordered_feature_values(feature_names, feature_row)
                feature_array = np.asarray([feature_values], dtype=float)
                positive_probability = float(self._predict_positive_probability(estimator, feature_array)[0])
            except Exception as exc:
                cluster_index = cluster.get('cluster_index', 'unknown') if isinstance(cluster, dict) else 'unknown'
                raise RuntimeError(
                    f'Cluster macro prediction failed for {model_key}/{combo_key}, cluster {cluster_index}: {exc}'
                ) from exc
            negative_probability = float(max(0.0, min(1.0, 1.0 - positive_probability)))
            predicted_is_positive = positive_probability >= threshold
            predicted_label = positive_label if predicted_is_positive else negative_label
            predicted_label_display = self._display_cluster_label(predicted_label, classification_target)
            predicted_probability = positive_probability if predicted_is_positive else negative_probability
            annotated.append(
                {
                    **cluster,
                    **feature_row,
                    'similarity_analysis': 'available',
                    'cluster_predicted_label': predicted_label_display,
                    'cluster_predicted_label_raw': predicted_label,
                    'cluster_predicted_confidence': float(predicted_probability),
                    'cluster_positive_probability': float(positive_probability),
                    'cluster_negative_probability': float(negative_probability),
                    'cluster_classification_threshold': float(threshold),
                    'cluster_model_family': str(bundle['selected_model_family']),
                    'cluster_model_variant': str(bundle['selected_family_variant']),
                    'cluster_val_auc': evaluation.get('val_auc_mean'),
                    'cluster_test_auc': evaluation.get('test_auc'),
                }
            )
        return annotated
