from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from utils.app_paths import APP_PATHS
from utils.torch_utils import get_device


REQUIRED_MODEL_FILES = [
    'best_model.pt',
    'model_config.json',
    'feature_columns.json',
    'tab_scaler.pkl',
    'voxel_scaler.pkl',
    'node_coords.npy',
    'node_roi_ids.npy',
    'edge_index.pt',
    'edge_attr.pt',
    'decision_threshold.json',
    'roi_feature_map.json',
    'rlpba40.nii',
    'roi_label_map.json',
]
REQUIRED_MODEL_SUBDIRECTORIES = ('classifier', 'cluster_similarity')


@dataclass
class RuntimeBundle:
    model_path: str
    model_key: str
    model_dir: str
    device: torch.device
    model: torch.nn.Module
    model_config: Dict[str, Any]
    feature_columns: List[str]
    tab_scaler: Any
    voxel_scaler: Any
    node_coords: np.ndarray
    node_roi_ids: np.ndarray
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    threshold: float
    roi_feature_map: Dict[str, Any]
    roi_label_map: Dict[str, Any]
    atlas_path: str


class RuntimeBundleLoader:
    """Load and validate deployment bundles stored under <bundle>/model/."""

    def __init__(self, model_path: str = str(APP_PATHS.model_dir / 'pmci_smci'), model_key: str = '') -> None:
        self.model_path = model_path
        self.model_key = model_key
        self._bundle: Optional[RuntimeBundle] = None

    def set_model_path(self, model_path: str) -> None:
        self.model_path = model_path
        self._bundle = None

    def set_model_key(self, model_key: str) -> None:
        self.model_key = str(model_key).strip()
        self._bundle = None

    def configure(self, *, model_path: str, model_key: str) -> None:
        self.model_path = model_path
        self.model_key = str(model_key).strip()
        self._bundle = None

    def get_bundle(self) -> RuntimeBundle:
        if self._bundle is None:
            self._bundle = self._load_bundle(self.model_path, self.model_key)
        return self._bundle

    def available_model_keys(self) -> List[str]:
        return self.available_model_keys_from_path(self.model_path)

    @classmethod
    def available_model_keys_from_path(cls, model_path: str) -> List[str]:
        try:
            classifier_root = cls.resolve_classifier_root(model_path)
        except Exception:
            return []
        return cls._list_valid_model_dirs(classifier_root)

    @staticmethod
    def _read_json(path: Path) -> Dict[str, Any]:
        try:
            with path.open('r', encoding='utf-8') as file_obj:
                payload = json.load(file_obj)
        except Exception as exc:
            raise ValueError(f'Failed to read JSON file {path}: {exc}') from exc
        if not isinstance(payload, dict):
            raise ValueError(f'JSON file must contain an object: {path}')
        return payload

    @staticmethod
    def _read_pickle(path: Path) -> Any:
        try:
            with path.open('rb') as file_obj:
                return pickle.load(file_obj)
        except Exception as exc:
            raise ValueError(f'Failed to read pickle file {path}: {exc}') from exc

    @staticmethod
    def _load_numpy_array(path: Path) -> np.ndarray:
        try:
            return np.load(path)
        except Exception as exc:
            raise ValueError(f'Failed to read NumPy file {path}: {exc}') from exc

    @staticmethod
    def _load_torch_object(path: Path, *, map_location: torch.device) -> Any:
        try:
            return torch.load(path, map_location=map_location)
        except Exception as exc:
            raise ValueError(f'Failed to read torch file {path}: {exc}') from exc

    @classmethod
    def _is_valid_model_dir(cls, model_dir: Path) -> bool:
        return all((model_dir / name).exists() for name in REQUIRED_MODEL_FILES)

    @classmethod
    def resolve_model_path(cls, model_path: str) -> str:
        candidate = Path(model_path).expanduser().resolve()
        missing_dirs = [name for name in REQUIRED_MODEL_SUBDIRECTORIES if not (candidate / name).is_dir()]
        if missing_dirs:
            required_layout = '\n'.join(
                [
                    'Expected layout:',
                    '  model/pmci_smci/classifier/<model_key>/...',
                    '  model/pmci_smci/cluster_similarity/<model_key>/<combo_key>/...',
                ]
            )
            missing_text = ', '.join(missing_dirs)
            raise FileNotFoundError(
                f'Unable to use the selected model path: {candidate}\n'
                f'Missing subdirectories: {missing_text}\n\n{required_layout}'
            )
        return str(candidate)

    @classmethod
    def suggest_classifier_root(cls, model_path: str) -> str:
        return str(Path(cls.resolve_model_path(model_path)) / 'classifier')

    @classmethod
    def resolve_classifier_root(cls, model_path: str) -> str:
        classifier_root = Path(cls.suggest_classifier_root(model_path))
        if not classifier_root.is_dir():
            raise FileNotFoundError(f'Classifier directory was not found: {classifier_root}')
        return str(classifier_root)

    @classmethod
    def suggest_cluster_similarity_root(cls, model_path: str) -> str:
        return str(Path(cls.resolve_model_path(model_path)) / 'cluster_similarity')

    @classmethod
    def resolve_cluster_similarity_root(cls, model_path: str) -> str:
        cluster_similarity_root = Path(cls.suggest_cluster_similarity_root(model_path))
        if not cluster_similarity_root.is_dir():
            raise FileNotFoundError(f'Cluster similarity directory was not found: {cluster_similarity_root}')
        return str(cluster_similarity_root)

    @classmethod
    def read_feature_columns(cls, model_path: str, model_key: str) -> List[str]:
        """Read feature_columns.json without loading the full runtime bundle."""
        resolved_model_path = cls.resolve_model_path(model_path)
        model_dir = Path(cls._resolve_model_dir(resolved_model_path, model_key))
        return list(cls._validate_feature_columns(cls._read_json(model_dir / 'feature_columns.json'), model_dir))

    @classmethod
    def _resolve_model_dir(cls, model_path: str, model_key: str) -> str:
        model_key = str(model_key).strip()
        if not model_key:
            raise ValueError('A model key is required.')

        classifier_root = Path(cls.resolve_classifier_root(model_path))
        model_dir = classifier_root / model_key
        if not model_dir.is_dir():
            available = cls._list_valid_model_dirs(str(classifier_root))
            detail = ', '.join(available) if available else 'none'
            raise FileNotFoundError(
                f'Model key "{model_key}" was not found under {classifier_root}. Available model keys: {detail}.'
            )

        missing_files = [name for name in REQUIRED_MODEL_FILES if not (model_dir / name).exists()]
        if missing_files:
            raise FileNotFoundError(
                f'The model directory for "{model_key}" is missing required files: ' + ', '.join(missing_files)
            )
        return str(model_dir)

    @classmethod
    def _list_valid_model_dirs(cls, classifier_root: str) -> List[str]:
        root = Path(classifier_root)
        if not root.is_dir():
            return []

        keys = [item.name for item in sorted(root.iterdir()) if item.is_dir() and cls._is_valid_model_dir(item)]
        return keys

    @staticmethod
    def _validate_feature_columns(payload: Dict[str, Any], model_dir: Path) -> List[str]:
        feature_columns = payload.get('feature_columns')
        if not isinstance(feature_columns, list) or not feature_columns:
            raise ValueError(f'feature_columns.json is invalid in {model_dir}.')
        normalized = [str(item).strip() for item in feature_columns if str(item).strip()]
        if len(normalized) != len(feature_columns):
            raise ValueError(f'feature_columns.json contains empty feature names in {model_dir}.')
        return normalized

    @staticmethod
    def _validate_model_config(payload: Dict[str, Any], model_dir: Path) -> Dict[str, Any]:
        expected_shape = payload.get('expected_nii_shape')
        if not isinstance(expected_shape, (list, tuple)) or len(expected_shape) != 3:
            raise ValueError(f'model_config.json is missing a valid expected_nii_shape in {model_dir}.')
        try:
            payload['expected_nii_shape'] = [int(value) for value in expected_shape]
        except Exception as exc:
            raise ValueError(f'model_config.json has a non-integer expected_nii_shape in {model_dir}.') from exc
        return payload

    @staticmethod
    def _validate_array_shape(array: np.ndarray, *, name: str, ndim: int, model_dir: Path) -> np.ndarray:
        if not isinstance(array, np.ndarray) or array.ndim != ndim or array.shape[0] <= 0:
            raise ValueError(f'{name} has an invalid structure in {model_dir}.')
        return array

    @staticmethod
    def _validate_edge_tensor(tensor: Any, *, name: str, model_dir: Path) -> torch.Tensor:
        if not isinstance(tensor, torch.Tensor) or tensor.ndim < 1 or tensor.numel() <= 0:
            raise ValueError(f'{name} has an invalid structure in {model_dir}.')
        return tensor

    @staticmethod
    def _validate_mapping(payload: Dict[str, Any], *, name: str, model_dir: Path) -> Dict[str, Any]:
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f'{name} must contain a non-empty JSON object in {model_dir}.')
        return payload

    def _load_bundle(self, model_path: str, model_key: str) -> RuntimeBundle:
        resolved_model_path = self.resolve_model_path(model_path)
        model_dir = Path(self._resolve_model_dir(resolved_model_path, model_key))
        device = get_device()

        try:
            model_config = self._validate_model_config(self._read_json(model_dir / 'model_config.json'), model_dir)
            feature_columns = self._validate_feature_columns(self._read_json(model_dir / 'feature_columns.json'), model_dir)
            tab_scaler = self._read_pickle(model_dir / 'tab_scaler.pkl')
            voxel_scaler = self._read_pickle(model_dir / 'voxel_scaler.pkl')
            node_coords = self._validate_array_shape(self._load_numpy_array(model_dir / 'node_coords.npy'), name='node_coords.npy', ndim=2, model_dir=model_dir)
            node_roi_ids = self._validate_array_shape(self._load_numpy_array(model_dir / 'node_roi_ids.npy'), name='node_roi_ids.npy', ndim=1, model_dir=model_dir)
            edge_index = self._validate_edge_tensor(self._load_torch_object(model_dir / 'edge_index.pt', map_location=device), name='edge_index.pt', model_dir=model_dir)
            edge_attr = self._validate_edge_tensor(self._load_torch_object(model_dir / 'edge_attr.pt', map_location=device), name='edge_attr.pt', model_dir=model_dir)
            threshold_payload = self._read_json(model_dir / 'decision_threshold.json')
            threshold = float(threshold_payload.get('threshold'))
            if not 0.0 < threshold < 1.0:
                raise ValueError('decision_threshold.json threshold must be within (0, 1).')
            roi_feature_map = self._validate_mapping(self._read_json(model_dir / 'roi_feature_map.json'), name='roi_feature_map.json', model_dir=model_dir)
            roi_label_map = self._validate_mapping(self._read_json(model_dir / 'roi_label_map.json'), name='roi_label_map.json', model_dir=model_dir)
            atlas_path = str(model_dir / 'rlpba40.nii')
            if node_coords.shape[0] != node_roi_ids.shape[0]:
                raise ValueError('node_coords.npy and node_roi_ids.npy must describe the same number of nodes.')
            if not hasattr(tab_scaler, 'transform'):
                raise ValueError('tab_scaler.pkl must provide a transform method.')
            if not hasattr(voxel_scaler, 'transform'):
                raise ValueError('voxel_scaler.pkl must provide a transform method.')
            from model_runtime.deploy_model import build_model_from_config

            model = build_model_from_config(model_config=model_config, num_tab_features=len(feature_columns))
            state_dict = self._load_torch_object(model_dir / 'best_model.pt', map_location=device)
            if not isinstance(state_dict, dict):
                raise ValueError('best_model.pt must contain a model state dictionary.')
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise RuntimeError(f'Classifier bundle for model key "{model_key}" is invalid under {model_dir}: {exc}') from exc

        model.eval()
        model.to(device)

        return RuntimeBundle(
            model_path=str(Path(resolved_model_path)),
            model_key=str(model_key),
            model_dir=str(model_dir),
            device=device,
            model=model,
            model_config=model_config,
            feature_columns=feature_columns,
            tab_scaler=tab_scaler,
            voxel_scaler=voxel_scaler,
            node_coords=node_coords,
            node_roi_ids=node_roi_ids,
            edge_index=edge_index,
            edge_attr=edge_attr,
            threshold=threshold,
            roi_feature_map=roi_feature_map,
            roi_label_map=roi_label_map,
            atlas_path=atlas_path,
        )
