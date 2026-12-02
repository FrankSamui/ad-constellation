"""Application-wide UI defaults for the desktop viewer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UIConfig:
    """Immutable collection of default UI values and bundle-relative defaults."""

    window_title: str = 'AD Constellation'
    window_width: int = 1830
    window_height: int = 920
    splitter_sizes: tuple[int, int, int] = (500, 830, 500)
    default_model_path: str = 'model/pmci_smci'
    default_model_key: str = ''
    default_classification_target: str = 'pMCI/sMCI'
    color_preset: str = 'Gray'
    opacity_scale_min: int = 5
    opacity_scale_max: int = 800
    opacity_scale: int = 600
    contrast_value: int = 100
    smoothing_enabled: bool = True
    granularity_value: int = 2
    cluster_distance: int = 8
    min_cluster_nodes: int = 5
    similarity_min_cluster_nodes: int = 5
    roi_brightness_scale: int = 50
    constellation_brightness_scale: int = 500
    roi_overlay_enabled: bool = False
    constellation_overlay_enabled: bool = False
    overlay_always_on_top: bool = True


UI_DEFAULTS = UIConfig()
