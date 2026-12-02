"""Helpers for identifying trained cluster-similarity parameter bundles."""

from __future__ import annotations

from typing import Dict, List, Tuple

AGGREGATION_LEVELS: Tuple[int, ...] = (1, 2, 3, 4, 5)
# Distance limits are discrete because cluster-similarity models are trained per
# parameter combination. The last level keeps the graph unconstrained by
# Euclidean distance while still allowing refinement checks.
DISTANCE_LIMIT_LEVELS: Tuple[float, ...] = (1.0, 4.0, 8.0, 12.0, 16.0, 24.0, float('inf'))


def normalize_granularity(value: int) -> int:
    """Validate and normalize the aggregation level used for clustering."""
    ivalue = int(value)
    if ivalue not in AGGREGATION_LEVELS:
        raise ValueError(f'Unsupported aggregation level: {value}')
    return ivalue


def distance_index_to_value(index: int) -> float:
    """Translate a UI slider index into the corresponding distance limit."""
    idx = int(index)
    if idx < 0 or idx >= len(DISTANCE_LIMIT_LEVELS):
        raise ValueError(f'Unsupported distance index: {index}')
    return float(DISTANCE_LIMIT_LEVELS[idx])


def distance_value_to_index(value: float) -> int:
    """Translate a distance limit into the discrete UI slider index."""
    if value == float('inf'):
        return len(DISTANCE_LIMIT_LEVELS) - 1
    fvalue = float(value)
    for idx, candidate in enumerate(DISTANCE_LIMIT_LEVELS):
        if candidate == float('inf'):
            continue
        if abs(float(candidate) - fvalue) < 1e-6:
            return idx
    raise ValueError(f'Unsupported distance value: {value}')


def distance_value_to_key(value: float) -> str:
    """Convert a distance limit into the filesystem-safe key fragment."""
    if value == float('inf'):
        return 'inf'
    ivalue = int(round(float(value)))
    return str(ivalue)


def distance_value_to_label(value: float) -> str:
    """Convert a distance limit into the compact label shown in the UI."""
    return 'inf' if value == float('inf') else str(int(round(float(value))))


def combo_key(granularity: int, distance_limit: float) -> str:
    """Build the canonical bundle key for one parameter combination."""
    return f'agg_{normalize_granularity(granularity)}__dist_{distance_value_to_key(distance_limit)}'


def parse_combo_key(key: str) -> Tuple[int, float]:
    """Parse a canonical bundle key back into its parameter values."""
    text = str(key).strip()
    if not text.startswith('agg_') or '__dist_' not in text:
        raise ValueError(f'Invalid combo key: {key}')
    left, right = text.split('__dist_', 1)
    granularity = int(left.replace('agg_', '', 1))
    distance = float('inf') if right == 'inf' else float(int(right))
    return normalize_granularity(granularity), distance


def available_combo_keys() -> List[str]:
    """Return the full list of supported bundle identifiers."""
    return [combo_key(g, d) for g in AGGREGATION_LEVELS for d in DISTANCE_LIMIT_LEVELS]


def combo_payload(granularity: int, distance_limit: float) -> Dict[str, object]:
    """Build a structured payload describing one bundle combination."""
    return {
        'granularity': int(normalize_granularity(granularity)),
        'distance_limit': float(distance_limit),
        'distance_label': distance_value_to_label(distance_limit),
        'combo_key': combo_key(granularity, distance_limit),
    }
