"""Helpers for mapping binary outputs to user-selected clinical label targets."""

from __future__ import annotations

from typing import Tuple


CLASSIFICATION_TARGET_OPTIONS: tuple[str, ...] = (
    'pMCI/sMCI',
    'AD/MCI',
)
DEFAULT_CLASSIFICATION_TARGET = CLASSIFICATION_TARGET_OPTIONS[0]

_POSITIVE_ALIASES = {
    '1',
    'pmci',
    'ad',
    'positive',
    'true',
    'yes',
}

_NEGATIVE_ALIASES = {
    '0',
    'smci',
    'mci',
    'negative',
    'false',
    'no',
}


def normalize_classification_target(classification_target: object) -> str:
    """Return a supported classification-target identifier."""
    text = str(classification_target).strip()
    if text in CLASSIFICATION_TARGET_OPTIONS:
        return text
    return DEFAULT_CLASSIFICATION_TARGET


def get_target_labels(classification_target: object) -> Tuple[str, str]:
    """Return the positive and negative display labels for one target set."""
    normalized = normalize_classification_target(classification_target)
    if normalized == 'AD/MCI':
        return 'AD', 'MCI'
    return 'pMCI', 'sMCI'


def is_positive_binary_label(label: object) -> bool:
    """Return whether the provided label corresponds to the positive class."""
    if isinstance(label, bool):
        return bool(label)
    text = str(label).strip().lower()
    return text in _POSITIVE_ALIASES


def is_negative_binary_label(label: object) -> bool:
    """Return whether the provided label corresponds to the negative class."""
    if isinstance(label, bool):
        return not bool(label)
    text = str(label).strip().lower()
    return text in _NEGATIVE_ALIASES


def map_binary_label_to_target(label: object, classification_target: object) -> str:
    """Convert binary model labels such as 1 and 0 into the selected target labels."""
    positive_label, negative_label = get_target_labels(classification_target)
    if is_positive_binary_label(label):
        return positive_label
    if is_negative_binary_label(label):
        return negative_label
    text = str(label).strip()
    return text or 'n/a'
