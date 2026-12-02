"""Utilities for pairing a NIfTI case with its tabular Excel record."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

import numpy as np

from core.i18n import LocalizedError

from utils.excel_utils import load_excel_dataframe, match_unique_subject_row
from utils.nii_utils import (
    load_deformation_field,
    load_nii_array_and_affine,
    resolve_case_file_set,
    validate_same_grid,
)


if TYPE_CHECKING:
    import pandas as pd


@dataclass
class LoadedCase:
    """Container holding the image and tabular inputs for one subject."""

    subject: str
    native_path: str
    gm_path: str
    y_path: str
    native_array: np.ndarray
    gm_array: np.ndarray
    y_array: np.ndarray
    native_affine: np.ndarray
    gm_affine: np.ndarray
    y_affine: np.ndarray
    excel_row: pd.Series
    native_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)


class CaseLoaderService:
    """Load Excel metadata and construct matched single-case inputs."""

    def __init__(self) -> None:
        self._excel_df: pd.DataFrame | None = None

    @property
    def excel_df(self) -> pd.DataFrame | None:
        """Return the loaded Excel dataframe, if available."""
        return self._excel_df

    def load_excel(self, file_path: str) -> pd.DataFrame:
        """Load and validate the Excel feature table."""
        self._excel_df = load_excel_dataframe(file_path)
        return self._excel_df

    def build_case(self, nii_path: str, *, feature_overrides: Mapping[str, float] | None = None) -> LoadedCase:
        """Create a matched case from the original NIfTI file and the loaded Excel table."""
        if self._excel_df is None:
            raise LocalizedError('error_excel_required_for_inference')
        case_files = resolve_case_file_set(nii_path, require_full_set=True)
        if case_files.gm_path is None or case_files.y_path is None:
            raise LocalizedError('error_cat12_files_required_for_inference')
        row = match_unique_subject_row(self._excel_df, case_files.subject).copy()
        if feature_overrides:
            for column_name, value in dict(feature_overrides).items():
                row[str(column_name)] = float(value)
        native_array, native_affine = load_nii_array_and_affine(case_files.native_path)
        gm_array, gm_affine = load_nii_array_and_affine(case_files.gm_path)
        y_array, y_affine = load_deformation_field(case_files.y_path)
        validate_same_grid(
            gm_array,
            y_array,
            gm_affine,
            y_affine,
            context='GM image and deformation field',
        )
        return LoadedCase(
            subject=case_files.subject,
            native_path=case_files.native_path,
            gm_path=case_files.gm_path,
            y_path=case_files.y_path,
            native_array=native_array,
            gm_array=gm_array,
            y_array=y_array,
            native_affine=native_affine,
            gm_affine=gm_affine,
            y_affine=y_affine,
            excel_row=row,
        )
