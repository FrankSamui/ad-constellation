from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr


class DicomConversionError(RuntimeError):
    """Raised when one DICOM directory cannot be converted."""


@dataclass(frozen=True)
class DicomDirectoryCandidate:
    """One leaf directory that contains at least one DICOM series."""

    source_dir: str
    output_name: str


@dataclass(frozen=True)
class DicomConversionWarning:
    """Non-fatal conversion message shown to the user."""

    title: str
    message: str


@dataclass(frozen=True)
class DicomConversionSummary:
    """Aggregate result for one folder-to-NIfTI conversion task."""

    root_dir: str
    output_dir: str
    converted_paths: tuple[str, ...]
    warning_count: int
    error_count: int
    skipped_count: int
    no_candidates: bool


class DicomToNiiService:
    """Convert leaf DICOM series directories into NIfTI volumes."""

    MAX_FILENAME_LENGTH = 240
    MAX_FULL_PATH_LENGTH = 259

    def __init__(self, *, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__()
        self.language = normalize_language(language)

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)


    def _load_simpleitk_module(self):
        try:
            import SimpleITK as sitk  # type: ignore
        except Exception as exc:
            raise DicomConversionError(
self._t('dcm_simpleitk_unavailable')
            ) from exc
        return sitk

    def _validate_output_name(self, output_dir: Path, stem: str) -> None:
        file_name = f'{stem}.nii'
        full_path = str((output_dir / file_name).resolve())
        if len(file_name) > cls.MAX_FILENAME_LENGTH or len(full_path) > cls.MAX_FULL_PATH_LENGTH:
            raise DicomConversionError(self._t('dcm_output_name_too_long', name=file_name, path=full_path))

    def _unique_output_path(self, output_dir: Path, stem: str) -> tuple[Path, bool]:
        self._validate_output_name(output_dir, stem)
        candidate = output_dir / f'{stem}.nii'
        if not candidate.exists():
            return candidate, False
        version = 2
        while True:
            renamed_stem = f'{stem}({version})'
            self._validate_output_name(output_dir, renamed_stem)
            candidate = output_dir / f'{renamed_stem}.nii'
            if not candidate.exists():
                return candidate, True
            version += 1

    def discover_candidates(self, root_dir: str) -> list[DicomDirectoryCandidate]:
        sitk = self._load_simpleitk_module()
        root_path = Path(root_dir).resolve()
        if not root_path.is_dir():
            raise DicomConversionError(self._t('dcm_selected_dir_not_found', path=root_path))

        candidates: list[DicomDirectoryCandidate] = []
        for current_root, dir_names, file_names in os.walk(str(root_path)):
            if dir_names:
                continue
            real_files = [name for name in file_names if not name.startswith('.')]
            if not real_files:
                continue
            try:
                series_ids = list(sitk.ImageSeriesReader.GetGDCMSeriesIDs(current_root) or [])
            except Exception:
                series_ids = []
            if not series_ids:
                continue
            current_path = Path(current_root).resolve()
            try:
                relative_parts = list(current_path.relative_to(root_path).parts)
            except Exception:
                relative_parts = [current_path.name]
            name_parts = [root_path.name]
            name_parts.extend(relative_parts)
            output_name = '---'.join(part for part in name_parts if str(part).strip())
            if not output_name:
                output_name = current_path.name or root_path.name
            candidates.append(
                DicomDirectoryCandidate(
                    source_dir=str(current_path),
                    output_name=output_name,
                )
            )
        candidates.sort(key=lambda item: item.source_dir.lower())
        return candidates

    def convert_candidate(self, candidate: DicomDirectoryCandidate, output_dir: str) -> tuple[str, list[DicomConversionWarning]]:
        sitk = self._load_simpleitk_module()
        source_dir = Path(candidate.source_dir).resolve()
        output_root = Path(output_dir).resolve()
        output_root.mkdir(parents=True, exist_ok=True)

        warnings: list[DicomConversionWarning] = []
        series_ids = list(sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(source_dir)) or [])
        if not series_ids:
            raise DicomConversionError(self._t('dcm_no_readable_series', path=source_dir))

        series_file_sets: list[tuple[str, list[str]]] = []
        for series_id in series_ids:
            file_names = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(source_dir), series_id) or [])
            if file_names:
                series_file_sets.append((series_id, file_names))
        if not series_file_sets:
            raise DicomConversionError(self._t('dcm_no_readable_files', path=source_dir))

        selected_series_id, selected_files = max(series_file_sets, key=lambda item: len(item[1]))
        if len(series_file_sets) > 1:
            warnings.append(
                DicomConversionWarning(
                    title=self._t('dcm_warning_title'),
                    message=self._t('dcm_multiple_series', path=source_dir, series_id=selected_series_id),
                )
            )

        output_path, renamed = self._unique_output_path(output_root, candidate.output_name)
        if renamed:
            warnings.append(
                DicomConversionWarning(
                    title=self._t('dcm_warning_title'),
                    message=self._t('dcm_output_renamed', name=candidate.output_name, output_name=output_path.name),
                )
            )

        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(selected_files)
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.LoadPrivateTagsOn()
        image = reader.Execute()
        sitk.WriteImage(image, str(output_path), False)
        return str(output_path), warnings
