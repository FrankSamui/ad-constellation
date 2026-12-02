from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Iterable, List

if TYPE_CHECKING:
    import pandas as pd


class ExcelValidationError(ValueError):
    """Raised when the Excel file does not meet runtime requirements."""



def _normalize_header_name(value: object) -> str:
    """Return the canonical display name used for Excel header validation."""
    import pandas as pd

    if pd.isna(value):
        return ''
    return str(value).strip()


def find_duplicate_excel_columns(file_path: str) -> List[str]:
    """Return duplicate header names from the first worksheet of an Excel file."""
    import pandas as pd

    header_frame = pd.read_excel(file_path, header=None, nrows=1)
    if header_frame.empty:
        return []
    headers = [_normalize_header_name(value) for value in list(header_frame.iloc[0])]
    counts = Counter(name for name in headers if name)
    duplicates = []
    seen = set()
    for name in headers:
        if not name or counts[name] <= 1 or name in seen:
            continue
        duplicates.append(name)
        seen.add(name)
    return duplicates


def load_excel_dataframe(file_path: str) -> pd.DataFrame:
    import pandas as pd

    df = pd.read_excel(file_path)
    if 'subject' not in df.columns:
        raise ExcelValidationError('The Excel file is missing the subject column.')
    if df.empty:
        raise ExcelValidationError('No valid subject rows were found in the Excel file.')
    df = df.copy()
    df['subject'] = df['subject'].astype(str).str.strip()
    return df



def require_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ExcelValidationError('The Excel file is missing required training columns: ' + ', '.join(missing))



def match_unique_subject_row(df: pd.DataFrame, subject: str) -> pd.Series:
    matched = df[df['subject'].astype(str).str.strip() == str(subject).strip()]
    if len(matched) == 0:
        raise ExcelValidationError('No matching subject row was found.')
    if len(matched) > 1:
        raise ExcelValidationError('The subject value is not unique.')
    return matched.iloc[0]



def reorder_feature_vector(row: pd.Series, feature_columns: List[str]) -> pd.DataFrame:
    import pandas as pd

    require_columns(pd.DataFrame([row]), feature_columns)
    return pd.DataFrame([[row[col] for col in feature_columns]], columns=feature_columns)



def find_missing_feature_columns(row: pd.Series, feature_columns: Iterable[str]) -> List[str]:
    """Return required feature columns that are absent or not usable as numeric model inputs."""
    import pandas as pd

    missing: List[str] = []
    for column_name in feature_columns:
        if column_name not in row.index:
            missing.append(str(column_name))
            continue
        value = row[column_name]
        if pd.isna(value):
            missing.append(str(column_name))
            continue
        if isinstance(value, str):
            text = value.strip()
            if not text:
                missing.append(str(column_name))
                continue
            try:
                float(text)
            except Exception:
                missing.append(str(column_name))
    return missing
