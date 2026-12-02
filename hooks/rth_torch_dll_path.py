"""Add packaged native library folders to the Windows DLL search path."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _add_dll_directory(path: Path) -> None:
    if path.exists():
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(str(path))
        os.environ['PATH'] = str(path) + os.pathsep + os.environ.get('PATH', '')


if getattr(sys, 'frozen', False):
    base_dir = Path(sys.executable).resolve().parent
    internal_dir = base_dir / '_internal'
    for relative in (
        Path('torch') / 'lib',
        Path('PyQt5') / 'Qt5' / 'bin',
        Path('numpy.libs'),
        Path('scipy.libs'),
        Path('pandas.libs'),
        Path('.'),
    ):
        _add_dll_directory(internal_dir / relative)
