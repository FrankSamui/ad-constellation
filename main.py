"""Application entry point for AD Constellation."""

from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

# PyTorch must be imported by the primary process before the Qt/VTK runtime is
# initialized so that its dependent DLL search paths are established correctly.
if '--splash-process' not in sys.argv:
    import torch  # noqa: F401


def _start_splash_subprocess(stop_file: Path) -> subprocess.Popen | None:
    """Launch the startup image in an independent responsive GUI process."""
    if getattr(sys, 'frozen', False):
        command = [sys.executable, '--splash-process', str(stop_file)]
    else:
        command = [sys.executable, str(Path(__file__).resolve()), '--splash-process', str(stop_file)]
    kwargs: dict[str, object] = {
        'stdin': subprocess.DEVNULL,
        'stdout': subprocess.DEVNULL,
        'stderr': subprocess.DEVNULL,
        'close_fds': True,
    }
    if os.name == 'nt' and hasattr(subprocess, 'CREATE_NO_WINDOW'):
        kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
    try:
        return subprocess.Popen(command, **kwargs)
    except OSError:
        return None


def _application_main() -> int:
    """Start the desktop application and close the splash when it is ready."""
    stop_file = Path(tempfile.gettempdir()) / f'ad_constellation_splash_{os.getpid()}_{uuid.uuid4().hex}.stop'
    try:
        stop_file.unlink(missing_ok=True)
    except OSError:
        pass
    splash_process = _start_splash_subprocess(stop_file)

    def finish_splash() -> None:
        try:
            stop_file.touch(exist_ok=True)
        except OSError:
            pass

    try:
        from app.application import main

        return int(main(startup_complete_callback=finish_splash))
    finally:
        finish_splash()
        if splash_process is not None:
            try:
                splash_process.wait(timeout=2.0)
            except Exception:
                pass
        try:
            stop_file.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == '__main__':
    if '--splash-process' in sys.argv:
        flag_index = sys.argv.index('--splash-process')
        stop_argument = sys.argv[flag_index + 1] if len(sys.argv) > flag_index + 1 else ''
        from app.splash_process import run_splash_process

        raise SystemExit(run_splash_process(stop_argument))

    multiprocessing.freeze_support()
    raise SystemExit(_application_main())
