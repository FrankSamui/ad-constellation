"""Application entry point for AD Constellation."""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
from pathlib import Path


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
    """Show the splash while the application initializes."""
    with tempfile.TemporaryDirectory(prefix=f'ad_constellation_{os.getpid()}_', ignore_cleanup_errors=True) as startup_dir:
        stop_file = Path(startup_dir) / 'finished'
        progress_file = Path(startup_dir) / 'progress.json'
        draft = progress_file.with_suffix('.tmp')

        def update_progress(percent: int, stage: str, language: str = 'en') -> None:
            try:
                draft.write_text(json.dumps({'percent': percent, 'stage': stage, 'language': language}), encoding='utf-8')
                draft.replace(progress_file)
            except OSError:
                pass

        def finish_splash() -> None:
            try:
                stop_file.touch(exist_ok=True)
            except OSError:
                pass

        update_progress(5, 'startup_loading_runtime')
        splash_process = _start_splash_subprocess(stop_file)
        try:
            # On Windows, load PyTorch before Qt and VTK in the main process.
            import torch  # noqa: F401

            update_progress(65, 'startup_loading_interface')
            from app.application import main

            return int(main(startup_complete_callback=finish_splash, startup_progress_callback=update_progress))
        finally:
            finish_splash()
            if splash_process is not None:
                try:
                    splash_process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    splash_process.terminate()
                    splash_process.wait()


if __name__ == '__main__':
    if '--splash-process' in sys.argv:
        flag_index = sys.argv.index('--splash-process')
        stop_argument = sys.argv[flag_index + 1] if flag_index + 1 < len(sys.argv) else ''
        from app.splash_process import run_splash_process

        raise SystemExit(run_splash_process(stop_argument))

    multiprocessing.freeze_support()
    raise SystemExit(_application_main())
