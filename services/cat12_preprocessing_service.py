from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from utils.cat12_excel import build_single_subject_xlsx
from utils.excel_utils import load_excel_dataframe, match_unique_subject_row
from utils.nii_utils import extract_subject_from_path


@dataclass(frozen=True)
class Cat12RunResult:
    subject: str
    native_path: str
    archive_dir: str
    gm_output_path: str
    y_output_path: str
    xlsx_output_path: str
    log_path: str
    spm_executable_path: str
    covariate_excel_path: str


@dataclass(frozen=True)
class Cat12TaskInfo:
    subject: str
    native_path: str
    native_dir: Path
    spm_executable_path: Path
    covariate_excel_path: Path
    staging_dir: Path
    staged_native_path: Path
    job_path: Path
    runner_script_path: Path
    log_path: Path


class Cat12ProcessingError(RuntimeError):
    """Raised when CAT12 preprocessing fails or produces incomplete outputs."""

    def __init__(self, message: str, *, archive_dir: str | None = None, log_path: str | None = None) -> None:
        super().__init__(str(message))
        self.archive_dir = archive_dir
        self.log_path = log_path


class Cat12PreprocessingService:
    """Run CAT12 standalone preprocessing and organize the generated outputs."""

    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def _matlab_path(path: Path) -> str:
        return str(path.resolve()).replace('\\', '/')

    @staticmethod
    def _unique_archive_dir(base_dir: Path, base_name: str) -> Path:
        candidate = base_dir / base_name
        if not candidate.exists():
            return candidate
        version = 2
        while True:
            candidate = base_dir / f'{base_name}({version})'
            if not candidate.exists():
                return candidate
            version += 1

    def archive_path_for_task(self, task_info: Cat12TaskInfo) -> Path:
        return self._unique_archive_dir(task_info.native_dir, f'cat12_segment_{task_info.subject}')

    def archive_log_path_for_task(self, task_info: Cat12TaskInfo) -> Path:
        archive_dir = self.archive_path_for_task(task_info)
        return archive_dir / task_info.log_path.name

    @staticmethod
    def _write_job_file(job_path: Path, staged_native_path: Path) -> None:
        matlab_native = Cat12PreprocessingService._matlab_path(staged_native_path)
        content = f"""matlabbatch{{1}}.spm.tools.cat.estwrite.data = {{'{matlab_native},1'}};

matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.registration.vox = 1.0;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.registration.bb = 12;
matlabbatch{{1}}.spm.tools.cat.estwrite.opts.affreg = 'none';
matlabbatch{{1}}.spm.tools.cat.estwrite.opts.biasstr = 0.5;

matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.APP = 1070;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.LASstr = 0.5;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.NCstr = -Inf;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.gcutstr = 2;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.cleanupstr = 0.5;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.restypes.optimal = [1 0.3];
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.setCOM = 1;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.affmod = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.spm_kamap = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.WMHC = 2;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.segmentation.SLC = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.pbtres = 0.5;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.pbtmethod = 'pbt2x';
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.reduce_mesh = 1;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.scale_cortex = 0.7;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.add_parahipp = 0.1;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.close_parahipp = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.SRP = 22;

matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.admin.lazy = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.admin.ignoreErrors = 1;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.admin.verb = 2;
matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.admin.print = 2;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.surface = 1;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.neuromorphometrics = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.lpba40 = 1;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.cobra = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.hammers = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.ibsr = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.aal3 = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.mori = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.thalamus = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.anatomy3 = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.julichbrain = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.Schaefer2018_100Parcels_17Networks_order = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.Schaefer2018_200Parcels_17Networks_order = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.Schaefer2018_400Parcels_17Networks_order = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.Schaefer2018_600Parcels_17Networks_order = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.ROImenu.atlases.ownatlas = {{''}};

matlabbatch{{1}}.spm.tools.cat.estwrite.output.GM.native = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.GM.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.GM.mod = 1;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.GM.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.WM.native = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.WM.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.WM.mod = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.WM.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.CSF.native = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.CSF.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.CSF.mod = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.CSF.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.WMH.native = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.WMH.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.WMH.mod = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.WMH.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.SL.native = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.SL.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.SL.mod = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.SL.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.TPMC.native = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.TPMC.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.TPMC.mod = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.TPMC.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.atlas.native = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.label.native = 1;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.label.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.label.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.bias.native = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.bias.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.bias.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.las.native = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.las.warped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.las.dartel = 0;

matlabbatch{{1}}.spm.tools.cat.estwrite.output.jacobianwarped = 0;
matlabbatch{{1}}.spm.tools.cat.estwrite.output.warps = [1 0];
matlabbatch{{1}}.spm.tools.cat.estwrite.output.rmat = 0;
"""
        job_path.write_text(content, encoding='ascii')

    @staticmethod
    def _write_runner_script(runner_script_path: Path, spm_executable_path: Path, job_path: Path, log_path: Path) -> None:
        spm = str(spm_executable_path.resolve())
        job = str(job_path.resolve())
        log = str(log_path.resolve())
        content = f"""$ErrorActionPreference = 'Stop'
$spm = '{spm}'
$job = '{job}'
$log = '{log}'
$spmDir = Split-Path -Parent $spm
$mcrRoot = Join-Path $spmDir 'v93'

$header = @(
    ('SPM executable: ' + $spm),
    ('Job file: ' + $job),
    ('Log file: ' + $log),
    ('Started at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')),
    ('Expected MATLAB Runtime root: ' + $mcrRoot),
    ''
)
$header | Out-File -FilePath $log -Encoding utf8

if (Test-Path $mcrRoot) {{
    $runtimePath = Join-Path $mcrRoot 'runtime\\win64'
    $binPath = Join-Path $mcrRoot 'bin\\win64'
    $sysPath = Join-Path $mcrRoot 'sys\\os\\win64'
    $env:PATH = ($runtimePath + ';' + $binPath + ';' + $sysPath + ';' + $env:PATH)
}}

& $spm batch $job 2>&1 | Tee-Object -FilePath $log -Append
$exitCode = $LASTEXITCODE
exit $exitCode
"""
        runner_script_path.write_text(content, encoding='utf-8')

    @staticmethod
    def _cleanup_staged_primary_outputs(staging_dir: Path, subject: str) -> None:
        for path in (
            staging_dir / f'{subject}.nii',
            staging_dir / f'vbm_data_{subject}.xlsx',
            staging_dir / 'mri' / f'mwp1{subject}.nii',
            staging_dir / 'mri' / f'y_{subject}.nii',
        ):
            if path.exists():
                path.unlink()

    @staticmethod
    def _remove_temporary_publish_files(paths: list[Path]) -> None:
        for path in paths:
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                continue

    def _finalize_workspace(self, staging_dir: Path, subject: str) -> Path:
        staged_native = staging_dir / f'{subject}.nii'
        if staged_native.exists():
            staged_native.unlink()
        final_archive_dir = self._unique_archive_dir(staging_dir.parent, f'cat12_segment_{subject}')
        shutil.move(str(staging_dir), str(final_archive_dir))
        return final_archive_dir

    def prepare_segment_task(self, native_path: str, spm_executable_path: str, covariate_excel_path: str) -> Cat12TaskInfo:
        native_file = Path(native_path).resolve()
        spm_executable = Path(spm_executable_path).resolve()
        covariate_excel = Path(covariate_excel_path).resolve()
        if not native_file.is_file():
            raise Cat12ProcessingError(f'The selected T1 NIfTI was not found: {native_file}')
        if not spm_executable.is_file():
            raise Cat12ProcessingError(f'The selected spm12.exe was not found: {spm_executable}')
        if not covariate_excel.is_file():
            raise Cat12ProcessingError(f'The selected covariate Excel file was not found: {covariate_excel}')

        subject = extract_subject_from_path(str(native_file))
        native_dir = native_file.parent
        staging_dir = native_dir / f'cat12_segment_{subject}__working'
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)

        staged_native_path = staging_dir / native_file.name
        shutil.copy2(native_file, staged_native_path)

        job_path = staging_dir / 'cat12_segment_job.m'
        log_path = staging_dir / 'cat12_segment.log'
        runner_script_path = staging_dir / 'run_cat12_segment.ps1'
        self._write_job_file(job_path, staged_native_path)
        self._write_runner_script(runner_script_path, spm_executable, job_path, log_path)
        return Cat12TaskInfo(
            subject=subject,
            native_path=str(native_file),
            native_dir=native_dir,
            spm_executable_path=spm_executable,
            covariate_excel_path=covariate_excel,
            staging_dir=staging_dir,
            staged_native_path=staged_native_path,
            job_path=job_path,
            runner_script_path=runner_script_path,
            log_path=log_path,
        )

    def launch_segment_task(self, task_info: Cat12TaskInfo) -> subprocess.Popen:
        command = [
            'powershell.exe',
            '-ExecutionPolicy',
            'Bypass',
            '-File',
            str(task_info.runner_script_path),
        ]
        creation_flags = getattr(subprocess, 'CREATE_NEW_CONSOLE', 0)
        return subprocess.Popen(
            command,
            cwd=str(task_info.staging_dir),
            creationflags=creation_flags,
        )

    @staticmethod
    def terminate_process_tree(pid: int) -> None:
        try:
            subprocess.run(
                ['taskkill', '/PID', str(int(pid)), '/T', '/F'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            return

    def finalize_failed_task(self, task_info: Cat12TaskInfo) -> Path:
        if not task_info.staging_dir.exists():
            archive_dir = self.archive_path_for_task(task_info)
            return archive_dir
        return self._finalize_workspace(task_info.staging_dir, task_info.subject)

    def finalize_successful_task(self, task_info: Cat12TaskInfo) -> Cat12RunResult:
        staging_dir = task_info.staging_dir
        subject = task_info.subject
        temporary_publish_paths: list[Path] = []
        try:
            staged_gm_path = staging_dir / 'mri' / f'mwp1{subject}.nii'
            staged_y_path = staging_dir / 'mri' / f'y_{subject}.nii'
            report_xml_path = staging_dir / 'report' / f'cat_{subject}.xml'
            label_xml_path = staging_dir / 'label' / f'catROI_{subject}.xml'
            required_paths = {
                'GM image': staged_gm_path,
                'Deformation field': staged_y_path,
                'Report XML': report_xml_path,
                'ROI XML': label_xml_path,
            }
            missing = [f'{name}: {path}' for name, path in required_paths.items() if not path.exists()]
            if missing:
                archive_dir = self._finalize_workspace(staging_dir, subject)
                raise Cat12ProcessingError(
                    'CAT12 Segment finished without the required outputs:\n' + '\n'.join(missing),
                    archive_dir=str(archive_dir),
                    log_path=str(archive_dir / task_info.log_path.name),
                )

            covariate_df = load_excel_dataframe(str(task_info.covariate_excel_path))
            covariate_row = match_unique_subject_row(covariate_df, subject)

            staged_xlsx_path = staging_dir / f'vbm_data_{subject}.xlsx'
            build_single_subject_xlsx(
                report_xml_path,
                label_xml_path,
                staged_xlsx_path,
                subject=subject,
                covariate_row=covariate_row,
            )

            final_gm_path = task_info.native_dir / f'mwp1{subject}.nii'
            final_y_path = task_info.native_dir / f'y_{subject}.nii'
            final_xlsx_path = task_info.native_dir / f'vbm_data_{subject}.xlsx'
            publish_plan = [
                (staged_gm_path, final_gm_path),
                (staged_y_path, final_y_path),
                (staged_xlsx_path, final_xlsx_path),
            ]
            for _source_path, target_path in publish_plan:
                temp_path = target_path.with_name(f'.{target_path.name}.tmp')
                temporary_publish_paths.append(temp_path)
            for (source_path, target_path), temp_path in zip(publish_plan, temporary_publish_paths):
                shutil.copy2(source_path, temp_path)
                os.replace(str(temp_path), str(target_path))

            self._cleanup_staged_primary_outputs(staging_dir, subject)
            archive_dir = self._finalize_workspace(staging_dir, subject)
            final_log_path = archive_dir / task_info.log_path.name
            return Cat12RunResult(
                subject=subject,
                native_path=task_info.native_path,
                archive_dir=str(archive_dir),
                gm_output_path=str(final_gm_path),
                y_output_path=str(final_y_path),
                xlsx_output_path=str(final_xlsx_path),
                log_path=str(final_log_path),
                spm_executable_path=str(task_info.spm_executable_path),
                covariate_excel_path=str(task_info.covariate_excel_path),
            )
        except Cat12ProcessingError:
            self._remove_temporary_publish_files(temporary_publish_paths)
            raise
        except Exception as exc:
            self._remove_temporary_publish_files(temporary_publish_paths)
            archive_dir = None
            log_path = None
            if staging_dir.exists():
                try:
                    archive_dir = self._finalize_workspace(staging_dir, subject)
                    log_candidate = archive_dir / task_info.log_path.name
                    if log_candidate.exists():
                        log_path = str(log_candidate)
                except Exception:
                    archive_dir = None
                    log_path = None
            raise Cat12ProcessingError(str(exc), archive_dir=str(archive_dir) if archive_dir else None, log_path=log_path) from exc
