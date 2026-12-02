"""Stage the desktop app with its embedded Windows Python runtime."""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


APP_FILES = ('main.py', 'README.md')
APP_DIRECTORIES = (
    'app', 'core', 'data', 'explain', 'model_runtime', 'services', 'ui',
    'utils', 'visualization', 'model', 'resources/logo',
)


def stage_dependencies(requirements_file: Path, target: Path) -> None:
    pending = []
    for line in requirements_file.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith(('#', '--')):
            continue
        requirement = Requirement(line)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        pending.append(requirement.name)
    staged = set()
    while pending:
        name = pending.pop()
        canonical_name = canonicalize_name(name)
        if canonical_name in staged:
            continue
        distribution = metadata.distribution(name)
        for path in distribution.files or ():
            if '..' in path.parts or '__pycache__' in path.parts:
                continue
            source = distribution.locate_file(path)
            if source.is_file():
                destination = target / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        staged.add(canonical_name)
        for entry in distribution.requires or ():
            requirement = Requirement(entry)
            if requirement.marker is None or requirement.marker.evaluate():
                pending.append(requirement.name)
    print(f'Staged {len(staged)} Python distributions', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python-embed', type=Path, required=True)
    parser.add_argument('--vc-redist', type=Path, required=True)
    parser.add_argument('--iscc', type=Path, required=True)
    parser.add_argument('--version', default='2.1')
    parser.add_argument('--stage-only', action='store_true')
    args = parser.parse_args()
    source = args.source.resolve()
    build = args.build.resolve()
    runtime = build / 'runtime'
    output = args.output.resolve()
    build.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    if not (runtime / 'python.exe').exists():
        runtime.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.python_embed) as archive:
            archive.extractall(runtime)
        pth = next(runtime.glob('python*._pth'))
        pth.write_text(pth.read_text().splitlines()[0] + '\n.\nLib/site-packages\n..\nimport site\n', encoding='ascii')
        stage_dependencies(source / 'requirements.txt', runtime / 'Lib' / 'site-packages')

    for filename in APP_FILES:
        shutil.copyfile(source / filename, build / filename)
    for directory in APP_DIRECTORIES:
        shutil.copytree(source / directory, build / directory, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    icon = source / 'installer' / 'assets' / 'setup_icon.ico'
    icon_dir = build / 'installer' / 'assets'
    icon_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(icon, icon_dir / 'setup_icon.ico')

    subprocess.run(
        [str(runtime / 'python.exe'), '-c',
         'import torch, vtkmodules.vtkRenderingOpenGL2, SimpleITK, pandas, sklearn, torch_geometric; '
         'from PyQt5.QtWidgets import QApplication; from ui.main_window import MainWindow'],
        cwd=build, check=True,
    )
    if args.stage_only:
        return

    release_name = 'AD_Constellation_v' + args.version.replace('.', '_')
    setup = build.parent / (release_name + '.iss')
    setup.write_text(f'''[Setup]
AppId={{{{AD42C673-1DB9-4DF8-BE33-1A762BC95F21}}
AppName=AD Constellation
AppVersion={args.version}
AppPublisher=AD Constellation
DefaultDirName={{autopf}}\\AD_Constellation_v2_1
DefaultGroupName=AD Constellation
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=commandline
OutputDir={output}
OutputBaseFilename={release_name}_Setup
SetupIconFile={icon}
UninstallDisplayIcon={{app}}\\installer\\assets\\setup_icon.ico
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "{build}\\*"; DestDir: "{{app}}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{args.vc_redist.resolve()}"; DestDir: "{{tmp}}"; DestName: "VC_redist.x64.exe"; Flags: deleteafterinstall

[Dirs]
Name: "{{app}}\\settings"; Permissions: users-modify
Name: "{{app}}\\resources\\examples"; Permissions: users-modify
Name: "{{app}}\\CAT12"; Permissions: users-modify

[Icons]
Name: "{{group}}\\AD Constellation"; Filename: "{{app}}\\runtime\\pythonw.exe"; Parameters: """{{app}}\\main.py"""; WorkingDir: "{{app}}"; IconFilename: "{{app}}\\installer\\assets\\setup_icon.ico"

[Run]
Filename: "{{tmp}}\\VC_redist.x64.exe"; Parameters: "/install /quiet /norestart"; Flags: waituntilterminated; Check: NeedsVCRuntime
Filename: "{{app}}\\runtime\\pythonw.exe"; Parameters: """{{app}}\\main.py"""; WorkingDir: "{{app}}"; Description: "Launch AD Constellation"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsVCRuntime: Boolean;
var Installed: Cardinal;
begin
  Result := not (RegQueryDWordValue(HKLM64, 'SOFTWARE\\Microsoft\\VisualStudio\\14.0\\VC\\Runtimes\\x64', 'Installed', Installed) and (Installed = 1));
end;
''', encoding='utf-8-sig')
    subprocess.run([str(args.iscc), str(setup)], check=True)


if __name__ == '__main__':
    main()
